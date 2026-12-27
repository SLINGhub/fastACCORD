#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod openmp;

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use tch::{Device, Kind, Tensor};

use super::{Penalty, Problem, State, nonzero};

pub(super) struct Support {
    columns: Tensor,
    diagonal: i64,
}

impl Support {
    fn shallow_clone(&self) -> Self {
        Self {
            columns: self.columns.shallow_clone(),
            diagonal: self.diagonal,
        }
    }
}

pub(super) fn support(mask: &Tensor, offset: i64) -> Result<Vec<Support>> {
    ensure!(
        mask.diagonal(offset, 0, 1).all().int64_value(&[]) != 0,
        "debiasing needs a nonzero diagonal in every fitted row"
    );
    let mut support = Vec::with_capacity(mask.size()[0] as usize);
    for row in 0..mask.size()[0] {
        let columns = nonzero(&mask.get(row));
        let diagonal = columns.lt(row + offset).sum(Kind::Int64).int64_value(&[]);
        support.push(Support { columns, diagonal });
    }
    Ok(support)
}

fn coefficients(x: &Tensor) -> (Tensor, Tensor) {
    let root = (x.square() + 4.).sqrt();
    let z = -x / (&root * 2.);
    let b = -(&z + 0.5) / (&z - 0.5);
    let c = (&z * x + root / 2.) / (&z - 0.5);
    (b, c)
}

fn solve_active(
    x: &Tensor,
    rhs: &Tensor,
    diagonal: i64,
    b: &Tensor,
    penalty: Penalty,
) -> Result<Option<Tensor>> {
    // fit gathers x twice, sharing both inputs here picks a different blas kernel and changes the last bits
    let (gram, l2) = match penalty {
        Penalty::Fit(_, l2) => (x.tr().matmul(&x.copy()), l2),
        Penalty::Debias(l2) => (x.tr().matmul(x), l2),
    };
    let gram = gram / x.size()[0];
    let _ = gram.diagonal(0, 0, 1).g_add_scalar_(l2);
    let _ = gram.get(diagonal).get(diagonal).g_add_(b);
    let (factor, info) = {
        // for small systems starting another team of threads costs more than the factorization
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        let _limit =
            (gram.device() == Device::Cpu && gram.size()[0] <= 256).then(openmp::single_thread);
        gram.f_linalg_cholesky_ex(false, false)?
    };
    if matches!(penalty, Penalty::Fit(..)) {
        let diag = factor.diagonal(0, 0, 1);
        let good = info.eq(0).logical_and(&(diag.max() / diag.min()).lt(300.));
        if good.int64_value(&[]) == 0 {
            return Ok(None);
        }
    }
    let solved = rhs
        .unsqueeze(1)
        .f_cholesky_solve(&factor, false)?
        .squeeze_dim(1);
    Ok(Some(solved))
}

struct Batch<'a> {
    x: Tensor,
    penalty: Penalty,
    offset: i64,
    rows: &'a [i64],
    valid: &'a mut [bool],
    state: State,
    trial: State,
    b: Tensor,
    c: Tensor,
    fixed: Option<Vec<Support>>,
}

impl Batch<'_> {
    fn propose(self) -> Result<()> {
        let _guard = tch::no_grad_guard();
        for (i, &row) in self.rows.iter().enumerate() {
            let mut next = State {
                omega: self.trial.omega.get(i as i64),
                d: self.trial.d.get(i as i64),
            };
            let coeff = (self.b.get(i as i64), self.c.get(i as i64));
            let diagonal = row + self.offset;
            match self.penalty {
                Penalty::Fit(l1, _) => {
                    let wd = self.state.omega.get(row) + self.state.d.get(row);
                    self.valid[i] = self.fit_row(wd, diagonal, &mut next, l1, coeff)?;
                }
                Penalty::Debias(_) => {
                    let support = &self.fixed.as_ref().context("missing debias support")?[i];
                    self.debias_row(coeff, diagonal, &mut next, support)?;
                }
            }
        }
        Ok(())
    }

    fn fit_row(
        &self,
        wd: Tensor,
        diagonal: i64,
        next: &mut State,
        l1: f64,
        (b, c): (Tensor, Tensor),
    ) -> Result<bool> {
        let x = &self.x;
        let _ = wd.get(diagonal).zero_();
        let positive = nonzero(&wd.gt(l1));
        let negative = nonzero(&wd.lt(-l1));
        let first = Tensor::full([1], diagonal, (Kind::Int64, x.device()));
        // keep the diagonal first, then positive and negative columns in their original order
        let columns = Tensor::cat(&[&first, &positive, &negative], 0);
        let active = columns.narrow(0, 1, columns.size()[0] - 1);
        let rhs = Tensor::full(columns.size(), l1, (x.kind(), x.device()));
        rhs.get(0).copy_(&c);
        let _ = rhs
            .narrow(0, 1 + positive.size()[0], negative.size()[0])
            .fill_(-l1);

        let selected = x.index_select(1, &columns);
        let Some(solved) = solve_active(&selected, &(-&rhs), 0, &b, self.penalty)? else {
            return Ok(false);
        };
        let off_diag = solved.narrow(0, 1, active.size()[0]);
        let y = x.select(1, diagonal) * solved.get(0)
            + selected.narrow(1, 1, active.size()[0]).matmul(&off_diag);
        let mut dual = -x.tr().matmul(&y) / x.size()[0];
        dual.get(diagonal).copy_(&(b * solved.get(0) + c));
        let _ = dual.index_copy_(0, &active, &rhs.narrow(0, 1, active.size()[0]));
        next.d.copy_(&dual);
        let _ = next.omega.index_copy_(0, &columns, &solved);
        Ok(true)
    }

    fn debias_row(
        &self,
        (b, c): (Tensor, Tensor),
        diagonal: i64,
        next: &mut State,
        fixed: &Support,
    ) -> Result<()> {
        let x = &self.x;
        let selected = x.index_select(1, &fixed.columns);
        let rhs = Tensor::zeros(fixed.columns.size(), (x.kind(), x.device()));
        rhs.get(fixed.diagonal).copy_(&(-&c));
        let solved = solve_active(&selected, &rhs, fixed.diagonal, &b, self.penalty)?
            .context("debias solve failed")?;
        let _ = next.omega.index_copy_(0, &fixed.columns, &solved);
        let mut dual = (-next.omega.matmul(&x.tr())).matmul(x) / x.size()[0];
        let _ = dual.index_fill_(0, &fixed.columns, 0.);
        dual.get(diagonal)
            .copy_(&(b * solved.get(fixed.diagonal) + c));
        next.d.copy_(&dual);
        Ok(())
    }
}

impl Problem<'_> {
    fn proposals(
        &self,
        state: &State,
        rows: &Tensor,
        fixed: Option<&[Support]>,
    ) -> Result<(Tensor, State)> {
        let size = [rows.size()[0], self.x.size()[1]];
        let options = (self.x.kind(), self.x.device());
        let trial = State {
            omega: Tensor::zeros(size, options),
            d: Tensor::empty(size, options),
        };
        // one elementwise pass over the diagonal keeps the scalar math off the per-row path
        let diag = |x: &Tensor| x.diagonal(self.offset, 0, 1).index_select(0, rows);
        let (b, c) = coefficients(&(diag(&state.omega) + diag(&state.d)));
        let indices = Vec::<i64>::try_from(rows.to_device(Device::Cpu))?;
        // skip the pool for small batches and when the partitions already use all the threads
        const MIN_BATCH: usize = 12;
        let workers = self.cfg.total_device.min(self.cfg.row_divide).max(1);
        let lanes = if self.x.device() == Device::Cpu {
            (tch::get_num_threads() as usize / workers)
                .min(indices.len() / MIN_BATCH)
                .clamp(1, 4)
        } else {
            1
        };
        // rows with more active columns take longer, leave a few extra chunks for rayon to pick up
        let chunk = if lanes > 1 {
            indices.len().div_ceil(lanes * 4).max(4)
        } else {
            indices.len()
        };
        // batches read the same iterate and write disjoint row slices, then line search runs in row order
        let mut valid = vec![true; indices.len()];
        let batches = indices
            .chunks(chunk)
            .zip(valid.chunks_mut(chunk))
            .enumerate()
            .map(|(i, (rows, valid))| {
                let slice = |t: &Tensor| t.narrow(0, (i * chunk) as i64, rows.len() as i64);
                Batch {
                    x: self.x.shallow_clone(),
                    penalty: self.penalty,
                    offset: self.offset,
                    rows,
                    valid,
                    state: state.shallow_clone(),
                    trial: State {
                        omega: slice(&trial.omega),
                        d: slice(&trial.d),
                    },
                    b: slice(&b),
                    c: slice(&c),
                    fixed: fixed.map(|support| {
                        rows.iter()
                            .map(|&r| support[r as usize].shallow_clone())
                            .collect()
                    }),
                }
            });
        if lanes == 1 {
            for batch in batches {
                batch.propose()?;
            }
        } else {
            batches
                .collect::<Vec<_>>()
                .into_par_iter()
                .try_for_each(Batch::propose)?;
        }
        if valid.iter().all(|&ok| ok) {
            return Ok((rows.shallow_clone(), trial));
        }
        let keep = nonzero(&Tensor::from_slice(&valid).to_device(rows.device()));
        Ok((rows.index_select(0, &keep), trial.select(&keep)))
    }

    pub(super) fn newton_step(
        &self,
        state: &mut State,
        rows: &Tensor,
        converged: &mut Tensor,
        fixed: Option<&[Support]>,
    ) -> Result<Tensor> {
        let (eligible, mut trial) = self.proposals(state, rows, fixed)?;
        if eligible.numel() == 0 {
            return Ok(eligible);
        }
        let (f2, rejected) = self.backtrack(
            &state.select(&eligible),
            &mut trial,
            &(&eligible + self.offset),
        );
        let accepted = nonzero(&rejected.logical_not());
        if accepted.numel() == eligible.numel() {
            state.update(&eligible, &trial);
        } else {
            state.update(
                &eligible.index_select(0, &accepted),
                &trial.select(&accepted),
            );
        }

        // failed fit rows go to the proximal step, debias keeps the old row but checks the last trial's f2
        let (eligible, f2) = if fixed.is_none() && accepted.numel() != eligible.numel() {
            (
                eligible.index_select(0, &accepted),
                f2.index_select(0, &accepted),
            )
        } else {
            (eligible, f2)
        };
        let pending = f2.gt(self.cfg.eps);
        let _ = converged.index_fill_(0, &eligible.masked_select(&pending.logical_not()), 1);
        Ok(eligible.masked_select(&pending))
    }

    fn backtrack(&self, old: &State, next: &mut State, diag: &Tensor) -> (Tensor, Tensor) {
        let rho = self.cfg.rho;
        let sigma = self.cfg.sigma;
        let before = self.f2(old, diag);
        let mut f2 = self.f2(next, diag);
        let mut rejected = f2.gt_tensor(&(&before * (1. - 2. * sigma)));
        let mut step = 1.;
        for _ in 0..self.cfg.max_inner {
            let rows = nonzero(&rejected);
            if rows.numel() == 0 {
                break;
            }
            step *= rho;
            let shrink = |a: &Tensor, b: &Tensor| {
                a.index_select(0, &rows) * (1. - rho) + b.index_select(0, &rows) * rho
            };
            let trial = State {
                omega: shrink(&old.omega, &next.omega),
                d: shrink(&old.d, &next.d),
            };
            let after = self.f2(&trial, &diag.index_select(0, &rows));
            let retry =
                after.gt_tensor(&(before.index_select(0, &rows) * (1. - 2. * sigma * step)));
            next.update(&rows, &trial);
            let _ = f2.index_copy_(0, &rows, &after);
            let _ = rejected.index_copy_(0, &rows, &retry);
        }
        (f2, rejected)
    }
}
