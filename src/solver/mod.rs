mod newton;
mod proximal;
pub mod sparse;

use std::ops::Range;

use anyhow::{Result, ensure};
use tch::{Kind, Tensor};

use crate::{Config, Logger, Penalty};

#[derive(Debug)]
pub struct Solution {
    pub omega: Tensor,
    pub finished: bool,
}

pub fn accord_snh(
    x: &Tensor,
    (l1, l2): (f64, f64),
    cfg: &Config,
    log: &Logger,
    rows: Range<usize>,
    omega: Option<Tensor>,
) -> Result<Solution> {
    solve(x, Penalty::Fit(l1, l2), cfg, log, rows, omega)
}

pub fn accord_snh_deb(
    x: &Tensor,
    l2: f64,
    cfg: &Config,
    log: &Logger,
    rows: Range<usize>,
    omega: Tensor,
) -> Result<Solution> {
    solve(x, Penalty::Debias(l2), cfg, log, rows, Some(omega))
}

pub fn solve(
    x: &Tensor,
    penalty: Penalty,
    cfg: &Config,
    log: &Logger,
    rows: Range<usize>,
    omega: Option<Tensor>,
) -> Result<Solution> {
    let _guard = tch::no_grad_guard();
    cfg.validate_solver(penalty.mode())?;
    let (n, p) = x.size2()?;
    ensure!(
        n > 0 && !rows.is_empty() && rows.end <= p as usize,
        "invalid rows {rows:?} for {n} x {p} input"
    );
    ensure!(
        !x.is_sparse() && matches!(x.kind(), Kind::Float | Kind::Double),
        "expected dense float32 or float64 input"
    );
    let (l1, l2) = match penalty {
        Penalty::Fit(l1, l2) => (l1, l2),
        Penalty::Debias(l2) => (0., l2),
    };
    ensure!(
        l1 >= 0. && l1.is_finite() && l2 >= 0. && l2.is_finite(),
        "invalid penalty"
    );
    let offset = rows.start as i64;
    let count = rows.len() as i64;
    let problem = Problem {
        x,
        penalty,
        cfg,
        log,
        offset,
    };
    let omega = match omega {
        Some(m) => {
            ensure!(
                m.size() == [count, p],
                "expected {count} x {p} omega, got {:?}",
                m.size()
            );
            ensure!(
                !m.is_sparse() && m.kind() == x.kind() && m.device() == x.device(),
                "omega must be dense and match the dtype and device of x"
            );
            m
        }
        None => {
            ensure!(
                matches!(penalty, Penalty::Fit(..)),
                "debiasing requires a fitted omega"
            );
            let m = Tensor::zeros([count, p], (x.kind(), x.device()));
            let _ = m.diagonal(offset, 0, 1).fill_(1.);
            m
        }
    };
    match penalty {
        Penalty::Fit(..) => problem.fit(omega, l1, l2),
        Penalty::Debias(..) => problem.debias(omega, l2),
    }
}

struct Problem<'a> {
    x: &'a Tensor,
    penalty: Penalty,
    cfg: &'a Config,
    log: &'a Logger,
    offset: i64,
}

struct State {
    omega: Tensor,
    d: Tensor,
}

impl State {
    fn new(x: &Tensor, omega: Tensor, l2: f64) -> Self {
        let d = (-omega.matmul(&x.tr()))
            .matmul(x)
            .g_div_scalar_(x.size()[0])
            .g_sub_(&(&omega * l2));
        Self { omega, d }
    }

    fn shallow_clone(&self) -> Self {
        Self {
            omega: self.omega.shallow_clone(),
            d: self.d.shallow_clone(),
        }
    }

    fn select(&self, rows: &Tensor) -> Self {
        // masks always return sorted, unique rows, so a full selection can share both tensors
        if rows.numel() == self.omega.size()[0] as usize
            && self.omega.is_contiguous()
            && self.d.is_contiguous()
        {
            return self.shallow_clone();
        }
        Self {
            omega: self.omega.index_select(0, rows),
            d: self.d.index_select(0, rows),
        }
    }

    fn update(&mut self, rows: &Tensor, other: &Self) {
        if rows.numel() == self.omega.size()[0] as usize {
            self.omega.copy_(&other.omega);
            self.d.copy_(&other.d);
            return;
        }
        let _ = self.omega.index_copy_(0, rows, &other.omega);
        let _ = self.d.index_copy_(0, rows, &other.d);
    }
}

fn threshold(mut x: Tensor, lambda: f64) -> Tensor {
    // x is a temporary, reuse its storage for the magnitude and the thresholded result
    let sign = x.sign();
    x.abs_().g_sub_scalar_(lambda).clamp_min_(0.).g_mul_(&sign)
}

fn nonzero(mask: &Tensor) -> Tensor {
    mask.nonzero().squeeze_dim(1)
}

fn sum(x: &Tensor) -> f64 {
    x.sum(x.kind()).double_value(&[])
}

fn diagonal_residual(w: &Tensor, v: &Tensor) -> Tensor {
    (w - v - ((w + v).square() + 4.).sqrt()) / 2.
}

fn residual_norm(state: &State, diag: &Tensor, mut residual: Tensor) -> Tensor {
    let columns = diag.unsqueeze(1);
    let w = state.omega.gather(1, &columns, false);
    let v = state.d.gather(1, &columns, false);
    let _ = residual.scatter_(1, &columns, &diagonal_residual(&w, &v));
    residual
        .square_()
        .sum_dim_intlist(1, false, state.omega.kind())
        / 2.
}

impl Problem<'_> {
    fn f2(&self, state: &State, diag: &Tensor) -> Tensor {
        let State { omega, d } = state;
        let residual = match self.penalty {
            Penalty::Fit(l1, _) => omega - threshold(omega + d, l1),
            Penalty::Debias(_) => (-d).where_scalarother(&omega.abs().gt(self.cfg.eps), 0.),
        };
        residual_norm(state, diag, residual)
    }

    fn fit(&self, omega: Tensor, l1: f64, l2: f64) -> Result<Solution> {
        let cfg = self.cfg;
        let (n, p) = self.x.size2()?;
        let count = omega.size()[0];
        let all = Tensor::arange(count, (Kind::Int64, self.x.device()));
        let mut state = State::new(self.x, omega, l2);
        let f2 = self.f2(&state, &(&all + self.offset));
        let mut converged = f2.lt(cfg.eps);
        self.log
            .info(format_args!("Penalty lambda: ({l1:.2}, {l2:.4})"))?;
        self.log
            .info(format_args!("Initial F2: {:6.4}", sum(&f2)))?;

        // the python solver uses n as a floor here even when max_active is smaller
        let limit = cfg.max_active.max(n as usize);
        for round in 0..cfg.max_round {
            let rows = nonzero(&converged.logical_not());
            if rows.numel() == 0 {
                self.log.info("All rows converged. Exiting.")?;
                break;
            }
            let mut newton = if limit >= p as usize {
                rows.shallow_clone()
            } else {
                let current = state.select(&rows);
                let active =
                    (current.omega + current.d)
                        .abs()
                        .gt(l1)
                        .sum_dim_intlist(1, false, Kind::Int64);
                rows.masked_select(&active.le(limit as i64))
            };
            if newton.numel() > 0 {
                self.log.info(format_args!(
                    "({round:3}) {} rows for Newton update",
                    newton.numel()
                ))?;
                for _ in 0..cfg.max_inner {
                    newton = self.newton_step(&mut state, &newton, &mut converged, None)?;
                    if newton.numel() == 0 {
                        break;
                    }
                }
            }
            let remaining = nonzero(&converged.logical_not());
            if remaining.numel() > 0 {
                let start = state.omega.index_select(0, &remaining);
                let (next, _) =
                    self.proximal(start, &(&remaining + self.offset), (l1, l2), Some(round))?;
                state.update(&remaining, &next);
            }

            let f2 = self.f2(&state.select(&rows), &(&rows + self.offset));
            let _ = converged.index_fill_(0, &rows.masked_select(&f2.lt(cfg.eps)), 1);
            self.log
                .info(format_args!("({round:3}) Round F2: {:6.4}", sum(&f2)))?;
            let done = converged.sum(Kind::Int64).int64_value(&[]);
            self.log
                .info(format_args!("{done}/{count} rows converged."))?;
        }

        let remaining = nonzero(&converged.logical_not());
        let mut finished = true;
        if remaining.numel() > 0 {
            self.log.info("Shifting to ACCORD-only phase.")?;
            let start = state.omega.index_select(0, &remaining);
            let (next, ended) =
                self.proximal(start, &(&remaining + self.offset), (l1, l2), None)?;
            let _ = state.omega.index_copy_(0, &remaining, &next.omega);
            finished = ended;
        }
        Ok(Solution {
            omega: state.omega,
            finished,
        })
    }

    fn debias(&self, omega: Tensor, l2: f64) -> Result<Solution> {
        let count = omega.size()[0];
        let mut rows = Tensor::arange(count, (Kind::Int64, self.x.device()));
        let mut converged = Tensor::zeros([count], (Kind::Bool, self.x.device()));
        let mask = omega.abs().gt(self.cfg.eps);
        let support = newton::support(&mask, self.offset)?;
        let mut state = State::new(self.x, omega.where_scalarother(&mask, 0.), l2);
        let initial = self.f2(&state, &(&rows + self.offset));
        self.log.info(format_args!("Penalty lambda: {l2:.2}"))?;
        self.log
            .info(format_args!("Initial F2: {:6.4}", sum(&initial)))?;

        // debias always takes a newton step on the original support, even for small initial residuals
        for round in 0..self.cfg.max_round {
            if rows.numel() == 0 {
                self.log.info("All rows converged. Exiting.")?;
                break;
            }
            self.log.info(format_args!(
                "({round:3}) {} rows for Newton update",
                rows.numel()
            ))?;
            rows = self.newton_step(&mut state, &rows, &mut converged, Some(&support))?;
            self.log.info(format_args!(
                "{}/{count} rows converged.",
                count as usize - rows.numel()
            ))?;
            let f2 = self.f2(&state.select(&rows), &(&rows + self.offset));
            self.log.info(format_args!("F2: {:6.4}", sum(&f2)))?;
        }

        // main_debias reports a completed run even when it hits max_round
        Ok(Solution {
            omega: state.omega,
            finished: true,
        })
    }
}
