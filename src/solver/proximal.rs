use anyhow::Result;
use tch::{Kind, Tensor};

use super::{Config, Logger, Problem, State, residual_norm, sparse, sum, threshold};

#[derive(Clone, Copy)]
pub(super) enum Weights<'a> {
    Uniform(f64, f64),
    Blocks(&'a Tensor),
}

impl Weights<'_> {
    fn shrink(self, x: Tensor, tau: f64) -> Tensor {
        match self {
            Self::Uniform(l1, _) => threshold(x, l1 * tau),
            Self::Blocks(lambda) => x.sign() * (x.abs() - lambda * tau).clamp_min(0.),
        }
    }

    fn merit(self, state: &State, diag: &Tensor) -> Tensor {
        let residual = &state.omega - self.shrink(&state.omega + &state.d, 1.);
        residual_norm(state, diag, residual)
    }

    fn dual(self, y: &Tensor, x: &Tensor, omega: &Tensor) -> Tensor {
        let mut grad = y.matmul(x).g_div_scalar_(x.size()[0]);
        if let Self::Uniform(_, l2) = self {
            let _ = grad.g_add_(&(omega * l2));
        }
        grad.neg_()
    }

    fn smooth(self, y: &Tensor, omega: &Tensor, n: i64) -> Tensor {
        // squaring the norm and summing squares can round differently in the line search
        let squared = y.norm().square();
        match self {
            Self::Uniform(_, l2) => (squared / n + omega.norm().square() * l2) * 0.5,
            Self::Blocks(_) => squared * 0.5 / n,
        }
    }

    fn objective(self, g: &Tensor, omega: &Tensor, diag: &Tensor) -> Tensor {
        let kind = omega.kind();
        let penalty = match self {
            Self::Uniform(l1, _) => omega.abs() * l1,
            Self::Blocks(lambda) => omega.abs() * lambda,
        };
        g - omega.gather(1, diag, false).log().sum(kind) + penalty.sum(kind)
    }
}

impl Problem<'_> {
    pub(super) fn proximal(
        &self,
        omega: Tensor,
        diag: &Tensor,
        (l1, l2): (f64, f64),
        round: Option<usize>,
    ) -> Result<(State, bool)> {
        iterate(
            self.x,
            omega,
            diag,
            Weights::Uniform(l1, l2),
            self.cfg,
            self.log,
            round,
        )
    }
}

pub(super) fn iterate(
    x: &Tensor,
    omega: Tensor,
    diag: &Tensor,
    weights: Weights<'_>,
    cfg: &Config,
    log: &Logger,
    round: Option<usize>,
) -> Result<(State, bool)> {
    let n = x.size()[0];
    let columns = diag.unsqueeze(1);
    let y = omega.f_matmul(&x.tr())?;
    let mut g = weights.smooth(&y, &omega, n);
    let mut old = State {
        d: weights.dual(&y, x, &omega),
        omega,
    };
    drop(y);
    let initial = match (round, weights) {
        (None, _) => None,
        (Some(i), Weights::Blocks(lambda)) => Some((
            i,
            sum(&sparse::obj_f2_sp(&old.omega, &old.d, lambda, diag)?),
        )),
        (Some(i), _) => Some((i, sum(&weights.merit(&old, diag)))),
    };
    // use the sparse initial omega for the first product, the gradient and subsequent iterates are dense
    if old.omega.is_sparse() {
        old.omega = old.omega.f_to_dense(None, false)?;
    }
    let mut previous_f: Option<Tensor> = None;
    let nnz = |m: &Tensor| {
        m.abs().gt(cfg.eps).sum(Kind::Int64).int64_value(&[]) as f64 / m.size()[0] as f64
    };

    for i in 0..cfg.max_outer {
        let mut tau = cfg.tau_init;
        let mut j = 0;
        // the next iterate replaces the dual, so we can use it for the gradient here
        let grad = old.d.neg_();
        let (omega, y, next_g, q) = loop {
            let forward = &old.omega - &grad * tau;
            let w = forward.gather(1, &columns, false);
            let diagonal = (&w + (w.square() + 4. * tau).sqrt()) * 0.5;
            let mut trial = weights.shrink(forward, tau);
            let _ = trial.scatter_(1, &columns, &diagonal);
            let y = trial.matmul(&x.tr());
            let next_g = weights.smooth(&y, &trial, n);
            let delta = &trial - &old.omega;
            let q = &g + (&delta * &grad).sum(trial.kind()) + delta.norm().square() / (2. * tau);
            if next_g.lt_tensor(&q).int64_value(&[]) != 0 {
                break (trial, y, next_g, q);
            }
            tau *= cfg.rho;
            if j + 1 == cfg.max_inner {
                break (trial, y, next_g, q);
            }
            j += 1;
        };
        let next = State {
            d: weights.dual(&y, x, &omega),
            omega,
        };

        if let Some((round, baseline)) = initial {
            let f2 = sum(&weights.merit(&next, diag));
            let improved = cfg.gamma * baseline > f2;
            if improved || i % cfg.log_interval == 0 {
                // only the uniform prox log uses the previous smooth term in python
                let term = if matches!(weights, Weights::Uniform(..)) {
                    &g
                } else {
                    &next_g
                };
                let f = weights
                    .objective(term, &next.omega, &columns)
                    .double_value(&[]);
                let density = nnz(&next.omega);
                match weights {
                    Weights::Uniform(..) => log.info(format_args!("({round:3}) Prox round {i:02}: F2 = {f2:10.4}, tau = {tau:10.4}, f = {f:10.4}, nnz/row = {density:6.2}"))?,
                    Weights::Blocks(_) => log.info(format_args!("Prox round {round:03}.{i:02}: tau = {tau:10.4}, F2 = {f2:10.4}, f = {f:10.4}, nnz/row = {density:6.2}"))?,
                }
            }
            if improved {
                return Ok((next, true));
            }
        } else if i % cfg.log_interval == 0 {
            // the accord-only stopping test runs at log intervals, even with a silent logger
            let f = weights.objective(&next_g, &next.omega, &columns);
            log.info(format_args!("Round {i:02}.{j}: tau = {tau:10.4}, f={:10.4}, g = {:10.4}, Q = {:10.4}, nnz/row = {:6.2}",
                f.double_value(&[]), next_g.double_value(&[]), q.double_value(&[]), nnz(&next.omega)))?;
            if let Some(last) = previous_f
                && ((last - &f) / f.abs()).double_value(&[]) <= cfg.eps
            {
                return Ok((next, true));
            }
            previous_f = Some(f);
        }

        // on exhaustion python swaps the buffers once more and returns the preceding omega with the latest gradient
        if i + 1 == cfg.max_outer {
            return Ok((
                State {
                    omega: old.omega,
                    d: next.d,
                },
                false,
            ));
        }
        old = next;
        g = next_g;
    }
    Ok((old, false))
}
