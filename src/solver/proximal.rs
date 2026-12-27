use anyhow::Result;
use tch::{Kind, Tensor};

use super::{Problem, State, sum, threshold};

fn smooth(y: &Tensor, omega: &Tensor, n: i64, l2: f64) -> Tensor {
    // squaring the norm and summing squares can round differently in the line search
    (y.norm().square() / n + omega.norm().square() * l2) * 0.5
}

fn objective(g: &Tensor, omega: &Tensor, diag: &Tensor, l1: f64) -> Tensor {
    let kind = omega.kind();
    g - omega.gather(1, diag, false).log().sum(kind) + (omega.abs() * l1).sum(kind)
}

impl Problem<'_> {
    pub(super) fn proximal(
        &self,
        omega: Tensor,
        diag: &Tensor,
        (l1, l2): (f64, f64),
        round: Option<usize>,
    ) -> Result<(State, bool)> {
        let cfg = self.cfg;
        let n = self.x.size()[0];
        let columns = diag.unsqueeze(1);
        let y = omega.matmul(&self.x.tr());
        let mut g = smooth(&y, &omega, n, l2);
        let mut old = State {
            d: -(y.matmul(self.x) / n + &omega * l2),
            omega,
        };
        let initial = round.map(|_| sum(&self.f2(&old, diag)));
        let mut previous_f: Option<Tensor> = None;
        let nnz = |m: &Tensor| {
            m.abs().gt(cfg.eps).sum(Kind::Int64).int64_value(&[]) as f64 / m.size()[0] as f64
        };

        for i in 0..cfg.max_outer {
            let mut tau = cfg.tau_init;
            let mut j = 0;
            let grad = -&old.d;
            let (omega, y, next_g, q) = loop {
                let forward = &old.omega - &grad * tau;
                let w = forward.gather(1, &columns, false);
                let diagonal = (&w + (w.square() + 4. * tau).sqrt()) * 0.5;
                let mut trial = threshold(&forward, l1 * tau);
                let _ = trial.scatter_(1, &columns, &diagonal);
                let y = trial.matmul(&self.x.tr());
                let next_g = smooth(&y, &trial, n, l2);
                let delta = &trial - &old.omega;
                let q =
                    &g + (&delta * &grad).sum(trial.kind()) + delta.norm().square() / (2. * tau);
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
                d: -(y.matmul(self.x) / n + &omega * l2),
                omega,
            };

            if let (Some(round), Some(initial)) = (round, initial) {
                let f2 = sum(&self.f2(&next, diag));
                let improved = cfg.gamma * initial > f2;
                if improved || i % cfg.log_interval == 0 {
                    // prox logs use the previous smooth term in the python code
                    let f = objective(&g, &next.omega, &columns, l1).double_value(&[]);
                    self.log.info(format_args!("({round:3}) Prox round {i:02}: F2 = {f2:10.4}, tau = {tau:10.4}, f = {f:10.4}, nnz/row = {:6.2}", nnz(&next.omega)))?;
                }
                if improved {
                    return Ok((next, true));
                }
            } else if i % cfg.log_interval == 0 {
                // the accord-only stopping test runs at log intervals, even with a silent logger
                let f = objective(&next_g, &next.omega, &columns, l1);
                self.log.info(format_args!("Round {i:02}.{j}: tau = {tau:10.4}, f={:10.4}, g = {:10.4}, Q = {:10.4}, nnz/row = {:6.2}",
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
}
