use anyhow::{Result, ensure};
use tch::{Kind, Tensor};

use super::proximal::{Weights, iterate};
use super::{Config, Logger, Solution, diagonal_residual};

fn check(omega: &Tensor, lambda: &Tensor, diag: &Tensor) -> Result<()> {
    let (rows, cols) = omega.size2()?;
    ensure!(
        rows > 0 && cols > 0 && lambda.size() == [rows, cols] && !lambda.is_sparse(),
        "incompatible block shapes"
    );
    ensure!(
        diag.size() == [rows] && diag.kind() == Kind::Int64,
        "expected one diagonal index per row"
    );
    ensure!(
        diag.min().int64_value(&[]) >= 0 && diag.max().int64_value(&[]) < cols,
        "diagonal index out of bounds"
    );
    ensure!(
        diag.device() == omega.device()
            && lambda.device() == omega.device()
            && lambda.kind() == omega.kind()
            && matches!(omega.kind(), Kind::Double | Kind::Float),
        "incompatible block dtypes or devices"
    );
    Ok(())
}

pub fn obj_f2_sp(omega: &Tensor, d: &Tensor, lambda: &Tensor, diag: &Tensor) -> Result<Tensor> {
    check(omega, lambda, diag)?;
    ensure!(
        !d.is_sparse()
            && d.size() == omega.size()
            && d.device() == omega.device()
            && d.kind() == omega.kind(),
        "incompatible dual matrix"
    );
    ensure!(
        omega.is_sparse() && omega.sparse_dim() == 2,
        "expected a coo matrix"
    );
    let omega = omega.f_coalesce()?;
    let on_diag = |m: &Tensor| {
        let indices = m.indices();
        indices
            .get(1)
            .eq_tensor(&diag.index_select(0, &indices.get(0)))
    };
    let w = omega.values().masked_select(&on_diag(&omega));
    ensure!(w.numel() == diag.numel(), "missing diagonal in coo matrix");
    let v = d.gather(1, &diag.unsqueeze(1), false).squeeze_dim(1);
    let prox = diagonal_residual(&w, &v);

    let z = d + &omega;
    let keep = z.abs().ge_tensor(lambda);
    let values = (z.sign() * (z.abs() - lambda)).masked_select(&keep);
    let threshold = Tensor::f_sparse_coo_tensor_indices_size(
        &keep.nonzero().tr(),
        &values,
        omega.size(),
        (d.kind(), d.device()),
        true,
    )?;
    let residual = (&omega - threshold).f_coalesce()?;
    let _ = residual
        .values()
        .f_masked_scatter_(&on_diag(&residual), &prox)?;
    Ok(residual
        .square()
        .f_sum_dim_intlist(1, false, d.kind())?
        .f_values()?
        / 2.)
}

fn scale_rows(omega: &Tensor, scale: &Tensor) -> Result<Tensor> {
    let indices = omega.indices();
    let values = omega.values() * scale.index_select(0, &indices.get(0));
    Ok(Tensor::f_sparse_coo_tensor_indices_size(
        &indices,
        &values,
        omega.size(),
        (omega.kind(), omega.device()),
        true,
    )?)
}

pub fn backtrack_line_search_sp(
    old: (&Tensor, &Tensor),
    next: (&Tensor, &Tensor),
    lambda: &Tensor,
    diag: &Tensor,
    cfg: &Config,
) -> Result<(Tensor, Tensor, Tensor)> {
    let (omega, d) = old;
    let before = obj_f2_sp(omega, d, lambda, diag)?;
    let omega = omega.f_coalesce()?;
    let mut after = obj_f2_sp(next.0, next.1, lambda, diag)?;
    let mut next_omega = next.0.f_coalesce()?;
    let mut next_d = next.1.shallow_clone();
    let mut step = 1.;
    for _ in 0..cfg.max_inner {
        let reject = after.gt_tensor(&(&before * (1. - 2. * cfg.sigma * step)));
        if reject.any().int64_value(&[]) == 0 {
            break;
        }
        step *= cfg.rho;
        // torch where doesn't support coo, scale the stored entries by their row instead
        let keep = reject.to_kind(d.kind()) * (1. - cfg.rho);
        let take = before.ones_like().masked_fill(&reject, cfg.rho);
        next_omega = (scale_rows(&omega, &keep)? + scale_rows(&next_omega, &take)?).f_coalesce()?;
        next_d = (d * (1. - cfg.rho) + &next_d * cfg.rho).where_self(&reject.unsqueeze(1), &next_d);
        after = obj_f2_sp(&next_omega, &next_d, lambda, diag)?;
    }
    Ok((after, next_omega, next_d))
}

fn blocks(
    x: &Tensor,
    omega: &Tensor,
    diag: &Tensor,
    lambda: &Tensor,
    cfg: &Config,
    log: &Logger,
    round: Option<usize>,
) -> Result<(super::State, bool)> {
    cfg.validate_solver(crate::Mode::Fit)?;
    let (n, p) = x.size2()?;
    check(omega, lambda, diag)?;
    ensure!(
        n > 0 && omega.size()[1] == p && x.kind() == omega.kind() && x.device() == omega.device(),
        "incompatible data and block"
    );
    let initial = if round.is_some() && !omega.is_sparse() {
        omega.f_to_sparse_sparse_dim(2)?
    } else {
        omega.shallow_clone()
    };
    iterate(x, initial, diag, Weights::Blocks(lambda), cfg, log, round)
}

pub fn proxg_update_sp(
    x: &Tensor,
    omega: &Tensor,
    diag: &Tensor,
    lambda: &Tensor,
    cfg: &Config,
    log: &Logger,
    round: usize,
) -> Result<(Tensor, Tensor)> {
    let (state, _) = blocks(
        x,
        omega,
        &diag.atleast_1d(),
        &lambda.atleast_2d(),
        cfg,
        log,
        Some(round),
    )?;
    Ok((state.omega, state.d))
}

pub fn accord_update_sp(
    x: &Tensor,
    omega: &Tensor,
    diag: &Tensor,
    lambda: &Tensor,
    cfg: &Config,
    log: &Logger,
) -> Result<Solution> {
    let (state, finished) = blocks(x, omega, diag, lambda, cfg, log, None)?;
    Ok(Solution {
        omega: state.omega,
        finished,
    })
}
