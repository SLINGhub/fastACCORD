use anyhow::{Result, ensure};
use num_traits::Float;
use tch::{Kind, Tensor};

use super::{Csr, Score, diagonal, precision, row};

// these are the notebook's scoring constants, independent of the solver's eps and gamma
const EPS: f64 = 1e-5;
const GAMMA: f64 = 0.1;

pub(super) fn columns(x: &Tensor) -> Result<Vec<f64>> {
    let (n, p) = x.size2()?;
    let mut columns = vec![0.; x.numel()];
    let step = (262_144 / n).max(1);
    for start in (0..p).step_by(step as usize) {
        let count = step.min(p - start);
        let block = x.narrow(1, start, count).tr().f_to_kind(Kind::Double)?;
        block.f_copy_data(&mut columns[(start * n) as usize..], (count * n) as usize)?;
    }
    Ok(columns)
}

// numpy reduces contiguous values in eight lanes and splits larger blocks on an eight element boundary
fn pairwise(len: usize, values: &mut impl Iterator<Item = f64>) -> f64 {
    if len > 128 {
        let mid = len / 16 * 8;
        return pairwise(mid, values) + pairwise(len - mid, values);
    }
    let mut lanes = [0.; 8];
    for _ in 0..len / 8 {
        for sum in &mut lanes {
            *sum += values.next().expect("each column contributes n values");
        }
    }
    let [a, b, c, d, e, f, g, h] = lanes;
    let total = ((a + b) + (c + d)) + ((e + f) + (g + h));
    values.take(len % 8).fold(total, |sum, x| sum + x)
}

pub(super) fn compute<T: Float + Default + Into<f64>>(
    omega: &Csr<T>,
    x: &[f64],
    n: usize,
    penalty_idx: usize,
) -> Result<(Csr<f64>, Score)> {
    let diag = diagonal(omega)?;
    let p = diag.len();
    let theta = precision(omega, &diag)?;
    let log_diag = diagonal(&theta)?;
    ensure!(
        log_diag.iter().all(|&v| v >= EPS),
        "scoring threshold removes a diagonal entry"
    );
    let log_det = pairwise(p, &mut log_diag.into_iter().map(f64::ln));
    let mut nnz = 0;
    let mut outgoing = Vec::new();
    let mut incoming = Vec::new();
    // feed columns to the reduction in order without allocating a second n by p matrix
    let mut squares = diag.into_iter().enumerate().flat_map(|(j, d)| {
        let mut y = vec![0.; n];
        outgoing.clear();
        incoming.clear();
        let inverse: f64 = (T::one() / d).into();
        let own = &omega.indices[row(omega, j)];
        for k in row(&theta, j) {
            let value = theta.data[k];
            if value.abs() < EPS {
                continue;
            }
            let col = theta.indices[k];
            // scipy stores the transpose product first, promoting float32 sorts the merged column
            let list = if size_of::<T>() == 4 || own.binary_search(&col).is_ok() {
                &mut outgoing
            } else {
                &mut incoming
            };
            list.push((col as usize, value * inverse));
            nnz += 1;
        }
        for &(col, scale) in outgoing.iter().rev().chain(&incoming) {
            let source = &x[col * n..(col + 1) * n];
            for (v, &input) in y.iter_mut().zip(source) {
                *v = scale.mul_add(input, *v);
            }
        }
        y.into_iter().map(|v| v * v)
    });
    let norm = pairwise(x.len(), &mut squares);
    let num_params = (nnz - p) / 2;
    let bic = num_params as f64 * (n as f64).ln() + norm - n as f64 * log_det;
    let epbic = bic + 4. * GAMMA * num_params as f64 * (p as f64).ln();
    ensure!(
        epbic.is_finite(),
        "non-finite epBIC for penalty {penalty_idx}"
    );
    Ok((
        theta,
        Score {
            penalty_idx,
            num_params,
            bic,
            epbic,
        },
    ))
}
