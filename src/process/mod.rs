mod reference;
mod score;

pub use reference::read_reference;

use std::fs;
use std::io::Write;
use std::ops::Range;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use num_traits::Float;

use crate::npz::{self, Csr, Matrix};
use crate::runner::{append, checkpoint, run_hash};
use crate::utils::partition_range;
use crate::{Config, Logger, Mode, npy};

#[derive(Debug)]
pub struct Score {
    pub penalty_idx: usize,
    pub num_params: usize,
    pub bic: f64,
    pub epbic: f64,
}

fn row<T>(m: &Csr<T>, i: usize) -> Range<usize> {
    m.indptr[i]..m.indptr[i + 1]
}

fn diagonal<T: Float>(m: &Csr<T>) -> Result<Vec<T>> {
    npz::validate(m)?;
    ensure!(m.shape[0] == m.shape[1], "expected a square matrix");
    let mut diag = Vec::with_capacity(m.shape[0] as usize);
    for i in 0..m.shape[0] as usize {
        let span = row(m, i);
        let cols = &m.indices[span.clone()];
        ensure!(
            cols.windows(2).all(|w| w[0] < w[1]),
            "expected sorted, distinct columns in row {i}"
        );
        let k = cols
            .binary_search(&(i as u64))
            .ok()
            .with_context(|| format!("missing diagonal in row {i}"))?;
        let v = m.data[span.start + k];
        ensure!(
            v.is_finite() && v > T::zero(),
            "expected a positive diagonal in row {i}"
        );
        diag.push(v);
    }
    Ok(diag)
}

pub fn omega_to_theta(omega: &Matrix) -> Result<Csr<f64>> {
    match omega {
        Matrix::F32(m) => precision(m, &diagonal(m)?),
        Matrix::F64(m) => precision(m, &diagonal(m)?),
    }
}

fn precision<T: Float + Default + Into<f64>>(m: &Csr<T>, diag: &[T]) -> Result<Csr<f64>> {
    let transposed = npz::transpose(m)?;
    let mut theta = npz::empty(m.shape, m.data.len())?;
    // merge each row with its transpose so we never need a dense p by p matrix
    for i in 0..diag.len() {
        let mut a = row(m, i);
        let mut b = row(&transposed, i);
        while !a.is_empty() || !b.is_empty() {
            let left = if a.is_empty() {
                u64::MAX
            } else {
                m.indices[a.start]
            };
            let right = if b.is_empty() {
                u64::MAX
            } else {
                transposed.indices[b.start]
            };
            let col = left.min(right);
            let mut value = T::zero();
            if left == col {
                value = diag[i] * m.data[a.start];
                a.start += 1;
            }
            if right == col {
                value = value + transposed.data[b.start] * diag[col as usize];
                b.start += 1;
            }
            // scipy adds in the input precision before division promotes the result
            let value = value.into() * 0.5;
            if value != 0. {
                theta.indices.push(col);
                theta.data.push(value);
            }
        }
        theta.indptr[i + 1] = theta.data.len();
    }
    Ok(theta)
}

pub fn theta_to_pcor(theta: &Csr<f64>) -> Result<Csr<f64>> {
    let scale = diagonal(theta)?
        .into_iter()
        .map(|v| 1. / v.sqrt())
        .collect::<Vec<_>>();
    let mut upper = npz::empty(theta.shape, theta.data.len().div_ceil(2))?;
    for (i, &s) in scale.iter().enumerate() {
        upper.indices.push(i as u64);
        upper.data.push(1.);
        for k in row(theta, i) {
            let j = theta.indices[k] as usize;
            if j > i {
                upper.indices.push(j as u64);
                upper.data.push(-s * theta.data[k] * scale[j]);
            }
        }
        upper.indptr[i + 1] = upper.data.len();
    }
    Ok(upper)
}

fn extend<T>(m: &mut Csr<T>, part: Csr<T>) {
    let offset = m.data.len();
    m.shape[0] += part.shape[0];
    m.indptr
        .extend(part.indptr.into_iter().skip(1).map(|v| v + offset));
    m.indices.extend(part.indices);
    m.data.extend(part.data);
}

fn merge(cfg: &Config, mode: Mode, hash: &str, i: usize) -> Result<Matrix> {
    let mut result = None;
    for (task, rows) in partition_range(0..cfg.row_max, cfg.row_divide)?
        .iter()
        .enumerate()
    {
        let path = checkpoint(cfg, hash, i, task, mode);
        let part = npz::read(&path)?;
        ensure!(
            part.shape() == [rows.len() as u64, cfg.row_max as u64],
            "unexpected partition shape in {}",
            path.display()
        );
        match (&mut result, part) {
            (None, part) => result = Some(part),
            (Some(Matrix::F32(m)), Matrix::F32(part)) => extend(m, part),
            (Some(Matrix::F64(m)), Matrix::F64(part)) => extend(m, part),
            _ => bail!("mixed precisions in the partitions for penalty {i}"),
        }
    }
    result.context("no partitions to merge")
}

pub fn run(
    cfg: &Config,
    mode: Mode,
    results: &Path,
    reference: Option<&Path>,
    log: &Logger,
) -> Result<Vec<Score>> {
    cfg.validate(mode)?;
    let hash = run_hash(cfg, false)?;
    let x = npy::read(&cfg.data_file)?;
    let (n, p) = x.size2()?;
    ensure!(
        cfg.row_min == 0 && cfg.row_max == p as usize,
        "processing requires all {p} rows of omega"
    );
    let columns = score::columns(&x)?;
    drop(x);
    fs::create_dir_all(results)?;
    let base = results.join(cfg.out_file.file_name().context("missing output name")?);
    let suffix = if mode == Mode::Debias { "_debias" } else { "" };
    if let Some(path) = reference {
        let theta = read_reference(path, p as usize)?;
        let pcor = theta_to_pcor(&theta)?;
        npz::write(
            &append(&base, &format!("_{hash}_reference_theta.npz")),
            &theta,
        )?;
        npz::write(
            &append(&base, &format!("_{hash}_reference_pcor.npz")),
            &pcor,
        )?;
    }
    let mut scores = Vec::new();
    let mut csv = tempfile::NamedTempFile::new_in(results)?;
    writeln!(csv, "penalty_idx,num_params,bic,epbic")?;

    for i in cfg.l12_offset..cfg.l12.len() {
        let omega = merge(cfg, mode, &hash, i)?;
        let path = |name: &str| append(&base, &format!("_{hash}_{i}_{name}{suffix}.npz"));
        let (saved, computed) = rayon::join(
            || omega.save(&path("omega")),
            || match &omega {
                Matrix::F32(m) => score::compute(m, &columns, n as usize, i),
                Matrix::F64(m) => score::compute(m, &columns, n as usize, i),
            },
        );
        saved?;
        let (theta, score) = computed?;
        drop(omega);

        // if saving theta fails, drop the new pcor and leave the old one alone
        let pcor = path("pcor");
        let (saved, pending) = rayon::join(
            || npz::write(&path("theta"), &theta),
            || npz::stage(&pcor, &theta_to_pcor(&theta)?),
        );
        saved?;
        pending?
            .persist(&pcor)
            .with_context(|| format!("saving {}", pcor.display()))?;
        writeln!(
            csv,
            "{i},{},{},{}",
            score.num_params, score.bic, score.epbic
        )?;
        log.info(format_args!(
            "Penalty {i}  parameters {}  BIC {:.6}  epBIC {:.6}",
            score.num_params, score.bic, score.epbic
        ))?;
        scores.push(score);
    }
    csv.persist(append(&base, &format!("_{hash}_scores{suffix}.csv")))?;
    let best = scores
        .iter()
        .min_by(|a, b| a.epbic.total_cmp(&b.epbic))
        .context("no scores")?;
    log.info(format_args!(
        "Minimum epBIC at penalty {}",
        best.penalty_idx
    ))?;
    Ok(scores)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asymmetric_omega_produces_symmetric_precision_and_upper_correlations() -> Result<()> {
        let omega = Matrix::F64(Csr {
            shape: [3, 3],
            indptr: vec![0, 2, 3, 5],
            indices: vec![0, 1, 1, 0, 2],
            data: vec![2., 1., 3., -0.5, 1.],
        });
        let theta = omega_to_theta(&omega)?;
        assert_eq!(theta.indices, [0, 1, 2, 0, 1, 0, 2]);
        assert_eq!(theta.data, [4., 1., -0.25, 1., 9., -0.25, 1.]);
        let partial = theta_to_pcor(&theta)?;
        assert_eq!(partial.indptr, [0, 3, 4, 5]);
        assert_eq!(partial.data, [1., -1. / 6., 0.125, 1., 1.]);
        Ok(())
    }

    #[test]
    fn scoring_excludes_tiny_edges_but_keeps_them_for_export() -> Result<()> {
        let omega = Csr {
            shape: [2, 2],
            indptr: vec![0, 2, 3],
            indices: vec![0, 1, 1],
            data: vec![1., 1e-7, 1.],
        };
        let (theta, scores) = score::compute(&omega, &[1., 0., 0., 1.], 2, 1)?;
        assert_eq!(theta.data, [1., 5e-8, 5e-8, 1.]);
        assert_eq!(scores.num_params, 0);
        assert_eq!((scores.bic, scores.epbic), (2., 2.));
        Ok(())
    }
}
