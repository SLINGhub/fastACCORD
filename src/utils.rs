use std::ops::Range;

use anyhow::{Result, ensure};
use tch::{Device, Kind, Tensor};

pub fn partition_range(rows: Range<usize>, count: usize) -> Result<Vec<Range<usize>>> {
    ensure!(!rows.is_empty(), "empty row range");
    ensure!(
        count > 0 && count <= rows.len(),
        "row_divide must be between 1 and the number of rows"
    );
    let (step, extra) = (rows.len() / count, rows.len() % count);
    let mut start = rows.start;
    Ok((0..count)
        .map(|i| {
            let end = start + step + usize::from(i < extra);
            let part = start..end;
            start = end;
            part
        })
        .collect())
}

pub fn l2_label(l2: f64, tol: f64) -> i64 {
    if l2.abs() <= tol {
        0
    } else {
        (-l2.log10() * 10.0).round_ties_even() as i64
    }
}

pub fn lambda_mat(
    split: &[usize],
    rows: Range<usize>,
    lambdas: (f64, f64),
    options: (Kind, Device),
) -> Result<Tensor> {
    ensure!(
        split.len() >= 2 && split[0] == 0 && split.is_sorted(),
        "expected sorted block boundaries starting at 0"
    );
    let p = split[split.len() - 1];
    ensure!(!rows.is_empty() && rows.end <= p, "invalid partition");
    let lambda = Tensor::full([rows.len() as i64, p as i64], lambdas.1, options);
    for block in split.windows(2) {
        // a partition can start halfway through a diagonal block
        let start = rows.start.max(block[0]);
        let end = rows.end.min(block[1]);
        if start < end {
            let _ = lambda
                .narrow(0, (start - rows.start) as i64, (end - start) as i64)
                .narrow(1, block[0] as i64, (block[1] - block[0]) as i64)
                .fill_(lambdas.0);
        }
    }
    let _ = lambda.diagonal(rows.start as i64, 0, 1).zero_();
    Ok(lambda)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extra_rows_go_to_the_first_parts() {
        assert_eq!(partition_range(7..15, 3).unwrap(), [7..10, 10..13, 13..15]);
        assert!(partition_range(0..5, 0).is_err());
        assert!(partition_range(0..5, 6).is_err());
    }

    #[test]
    fn block_penalties_follow_the_global_diagonal() -> Result<()> {
        let m = lambda_mat(&[0, 2, 5], 1..4, (1., 2.), (Kind::Double, Device::Cpu))?;
        assert_eq!(
            Vec::<f64>::try_from(m.flatten(0, -1))?,
            [1., 0., 2., 2., 2., 2., 2., 0., 1., 1., 2., 2., 1., 0., 1.]
        );
        assert_eq!(l2_label(0.01, 1e-7), 20);
        assert_eq!(l2_label(1e-8, 1e-7), 0);
        Ok(())
    }
}
