use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use anyhow::{Context, Result, ensure};

use crate::npz::{self, Csr};

pub fn read_reference(path: &Path, p: usize) -> Result<Csr<f64>> {
    let reader =
        BufReader::new(File::open(path).with_context(|| format!("opening {}", path.display()))?);
    read(reader, p).with_context(|| format!("reading reference {}", path.display()))
}

fn read(reader: impl BufRead, p: usize) -> Result<Csr<f64>> {
    let mut lines = reader.lines();
    let header = lines
        .next()
        .context("missing matrix market header")??
        .to_ascii_lowercase();
    let fields = header.split_whitespace().collect::<Vec<_>>();
    let ["%%matrixmarket", "matrix", "coordinate", "real", layout] = fields.as_slice() else {
        anyhow::bail!("expected a real coordinate matrix market file");
    };
    ensure!(
        matches!(*layout, "general" | "symmetric"),
        "unsupported matrix layout {layout}"
    );
    let mut lines = lines.filter(|line| match line {
        Ok(s) => !s.trim().is_empty() && !s.trim_start().starts_with('%'),
        Err(_) => true,
    });
    let size = lines.next().context("missing matrix dimensions")??;
    let sizes = size
        .split_whitespace()
        .map(str::parse::<usize>)
        .collect::<Result<Vec<_>, _>>()?;
    let &[rows, cols, nnz] = sizes.as_slice() else {
        anyhow::bail!("expected rows, columns and entry count");
    };
    ensure!(
        p > 0 && [rows, cols] == [p, p],
        "expected a {p} x {p} reference"
    );
    let mut entries = Vec::new();
    for i in 0..nnz {
        let line = lines
            .next()
            .with_context(|| format!("missing reference entry {}", i + 1))??;
        let mut fields = line.split_whitespace();
        let row: usize = fields.next().context("missing row")?.parse()?;
        let col: usize = fields.next().context("missing column")?.parse()?;
        let value: f64 = fields.next().context("missing value")?.parse()?;
        ensure!(
            fields.next().is_none() && value.is_finite(),
            "invalid reference entry {}",
            i + 1
        );
        ensure!(
            (1..=p).contains(&row) && (1..=p).contains(&col),
            "reference coordinate out of bounds"
        );
        // matrix market uses one-based indices and symmetric files store just one triangle
        entries.push(((row - 1, col - 1), value));
        if *layout == "symmetric" && row != col {
            entries.push(((col - 1, row - 1), value));
        }
    }
    ensure!(
        lines.next().transpose()?.is_none(),
        "more entries than declared"
    );
    entries.sort_by_key(|e| e.0);
    let mut matrix = npz::empty([p as u64, p as u64], entries.len())?;
    let mut entries = entries.into_iter().peekable();
    for row in 0..p {
        while let Some(((i, j), mut v)) = entries.next_if(|e| e.0.0 == row) {
            while let Some((_, extra)) = entries.next_if(|e| e.0 == (i, j)) {
                v += extra;
            }
            if v != 0. {
                matrix.indices.push(j as u64);
                matrix.data.push(v);
            }
        }
        matrix.indptr[row + 1] = matrix.data.len();
    }
    Ok(matrix)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_duplicate_entries_and_expands_symmetric_storage() -> Result<()> {
        let data = b"%%MatrixMarket matrix coordinate real symmetric\n% example\n2 2 4\n2 1 0.2\n1 1 1\n2 1 0.3\n2 2 2\n";
        let m = read(&data[..], 2)?;
        assert_eq!(m.indptr, [0, 2, 4]);
        assert_eq!(m.indices, [0, 1, 0, 1]);
        assert_eq!(m.data, [1., 0.5, 0.5, 2.]);
        Ok(())
    }

    #[test]
    fn rejects_missing_dimensions_and_invalid_entries() {
        for body in [
            "% truncated\n",
            "2 2 3\n1 1 1\n",
            "2 2 1\n0 1 1\n",
            "3 3 0\n",
            "2 2 1\n1 1 nan\n",
        ] {
            let file = format!("%%MatrixMarket matrix coordinate real general\n{body}");
            assert!(read(file.as_bytes(), 2).is_err());
        }
    }
}
