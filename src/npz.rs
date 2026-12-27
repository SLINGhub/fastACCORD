mod archive;
mod coo;

use std::fs;
use std::ops::Range;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use npyz::npz::NpzArchive;
use npyz::sparse::Sparse;
use npyz::{DType, Order, TypeChar};
use tch::{Device, Kind, Tensor, kind::Element};

pub use npyz::sparse::Csr;

#[derive(Debug, PartialEq)]
pub enum Matrix {
    F32(Csr<f32>),
    F64(Csr<f64>),
}

impl Matrix {
    pub fn shape(&self) -> [u64; 2] {
        match self {
            Self::F32(m) => m.shape,
            Self::F64(m) => m.shape,
        }
    }

    pub(crate) fn storage_bytes(&self) -> usize {
        fn bytes<T>(m: &Csr<T>) -> usize {
            m.data.capacity() * size_of::<T>()
                + m.indices.capacity() * size_of::<u64>()
                + m.indptr.capacity() * size_of::<usize>()
        }
        match self {
            Self::F32(m) => bytes(m),
            Self::F64(m) => bytes(m),
        }
    }

    pub fn from_tensor(t: &Tensor) -> Result<Self> {
        match t.kind() {
            Kind::Float => Ok(Self::F32(compress(t)?)),
            Kind::Double => Ok(Self::F64(compress(t)?)),
            kind => bail!("unsupported omega dtype {kind:?}"),
        }
    }

    pub fn rows(&self, rows: Range<usize>) -> Result<Tensor> {
        self.dense(rows, Order::C)
    }

    fn dense(&self, rows: Range<usize>, order: Order) -> Result<Tensor> {
        ensure!(
            !rows.is_empty() && rows.end <= self.shape()[0] as usize,
            "invalid row slice {rows:?} for shape {:?}",
            self.shape()
        );
        match self {
            Self::F32(m) => expand(m, rows, order),
            Self::F64(m) => expand(m, rows, order),
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        match self {
            Self::F32(m) => write(path, m),
            Self::F64(m) => write(path, m),
        }
    }
}

fn compress<T: Element + Copy + PartialEq>(t: &Tensor) -> Result<Csr<T>> {
    if t.is_sparse() {
        return coo::from_coo(t);
    }
    let (rows, cols) = t.size2()?;
    ensure!(rows > 0 && cols > 0, "cannot save an empty partition");
    let (rows, cols) = (rows as usize, cols as usize);
    let mut matrix = Csr {
        shape: [rows as u64, cols as u64],
        data: Vec::new(),
        indices: Vec::new(),
        indptr: Vec::with_capacity(rows + 1),
    };
    matrix.indptr.push(0);
    // copy a few rows at a time so saving doesn't need another dense omega
    let batch = (262_144 / cols).clamp(1, rows);
    let mut buffer = vec![T::ZERO; batch * cols];
    for start in (0..rows).step_by(batch) {
        let count = batch.min(rows - start);
        t.narrow(0, start as i64, count as i64)
            .f_copy_data(&mut buffer, count * cols)?;
        for row in buffer[..count * cols].chunks_exact(cols) {
            for (col, &v) in row.iter().enumerate() {
                if v != T::ZERO {
                    matrix.indices.push(col as u64);
                    matrix.data.push(v);
                }
            }
            matrix.indptr.push(matrix.data.len());
        }
    }
    Ok(matrix)
}

fn expand<T: Element>(m: &Csr<T>, rows: Range<usize>, order: Order) -> Result<Tensor> {
    let cols = i64::try_from(m.shape[1])?;
    let count = i64::try_from(rows.len())?;
    let len = count
        .checked_mul(cols)
        .context("dense partition size overflow")?;
    let ptr = m
        .indptr
        .get(rows.start..=rows.end)
        .context("missing csr row pointers")?;
    let span = ptr[0]..ptr[rows.len()];
    ensure!(
        ptr.is_sorted() && span.end <= m.data.len() && span.end <= m.indices.len(),
        "invalid csr row pointers"
    );
    let mut out = Tensor::f_zeros([len], (T::KIND, Device::Cpu))?;
    let mut positions = Vec::with_capacity(span.len());
    for (i, pair) in ptr.windows(2).enumerate() {
        for &col in &m.indices[pair[0]..pair[1]] {
            ensure!(col < m.shape[1], "csr column out of bounds");
            positions.push(match order {
                Order::C => i as i64 * cols + col as i64,
                Order::Fortran => col as i64 * count + i as i64,
            });
        }
    }
    // scipy adds repeated coordinates in the stored dtype before the precision conversion
    let _ = out.f_index_add_(
        0,
        &Tensor::f_from_slice(&positions)?,
        &Tensor::f_from_slice(&m.data[span])?,
    )?;
    Ok(match order {
        Order::C => out.view([count, cols]),
        Order::Fortran => out.view([cols, count]).tr(),
    })
}

pub(crate) struct WarmStart {
    matrix: Matrix,
    order: Order,
}

impl WarmStart {
    pub(crate) fn read(path: &Path) -> Result<Self> {
        read_archive(path).with_context(|| format!("reading sparse matrix {}", path.display()))
    }

    pub(crate) fn shape(&self) -> [u64; 2] {
        self.matrix.shape()
    }

    pub(crate) fn rows(&self, rows: Range<usize>) -> Result<Tensor> {
        self.matrix.dense(rows, self.order)
    }
}

pub fn read(path: &Path) -> Result<Matrix> {
    Ok(WarmStart::read(path)?.matrix)
}

fn read_archive(path: &Path) -> Result<WarmStart> {
    let mut archive = NpzArchive::open(path)?;
    let dtype = archive
        .by_name("data")?
        .context("missing data array")?
        .dtype();
    let DType::Plain(ty) = dtype else {
        bail!("expected a real numeric matrix")
    };
    match (ty.type_char(), ty.size_field()) {
        (TypeChar::Float, 4) => from_sparse(Sparse::<f32>::from_npz(&mut archive)?, Matrix::F32),
        (TypeChar::Float, 8) => from_sparse(Sparse::<f64>::from_npz(&mut archive)?, Matrix::F64),
        _ => bail!("unsupported sparse dtype {ty}"),
    }
}

fn from_sparse<T: Copy + Default>(
    sparse: Sparse<T>,
    wrap: fn(Csr<T>) -> Matrix,
) -> Result<WarmStart> {
    // scipy expands csc in column order, changing the strides can change the first matrix product
    let order = if matches!(sparse, Sparse::Csc(_)) {
        Order::Fortran
    } else {
        Order::C
    };
    Ok(WarmStart {
        matrix: wrap(to_csr(sparse)?),
        order,
    })
}

fn to_csr<T: Copy + Default>(sparse: Sparse<T>) -> Result<Csr<T>> {
    match sparse {
        Sparse::Csr(m) => {
            validate(&m)?;
            Ok(m)
        }
        Sparse::Csc(m) => {
            let [rows, cols] = m.shape;
            let transposed = Csr {
                shape: [cols, rows],
                data: m.data,
                indices: m.indices,
                indptr: m.indptr,
            };
            transpose(&transposed)
        }
        Sparse::Coo(m) => {
            ensure!(
                m.row.len() == m.col.len() && m.row.len() == m.data.len(),
                "inconsistent coo lengths"
            );
            let mut entries = m.row.into_iter().zip(m.col).zip(m.data).collect::<Vec<_>>();
            entries.sort_by_key(|e| e.0);
            let mut out = empty(m.shape, entries.len())?;
            for ((row, col), value) in entries {
                ensure!(
                    row < m.shape[0] && col < m.shape[1],
                    "coo index out of bounds"
                );
                out.indptr[row as usize + 1] += 1;
                out.indices.push(col);
                out.data.push(value);
            }
            cumulative(&mut out.indptr);
            Ok(out)
        }
        _ => bail!("expected a csr, csc or coo matrix"),
    }
}

pub(crate) fn empty<T>(shape: [u64; 2], capacity: usize) -> Result<Csr<T>> {
    let n = usize::try_from(shape[0])?
        .checked_add(1)
        .context("row count overflow")?;
    let mut indptr = Vec::new();
    indptr.try_reserve_exact(n)?;
    indptr.resize(n, 0);
    Ok(Csr {
        shape,
        data: Vec::with_capacity(capacity),
        indices: Vec::with_capacity(capacity),
        indptr,
    })
}

fn cumulative(ptr: &mut [usize]) {
    for i in 1..ptr.len() {
        ptr[i] += ptr[i - 1];
    }
}

pub(crate) fn transpose<T: Copy + Default>(m: &Csr<T>) -> Result<Csr<T>> {
    validate(m)?;
    let mut out = empty([m.shape[1], m.shape[0]], m.data.len())?;
    out.indices.resize(m.data.len(), 0);
    out.data.resize(m.data.len(), T::default());
    for &col in &m.indices {
        out.indptr[col as usize + 1] += 1;
    }
    cumulative(&mut out.indptr);
    let mut next = out.indptr.clone();
    for (row, span) in m.indptr.windows(2).enumerate() {
        for i in span[0]..span[1] {
            let pos = &mut next[m.indices[i] as usize];
            out.indices[*pos] = row as u64;
            out.data[*pos] = m.data[i];
            *pos += 1;
        }
    }
    Ok(out)
}

pub(crate) fn validate<T>(m: &Csr<T>) -> Result<()> {
    let [rows, cols] = m.shape;
    ensure!(
        rows <= isize::MAX as u64 && cols <= isize::MAX as u64,
        "invalid sparse shape {:?}",
        m.shape
    );
    ensure!(
        m.indptr.len() == rows as usize + 1 && m.indptr[0] == 0 && m.indptr.is_sorted(),
        "invalid csr indptr"
    );
    ensure!(
        m.indptr[rows as usize] == m.data.len() && m.indices.len() == m.data.len(),
        "inconsistent csr lengths"
    );
    ensure!(
        m.indices.iter().all(|&col| col < cols),
        "csr column out of bounds"
    );
    Ok(())
}

pub fn write<T: npyz::AutoSerialize + bytemuck::Pod>(path: &Path, matrix: &Csr<T>) -> Result<()> {
    stage(path, matrix)?
        .persist(path)
        .with_context(|| format!("saving {}", path.display()))?;
    Ok(())
}

// let independent archives compress together and still publish them in order
pub(crate) fn stage<T: npyz::AutoSerialize + bytemuck::Pod>(
    path: &Path,
    matrix: &Csr<T>,
) -> Result<tempfile::NamedTempFile> {
    validate(matrix)?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    // only replace a checkpoint once the zip directory and buffered data are on disk
    let mut temp = tempfile::NamedTempFile::new_in(parent)?;
    archive::save(temp.as_file_mut(), matrix)
        .with_context(|| format!("writing {}", path.display()))?;
    Ok(temp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_keeps_dtype_and_every_nonzero() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("nested/omega.npz");
        for kind in [Kind::Float, Kind::Double] {
            let x =
                Tensor::from_slice2(&[[0., 1e-15, -1.], [0., 0., 0.], [2., -0., 0.]]).to_kind(kind);
            let matrix = Matrix::from_tensor(&x)?;
            matrix.save(&path)?;
            let result = read(&path)?;
            assert_eq!(matrix, result);
            assert!(result.rows(1..3)?.equal(&x.narrow(0, 1, 2)));
        }
        Ok(())
    }

    #[test]
    fn rejects_invalid_pointers_and_columns() {
        let mut m = Csr {
            shape: [2, 2],
            indptr: vec![0, 2, 1],
            indices: vec![0],
            data: vec![1.],
        };
        assert!(validate(&m).is_err());
        m.indptr[1] = 0;
        m.indices[0] = 2;
        assert!(validate(&m).is_err());
    }

    #[test]
    fn csc_slices_keep_column_major_strides() -> Result<()> {
        let m = npyz::sparse::Csc {
            shape: [4, 3],
            indptr: vec![0, 2, 2, 3],
            indices: vec![2, 1, 1],
            data: vec![3., 4., 5.],
        };
        let start = from_sparse(Sparse::Csc(m), Matrix::F32)?;
        let rows = start.rows(1..3)?;
        assert_eq!(rows.stride(), [1, 2]);
        assert_eq!(
            Vec::<f32>::try_from(rows.flatten(0, -1))?,
            [4., 0., 5., 3., 0., 0.]
        );
        Ok(())
    }

    #[test]
    fn duplicate_coordinates_are_summed() -> Result<()> {
        let m = Matrix::F32(Csr {
            shape: [1, 2],
            indptr: vec![0, 2],
            indices: vec![1, 1],
            data: vec![1., 2.],
        });
        assert_eq!(Vec::<f32>::try_from(m.rows(0..1)?.get(0))?, [0., 3.]);
        Ok(())
    }
}
