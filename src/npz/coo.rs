use anyhow::{Result, ensure};
use tch::{Device, Kind, Tensor, kind::Element};

use super::{Csr, Matrix, cumulative, validate};

impl Matrix {
    pub fn to_coo(&self, kind: Kind, device: Device) -> Result<Tensor> {
        ensure!(
            matches!(kind, Kind::Float | Kind::Double),
            "expected a real floating point tensor"
        );
        match self {
            Self::F32(m) => coo(m, kind, device),
            Self::F64(m) => coo(m, kind, device),
        }
    }
}

fn coo<T: Element>(m: &Csr<T>, kind: Kind, device: Device) -> Result<Tensor> {
    validate(m)?;
    let mut indices = Vec::with_capacity(2 * m.data.len());
    for (i, span) in m.indptr.windows(2).enumerate() {
        indices.extend(std::iter::repeat_n(i as i64, span[1] - span[0]));
    }
    indices.extend(m.indices.iter().map(|&j| j as i64));
    let indices = Tensor::f_from_slice(&indices)?
        .view([2, m.data.len() as i64])
        .f_to_device(device)?;
    let values = Tensor::f_from_slice(&m.data)?
        .f_to_kind(kind)?
        .f_to_device(device)?;
    Ok(Tensor::f_sparse_coo_tensor_indices_size(
        &indices,
        &values,
        m.shape.map(|s| s as i64),
        (kind, device),
        false,
    )?
    .f_coalesce()?)
}

pub(super) fn from_coo<T: Element + Copy>(t: &Tensor) -> Result<Csr<T>> {
    let (rows, cols) = t.size2()?;
    ensure!(t.sparse_dim() == 2, "expected a 2d coo tensor");
    let t = t.f_coalesce()?;
    let indices = t.indices().f_to_device(Device::Cpu)?;
    let i = Vec::<i64>::try_from(indices.get(0))?;
    let j = Vec::<i64>::try_from(indices.get(1))?;
    let mut indptr = vec![0; rows as usize + 1];
    for row in i {
        ensure!((0..rows).contains(&row), "coo row out of bounds");
        indptr[row as usize + 1] += 1;
    }
    cumulative(&mut indptr);
    let mut data = vec![T::ZERO; j.len()];
    t.values().f_copy_data(&mut data, j.len())?;
    let m = Csr {
        shape: [rows as u64, cols as u64],
        indices: j.into_iter().map(|col| col as u64).collect(),
        indptr,
        data,
    };
    validate(&m)?;
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coo_roundtrip_sums_duplicates_and_preserves_empty_rows() -> Result<()> {
        let input = Matrix::F64(Csr {
            shape: [3, 4],
            indptr: vec![0, 2, 2, 3],
            indices: vec![2, 2, 3],
            data: vec![1., 2., -2.],
        });
        let t = input.to_coo(Kind::Float, Device::Cpu)?;
        assert!(t.is_coalesced());
        assert_eq!(
            Matrix::from_tensor(&t)?,
            Matrix::F32(Csr {
                shape: [3, 4],
                indptr: vec![0, 1, 1, 2],
                indices: vec![2, 3],
                data: vec![3., -2.],
            })
        );
        Ok(())
    }
}
