use std::fs::File;
use std::io::{BufReader, Seek};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use npyz::{DType, Endianness, NpyFile, NpyHeader, Order, TypeChar};
use tch::{Device, Kind, Tensor};

pub fn read(path: &Path) -> Result<Tensor> {
    load(path).with_context(|| format!("reading {}", path.display()))
}

fn load(path: &Path) -> Result<Tensor> {
    let mut reader = BufReader::new(File::open(path)?);
    let header = NpyHeader::from_reader(&mut reader)?;
    let &[rows, cols] = header.shape() else {
        bail!("expected a 2d array, got {:?}", header.shape());
    };
    ensure!(rows > 0 && cols > 0, "empty input matrix");
    let DType::Plain(dtype) = header.dtype() else {
        bail!("expected a real numeric array");
    };
    let width = dtype.size_field();
    let offset = reader.stream_position()?;
    let bytes = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(width))
        .context("npy shape overflow")?;
    let len = reader.get_ref().metadata()?.len();
    ensure!(
        len.checked_sub(offset) == Some(bytes),
        "npy payload size does not match its shape"
    );
    let fortran = header.order() == Order::Fortran;
    let rows = i64::try_from(rows)?;
    let cols = i64::try_from(cols)?;

    // map native float arrays once so all cpu workers can share the same pages
    let kind = match (dtype.type_char(), width) {
        (TypeChar::Float, 2) => Some(Kind::Half),
        (TypeChar::Float, 4) => Some(Kind::Float),
        (TypeChar::Float, 8) => Some(Kind::Double),
        _ => None,
    };
    let values = if let (Some(kind), Some(name)) = (kind, path.to_str())
        && dtype.endianness() == Endianness::of_machine()
        && offset % width == 0
    {
        let mapped = Tensor::f_from_file(
            name,
            false,
            i64::try_from(len / width)?,
            (kind, Device::Cpu),
        )?;
        mapped.f_narrow(0, (offset / width) as i64, (bytes / width) as i64)?
    } else {
        let npy = NpyFile::with_header(header, reader);
        match (dtype.type_char(), width) {
            (TypeChar::Bool, 1) => Tensor::f_from_slice(&npy.into_vec::<bool>()?)?,
            (TypeChar::Float, 2) => Tensor::f_from_slice(&npy.into_vec::<npyz::half::f16>()?)?,
            (TypeChar::Float, 4) => Tensor::f_from_slice(&npy.into_vec::<f32>()?)?,
            (TypeChar::Float, 8) => Tensor::f_from_slice(&npy.into_vec::<f64>()?)?,
            (TypeChar::Int, 1) => Tensor::f_from_slice(&npy.into_vec::<i8>()?)?,
            (TypeChar::Int, 2) => Tensor::f_from_slice(&npy.into_vec::<i16>()?)?,
            (TypeChar::Int, 4) => Tensor::f_from_slice(&npy.into_vec::<i32>()?)?,
            (TypeChar::Int, 8) => Tensor::f_from_slice(&npy.into_vec::<i64>()?)?,
            (TypeChar::Uint, 1) => Tensor::f_from_slice(&npy.into_vec::<u8>()?)?,
            (TypeChar::Uint, 2) => unsigned(npy.into_vec::<u16>()?)?,
            (TypeChar::Uint, 4) => unsigned(npy.into_vec::<u32>()?)?,
            (TypeChar::Uint, 8) => Tensor::f_from_slice(
                &npy.into_vec::<u64>()?
                    .into_iter()
                    .map(|v| v as f64)
                    .collect::<Vec<_>>(),
            )?,
            _ => bail!("unsupported numpy dtype {dtype}"),
        }
    };
    Ok(if fortran {
        values.view([cols, rows]).tr()
    } else {
        values.view([rows, cols])
    })
}

fn unsigned<T: Into<i64>>(values: Vec<T>) -> Result<Tensor> {
    Ok(Tensor::f_from_slice(
        &values.into_iter().map(Into::into).collect::<Vec<_>>(),
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn sample_matches_torch_reader() -> Result<()> {
        let path = Path::new("data_sample/X_100.npy");
        let x = read(path)?;
        assert_eq!(x.size(), [50, 100]);
        assert_eq!(x.kind(), Kind::Double);
        assert!(x.equal(&Tensor::read_npy(path)?));
        Ok(())
    }

    #[test]
    fn big_endian_fortran_and_truncation() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("x.npy");
        let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
        let header = "{'descr': '>f4', 'fortran_order': True, 'shape': (2, 3), }";
        bytes.extend(118_u16.to_le_bytes());
        bytes.extend(format!("{header:<117}\n").as_bytes());
        for value in [1_f32, 4., 2., 5., 3., 6.] {
            bytes.extend(value.to_be_bytes());
        }
        fs::write(&path, &bytes)?;
        let x = read(&path)?;
        assert_eq!(x.stride(), [1, 2]);
        assert_eq!(Vec::<f32>::try_from(x.get(1))?, [4., 5., 6.]);
        fs::write(&path, &bytes[..bytes.len() - 1])?;
        assert!(read(&path).is_err());
        Ok(())
    }
}
