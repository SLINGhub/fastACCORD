use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};

use anyhow::Result;
use bytemuck::{Pod, cast_slice};
use npyz::AutoSerialize;
use npyz::zip::{CompressionMethod, DateTime, ZipArchive, ZipWriter, write::FileOptions};

use super::Csr;

type Writer<'a> = ZipWriter<BufWriter<&'a mut File>>;

pub(super) fn save<T: AutoSerialize + Pod>(file: &mut File, m: &Csr<T>) -> Result<()> {
    let mut zip = ZipWriter::new(BufWriter::new(&mut *file));
    // scipy writes these in insertion order and uses 32 bit indices when the entire matrix fits
    let large = m.shape.iter().any(|&n| n > i32::MAX as u64) || m.data.len() > i32::MAX as usize;
    indices(&mut zip, "indices.npy", m.indices.iter().copied(), large)?;
    indices(
        &mut zip,
        "indptr.npy",
        m.indptr.iter().map(|&v| v as u64),
        large,
    )?;
    header(&mut zip, "format.npy", "'|S3'", None)?;
    zip.write_all(b"csr")?;
    header(
        &mut zip,
        "shape.npy",
        &i64::default_dtype().descr(),
        Some(2),
    )?;
    zip.write_all(cast_slice(&m.shape))?;
    header(
        &mut zip,
        "data.npy",
        &T::default_dtype().descr(),
        Some(m.data.len()),
    )?;
    zip.write_all(cast_slice(&m.data))?;
    zip.finish()?.flush()?;
    drop(zip);
    numpy_metadata(file)
}

fn indices(
    zip: &mut Writer<'_>,
    name: &str,
    values: impl ExactSizeIterator<Item = u64>,
    large: bool,
) -> Result<()> {
    let dtype = if large {
        i64::default_dtype()
    } else {
        i32::default_dtype()
    };
    header(zip, name, &dtype.descr(), Some(values.len()))?;
    let mut buffer = BufWriter::with_capacity(64 * 1024, zip);
    for value in values {
        if large {
            buffer.write_all(&value.to_ne_bytes())?;
        } else {
            buffer.write_all(&(value as i32).to_ne_bytes())?;
        }
    }
    // flush the buffer without inserting an extra sync point into the deflate stream
    buffer.into_inner().map_err(|e| e.into_error())?;
    Ok(())
}

fn header(zip: &mut Writer<'_>, name: &str, dtype: &str, len: Option<usize>) -> Result<()> {
    let options = FileOptions::default()
        .compression_method(CompressionMethod::Deflated)
        .last_modified_time(DateTime::default())
        .large_file(true)
        .unix_permissions(0o600);
    zip.start_file(name, options)?;
    // numpy pads these scalar and vector headers to 128 bytes including the 10 byte preamble
    let shape = len.map(|n| format!("{n},")).unwrap_or_default();
    let dict = format!("{{'descr': {dtype}, 'fortran_order': False, 'shape': ({shape}), }}");
    zip.write_all(b"\x93NUMPY\x01\x00\x76\x00")?;
    writeln!(zip, "{dict:<117}")?;
    Ok(())
}

fn numpy_metadata(file: &mut File) -> Result<()> {
    // python marks even small entries as zip64 and stores permissions without the regular file bit
    const ZIP64: u8 = 45;
    const UNIX: u8 = 3;
    const VERSION_OFFSET: u64 = 4;
    const ATTRIBUTES_OFFSET: u64 = 38;
    let mut archive = ZipArchive::new(&mut *file)?;
    let mut offsets = Vec::new();
    for i in 0..archive.len() {
        let entry = archive.by_index_raw(i)?;
        offsets.push((entry.header_start(), entry.central_header_start()));
    }
    drop(archive);
    for (local, central) in offsets {
        file.seek(SeekFrom::Start(local + VERSION_OFFSET))?;
        file.write_all(&[ZIP64, 0])?;
        file.seek(SeekFrom::Start(central + VERSION_OFFSET))?;
        file.write_all(&[ZIP64, UNIX, ZIP64, 0])?;
        file.seek(SeekFrom::Start(central + ATTRIBUTES_OFFSET))?;
        file.write_all(&(0o600_u32 << 16).to_le_bytes())?;
    }
    Ok(())
}
