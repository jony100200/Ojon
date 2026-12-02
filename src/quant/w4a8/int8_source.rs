//! Native INT8 ConvRot row batches. Decode signed bytes directly into the
//! packer's existing float batch; compatible rotation is kept intact.
//! No dense checkpoint, virtual float-byte stream, or per-row file read.
use super::{hadamard, quantize::CONVROT, stream::MAX_ROW_BYTES};
use crate::models::weight_patch::TensorLoc;
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, Read, Seek, SeekFrom},
};

fn invalid(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.into())
}

#[derive(Clone, Debug)]
pub(super) struct Int8Source {
    scales: TensorLoc,
    rotation: usize,
}

impl Int8Source {
    pub(super) fn inspect(
        src: &mut File,
        name: &str,
        weight: &TensorLoc,
        catalog: &BTreeMap<String, TensorLoc>,
    ) -> io::Result<Self> {
        let stem = name
            .strip_suffix(".weight")
            .ok_or_else(|| invalid("expected linear weight"))?;
        if weight.dtype != "I8" || weight.shape.len() != 2 {
            return Err(invalid("expected INT8 matrix"));
        }
        let (n, k) = (weight.shape[0], weight.shape[1]);
        if n == 0
            || k == 0
            || n.checked_mul(k).map(|v| v as u64) != Some(weight.bytes)
            || k.checked_mul(4).is_none_or(|v| v > MAX_ROW_BYTES)
            || n.checked_mul(4).is_none_or(|v| v > 8 * 1024 * 1024)
        {
            return Err(invalid("INT8 shape or bounded reader limit"));
        }
        let scales = catalog
            .get(&format!("{stem}.weight_scale"))
            .ok_or_else(|| invalid(format!("{name}: missing row scales")))?;
        if scales.dtype != "F32"
            || (scales.shape != [n] && scales.shape != [n, 1])
            || scales.bytes != n as u64 * 4
        {
            return Err(invalid(format!("{name}: expected FP32 row scales")));
        }
        let meta = catalog
            .get(&format!("{stem}.comfy_quant"))
            .ok_or_else(|| invalid(format!("{name}: missing quantization metadata")))?;
        if meta.dtype != "U8"
            || meta.bytes == 0
            || meta.bytes > 4096
            || meta.shape != [meta.bytes as usize]
        {
            return Err(invalid("invalid INT8 quantization metadata tensor"));
        }
        let mut bytes = vec![0; meta.bytes as usize];
        src.seek(SeekFrom::Start(meta.offset))?;
        src.read_exact(&mut bytes)?;
        let v: Value = serde_json::from_slice(&bytes)?;
        if v["format"] != "int8_tensorwise" {
            return Err(invalid(format!(
                "{name}: unsupported packed format {}",
                v["format"]
            )));
        }
        let rotation = match v.get("convrot") {
            Some(Value::Bool(true)) => {
                let size = match v.get("convrot_groupsize") {
                    None => 256,
                    Some(x) => {
                        usize::try_from(x.as_u64().ok_or_else(|| invalid("invalid ConvRot size"))?)
                            .map_err(|_| invalid("ConvRot size overflow"))?
                    }
                };
                hadamard::check_size(size).map_err(invalid)?;
                if size > k || k % size != 0 {
                    return Err(invalid("ConvRot group does not divide row"));
                }
                size
            }
            None | Some(Value::Bool(false)) => 0,
            _ => return Err(invalid("invalid ConvRot flag")),
        };
        for suffix in ["weight_s_channel", "weight_s_rel", "weight_codebook"] {
            if catalog.contains_key(&format!("{stem}.{suffix}")) {
                return Err(invalid("mixed or ambiguous packed source layout"));
            }
        }
        Ok(Self {
            scales: scales.clone(),
            rotation,
        })
    }

    pub(super) fn compatible_rotation(&self) -> bool {
        self.rotation == CONVROT
    }
    pub(super) fn rotation_group(&self) -> usize {
        self.rotation
    }

    pub(super) fn rows<'a>(
        &self,
        src: &'a mut File,
        weight: &TensorLoc,
    ) -> io::Result<Int8Rows<'a>> {
        let mut raw = vec![0; self.scales.bytes as usize];
        src.seek(SeekFrom::Start(self.scales.offset))?;
        src.read_exact(&mut raw)?;
        let scales: Vec<f32> = raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        if scales.iter().any(|s| !s.is_finite() || *s < 0.) {
            return Err(invalid("invalid INT8 row scale"));
        }
        let rotation = if self.compatible_rotation() {
            0
        } else {
            self.rotation
        };
        let k = weight.shape[1];
        // Float destination budget controls batch size; reuse a quarter-size
        // raw byte buffer rather than materializing virtual FP32 bytes.
        let capacity = (super::stream::BATCH_BYTES / (k * 4))
            .max(1)
            .min(weight.shape[0]);
        raw.resize(capacity * k, 0);
        Ok(Int8Rows {
            src,
            offset: weight.offset,
            k,
            scales,
            raw,
            rotation,
            scratch: vec![0.; rotation],
        })
    }

    #[cfg(test)]
    pub(super) fn open<'a>(
        &self,
        src: &'a mut File,
        weight: &TensorLoc,
    ) -> io::Result<(Int8Reader<'a>, TensorLoc)> {
        let k = weight.shape[1];
        let mut scale_bytes = vec![0; self.scales.bytes as usize];
        src.seek(SeekFrom::Start(self.scales.offset))?;
        src.read_exact(&mut scale_bytes)?;
        let scales = scale_bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        if scales.iter().any(|s| !s.is_finite() || *s < 0.) {
            return Err(invalid("invalid INT8 row scale"));
        }
        let logical = TensorLoc {
            file: weight.file.clone(),
            offset: 0,
            dtype: "F32".into(),
            shape: weight.shape.clone(),
            bytes: weight
                .bytes
                .checked_mul(4)
                .ok_or_else(|| invalid("logical size overflow"))?,
        };
        Ok((
            Int8Reader {
                src,
                offset: weight.offset,
                position: 0,
                length: logical.bytes,
                scales,
                rotation: self.rotation,
                raw: vec![0; k],
                row: vec![0.; k],
                scratch: vec![0.; self.rotation],
                decoded: vec![0; k * 4],
                cached: None,
                next_physical: None,
            },
            logical,
        ))
    }
}

pub(super) struct Int8Rows<'a> {
    src: &'a mut File,
    offset: u64,
    k: usize,
    scales: Vec<f32>,
    raw: Vec<u8>,
    rotation: usize,
    scratch: Vec<f32>,
}

impl Int8Rows<'_> {
    fn fill_codes(&mut self, start: usize, count: usize) -> io::Result<usize> {
        let len = count
            .checked_mul(self.k)
            .ok_or_else(|| invalid("INT8 batch overflow"))?;
        let end = start
            .checked_add(count)
            .ok_or_else(|| invalid("INT8 row overflow"))?;
        if end > self.scales.len() || len > self.raw.len() {
            return Err(invalid("INT8 batch out of bounds"));
        }
        let raw = &mut self.raw[..len];
        self.src
            .seek(SeekFrom::Start(self.offset + start as u64 * self.k as u64))?;
        self.src.read_exact(raw)?;
        Ok(len)
    }
    pub(super) fn codes(&mut self, start: usize, count: usize) -> io::Result<(&[u8], &[f32])> {
        let len = self.fill_codes(start, count)?;
        Ok((&self.raw[..len], &self.scales[start..start + count]))
    }
    pub(super) fn read(&mut self, start: usize, count: usize, out: &mut [f32]) -> io::Result<()> {
        if count.checked_mul(self.k) != Some(out.len()) {
            return Err(invalid("INT8 output length mismatch"));
        }
        let len = self.fill_codes(start, count)?;
        let raw = &self.raw[..len];
        for (i, (bytes, row)) in raw
            .chunks_exact(self.k)
            .zip(out.chunks_exact_mut(self.k))
            .enumerate()
        {
            let scale = self.scales[start + i];
            for (v, &q) in row.iter_mut().zip(bytes) {
                *v = (q as i8) as f32 * scale;
            }
            // Incompatible groups retain the original mathematical fallback.
            if self.rotation != 0 {
                for group in row.chunks_exact_mut(self.rotation) {
                    hadamard::rotate_group(group, &mut self.scratch);
                }
            }
            if row.iter().any(|v| !v.is_finite()) {
                return Err(invalid("nonfinite reconstructed weight"));
            }
        }
        Ok(())
    }
}

// Retain P1 only as a regression/benchmark oracle, not a production path.
#[cfg(test)]
pub(super) struct Int8Reader<'a> {
    src: &'a mut File,
    offset: u64,
    position: u64,
    length: u64,
    scales: Vec<f32>,
    rotation: usize,
    raw: Vec<u8>,
    row: Vec<f32>,
    scratch: Vec<f32>,
    decoded: Vec<u8>,
    cached: Option<usize>,
    next_physical: Option<usize>,
}

#[cfg(test)]
impl Int8Reader<'_> {
    fn load(&mut self, r: usize) -> io::Result<()> {
        if self.cached == Some(r) {
            return Ok(());
        }
        if self.next_physical != Some(r) {
            self.src.seek(SeekFrom::Start(
                self.offset + r as u64 * self.raw.len() as u64,
            ))?;
        }
        self.src.read_exact(&mut self.raw)?;
        self.next_physical = Some(r + 1);
        for (v, &q) in self.row.iter_mut().zip(&self.raw) {
            *v = (q as i8) as f32 * self.scales[r];
        }
        if self.rotation != 0 {
            for group in self.row.chunks_exact_mut(self.rotation) {
                hadamard::rotate_group(group, &mut self.scratch);
            }
        }
        for (bytes, &v) in self.decoded.chunks_exact_mut(4).zip(&self.row) {
            if !v.is_finite() {
                return Err(invalid("nonfinite reconstructed weight"));
            }
            bytes.copy_from_slice(&v.to_le_bytes());
        }
        self.cached = Some(r);
        Ok(())
    }
}
#[cfg(test)]
impl Read for Int8Reader<'_> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let count = out
            .len()
            .min(self.length.saturating_sub(self.position) as usize);
        let mut written = 0;
        let width = self.decoded.len();
        while written < count {
            let r = (self.position / width as u64) as usize;
            let start = (self.position % width as u64) as usize;
            self.load(r)?;
            let n = (width - start).min(count - written);
            out[written..written + n].copy_from_slice(&self.decoded[start..start + n]);
            written += n;
            self.position += n as u64;
        }
        Ok(written)
    }
}
#[cfg(test)]
impl Seek for Int8Reader<'_> {
    fn seek(&mut self, p: SeekFrom) -> io::Result<u64> {
        let next = match p {
            SeekFrom::Start(v) => Some(v),
            SeekFrom::Current(v) => self.position.checked_add_signed(v),
            SeekFrom::End(v) => self.length.checked_add_signed(v),
        };
        self.position = next.ok_or_else(|| invalid("virtual INT8 seek overflow"))?;
        Ok(self.position)
    }
}
