//! Native INT8 ConvRot row batches. Decode signed bytes directly into the
//! packer's existing float batch; compatible rotation is kept intact.
//! No dense checkpoint, virtual float-byte stream, or per-row file read.
use super::{
    hadamard, levels, numeric, pack,
    quantize::{Bits, CONVROT},
    stream::MAX_ROW_BYTES,
};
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
enum SourceFormat {
    TensorwiseInt8 {
        scales: TensorLoc,
    },
    PackedConvRot {
        bits: Bits,
        group: usize,
        s_channel: TensorLoc,
        s_rel: TensorLoc,
        table: Vec<f32>,
    },
}

#[derive(Clone, Debug)]
pub(super) struct Int8Source {
    logical_cols: usize,
    raw_row_bytes: usize,
    rotation: usize,
    format: SourceFormat,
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
        let (n, raw_k) = (weight.shape[0], weight.shape[1]);
        if n == 0
            || raw_k == 0
            || n.checked_mul(raw_k).map(|v| v as u64) != Some(weight.bytes)
            || n.checked_mul(4).is_none_or(|v| v > 8 * 1024 * 1024)
        {
            return Err(invalid("INT8 shape or bounded reader limit"));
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
        let fmt = v["format"].as_str().unwrap_or("");
        let parse_rotation = |k: usize, default_convrot: bool| -> io::Result<usize> {
            match v.get("convrot") {
                Some(Value::Bool(true)) => {
                    let size = match v.get("convrot_groupsize") {
                        None => 256,
                        Some(x) => usize::try_from(
                            x.as_u64()
                                .ok_or_else(|| invalid("invalid ConvRot size"))?,
                        )
                        .map_err(|_| invalid("ConvRot size overflow"))?,
                    };
                    hadamard::check_size(size).map_err(invalid)?;
                    if size > k || !k.is_multiple_of(size) {
                        return Err(invalid("ConvRot group does not divide row"));
                    }
                    Ok(size)
                }
                Some(Value::Bool(false)) => Ok(0),
                None if default_convrot => {
                    let size = match v.get("convrot_groupsize") {
                        None => 256,
                        Some(x) => usize::try_from(
                            x.as_u64()
                                .ok_or_else(|| invalid("invalid ConvRot size"))?,
                        )
                        .map_err(|_| invalid("ConvRot size overflow"))?,
                    };
                    hadamard::check_size(size).map_err(invalid)?;
                    if size > k || !k.is_multiple_of(size) {
                        return Err(invalid("ConvRot group does not divide row"));
                    }
                    Ok(size)
                }
                None => Ok(0),
                _ => Err(invalid("invalid ConvRot flag")),
            }
        };

        match fmt {
            "int8_tensorwise" => {
                if raw_k.checked_mul(4).is_none_or(|v| v > MAX_ROW_BYTES) {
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
                for suffix in ["weight_s_channel", "weight_s_rel", "weight_codebook"] {
                    if catalog.contains_key(&format!("{stem}.{suffix}")) {
                        return Err(invalid("mixed or ambiguous packed source layout"));
                    }
                }
                let rotation = parse_rotation(raw_k, false)?;
                Ok(Self {
                    logical_cols: raw_k,
                    raw_row_bytes: raw_k,
                    rotation,
                    format: SourceFormat::TensorwiseInt8 {
                        scales: scales.clone(),
                    },
                })
            }
            "w6a8_int8" | "asym_w4a8_int8" => {
                let bits = if fmt == "w6a8_int8" {
                    Bits::Six
                } else {
                    Bits::Four
                };
                let group = v
                    .get("group_size")
                    .and_then(Value::as_u64)
                    .and_then(|g| usize::try_from(g).ok())
                    .unwrap_or(16);
                if !matches!(group, 16 | 32) {
                    return Err(invalid(format!("{name}: unsupported packed group_size {group}")));
                }
                let s_channel = catalog
                    .get(&format!("{stem}.weight_s_channel"))
                    .ok_or_else(|| invalid(format!("{name}: missing weight_s_channel")))?;
                let s_rel = catalog
                    .get(&format!("{stem}.weight_s_rel"))
                    .ok_or_else(|| invalid(format!("{name}: missing weight_s_rel")))?;
                if s_channel.dtype != "F32"
                    || s_channel.shape != [n]
                    || s_channel.bytes != n as u64 * 4
                    || s_rel.dtype != "F8_E4M3"
                    || s_rel.shape.len() != 2
                    || s_rel.shape[0] != n
                {
                    return Err(invalid(format!("{name}: invalid packed scale shapes/dtypes")));
                }
                let cols = s_rel
                    .shape[1]
                    .checked_mul(group)
                    .ok_or_else(|| invalid("packed cols overflow"))?;
                if cols == 0
                    || s_rel.bytes != (n * s_rel.shape[1]) as u64
                    || cols.checked_mul(bits.count()).map(|b| b / 8) != Some(raw_k)
                    || cols.checked_mul(4).is_none_or(|v| v > MAX_ROW_BYTES)
                {
                    return Err(invalid(format!("{name}: packed column width mismatch")));
                }
                let table = if bits == Bits::Four {
                    let cb = catalog
                        .get(&format!("{stem}.weight_codebook"))
                        .ok_or_else(|| invalid(format!("{name}: missing weight_codebook")))?;
                    if cb.dtype != "F32" || cb.shape != [16] || cb.bytes != 64 {
                        return Err(invalid(format!("{name}: invalid weight_codebook")));
                    }
                    let mut raw_cb = [0u8; 64];
                    src.seek(SeekFrom::Start(cb.offset))?;
                    src.read_exact(&mut raw_cb)?;
                    let t: Vec<f32> = raw_cb
                        .as_chunks::<4>().0.iter()
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect();
                    if t.iter().any(|x| !x.is_finite()) {
                        return Err(invalid(format!("{name}: non-finite weight_codebook")));
                    }
                    t
                } else {
                    if catalog.contains_key(&format!("{stem}.weight_codebook")) {
                        return Err(invalid(format!("{name}: unexpected weight_codebook for w6a8_int8")));
                    }
                    levels::uniform6()
                };
                let rotation = parse_rotation(cols, true)?;
                Ok(Self {
                    logical_cols: cols,
                    raw_row_bytes: raw_k,
                    rotation,
                    format: SourceFormat::PackedConvRot {
                        bits,
                        group,
                        s_channel: s_channel.clone(),
                        s_rel: s_rel.clone(),
                        table,
                    },
                })
            }
            other => Err(invalid(format!("{name}: unsupported packed format {other}"))),
        }
    }

    pub(super) fn logical_cols(&self) -> usize {
        self.logical_cols
    }
    pub(super) fn compatible_rotation(&self) -> bool {
        self.rotation == CONVROT
    }
    pub(super) fn rotation_group(&self) -> usize {
        self.rotation
    }
    pub(super) fn aux_keys(&self, stem: &str) -> Vec<String> {
        match &self.format {
            SourceFormat::TensorwiseInt8 { .. } => vec![
                format!("{stem}.weight_scale"),
                format!("{stem}.comfy_quant"),
            ],
            SourceFormat::PackedConvRot { bits, .. } => {
                let mut v = vec![
                    format!("{stem}.weight_s_channel"),
                    format!("{stem}.weight_s_rel"),
                    format!("{stem}.comfy_quant"),
                ];
                if *bits == Bits::Four {
                    v.push(format!("{stem}.weight_codebook"));
                }
                v
            }
        }
    }
    pub(super) fn source_label(&self) -> &'static str {
        match &self.format {
            SourceFormat::TensorwiseInt8 { .. } => "int8_tensorwise",
            SourceFormat::PackedConvRot { bits: Bits::Six, .. } => "w6a8_int8",
            SourceFormat::PackedConvRot { bits: Bits::Four, .. } => "asym_w4a8_int8",
        }
    }
    pub(super) fn total_aux_bytes(&self, stem: &str, catalog: &BTreeMap<String, TensorLoc>) -> u64 {
        self.aux_keys(stem)
            .iter()
            .filter_map(|k| catalog.get(k))
            .map(|t| t.bytes)
            .sum()
    }

    pub(super) fn rows<'a>(
        &self,
        src: &'a mut File,
        weight: &TensorLoc,
    ) -> io::Result<Int8Rows<'a>> {
        let k = self.logical_cols;
        let capacity = (super::stream::BATCH_BYTES / (k * 4))
            .max(1)
            .min(weight.shape[0]);
        let rotation = if self.compatible_rotation() {
            0
        } else {
            self.rotation
        };
        let state = match &self.format {
            SourceFormat::TensorwiseInt8 { scales } => {
                let mut raw = vec![0; scales.bytes as usize];
                src.seek(SeekFrom::Start(scales.offset))?;
                src.read_exact(&mut raw)?;
                let scales: Vec<f32> = raw
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                if scales.iter().any(|s| !s.is_finite() || *s < 0.) {
                    return Err(invalid("invalid INT8 row scale"));
                }
                RowDecodeState::Tensorwise { scales }
            }
            SourceFormat::PackedConvRot {
                bits,
                group,
                s_channel,
                s_rel,
                table,
            } => {
                let mut raw_ch = vec![0u8; s_channel.bytes as usize];
                src.seek(SeekFrom::Start(s_channel.offset))?;
                src.read_exact(&mut raw_ch)?;
                let ch: Vec<f32> = raw_ch
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect();
                if ch.iter().any(|s| !s.is_finite() || *s < 0.) {
                    return Err(invalid("invalid packed s_channel"));
                }
                let mut rel = vec![0u8; s_rel.bytes as usize];
                src.seek(SeekFrom::Start(s_rel.offset))?;
                src.read_exact(&mut rel)?;
                RowDecodeState::Packed {
                    bits: *bits,
                    group: *group,
                    s_channel: ch,
                    s_rel: rel,
                    table: table.clone(),
                    codes: vec![0u8; k],
                }
            }
        };
        Ok(Int8Rows {
            src,
            offset: weight.offset,
            k,
            raw_row_bytes: self.raw_row_bytes,
            rows: weight.shape[0],
            state,
            raw: vec![0u8; capacity * self.raw_row_bytes],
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
        let SourceFormat::TensorwiseInt8 { scales } = &self.format else {
            return Err(invalid("Int8Reader test oracle only supports int8_tensorwise"));
        };
        let k = self.logical_cols;
        let mut scale_bytes = vec![0; scales.bytes as usize];
        src.seek(SeekFrom::Start(scales.offset))?;
        src.read_exact(&mut scale_bytes)?;
        let scales = scale_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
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

enum RowDecodeState {
    Tensorwise {
        scales: Vec<f32>,
    },
    Packed {
        bits: Bits,
        group: usize,
        s_channel: Vec<f32>,
        s_rel: Vec<u8>,
        table: Vec<f32>,
        codes: Vec<u8>,
    },
}

pub(super) struct Int8Rows<'a> {
    src: &'a mut File,
    offset: u64,
    k: usize,
    raw_row_bytes: usize,
    rows: usize,
    state: RowDecodeState,
    raw: Vec<u8>,
    rotation: usize,
    scratch: Vec<f32>,
}

impl Int8Rows<'_> {
    fn fill_codes(&mut self, start: usize, count: usize) -> io::Result<usize> {
        let len = count
            .checked_mul(self.raw_row_bytes)
            .ok_or_else(|| invalid("INT8 batch overflow"))?;
        let end = start
            .checked_add(count)
            .ok_or_else(|| invalid("INT8 row overflow"))?;
        if end > self.rows || len > self.raw.len() {
            return Err(invalid("INT8 batch out of bounds"));
        }
        let raw = &mut self.raw[..len];
        self.src
            .seek(SeekFrom::Start(self.offset + start as u64 * self.raw_row_bytes as u64))?;
        self.src.read_exact(raw)?;
        Ok(len)
    }
    pub(super) fn codes(&mut self, start: usize, count: usize) -> io::Result<(&[u8], &[f32])> {
        if !matches!(self.state, RowDecodeState::Tensorwise { .. }) {
            return Err(invalid("raw 8-bit codes require int8_tensorwise source"));
        }
        let len = self.fill_codes(start, count)?;
        let RowDecodeState::Tensorwise { scales } = &self.state else {
            unreachable!()
        };
        Ok((&self.raw[..len], &scales[start..start + count]))
    }
    pub(super) fn read(&mut self, start: usize, count: usize, out: &mut [f32]) -> io::Result<()> {
        if count.checked_mul(self.k) != Some(out.len()) {
            return Err(invalid("INT8 output length mismatch"));
        }
        let len = self.fill_codes(start, count)?;
        let raw = &self.raw[..len];
        match &mut self.state {
            RowDecodeState::Tensorwise { scales } => {
                for (i, (bytes, row)) in raw
                    .chunks_exact(self.raw_row_bytes)
                    .zip(out.chunks_exact_mut(self.k))
                    .enumerate()
                {
                    let scale = scales[start + i];
                    for (v, &q) in row.iter_mut().zip(bytes) {
                        *v = (q as i8) as f32 * scale;
                    }
                    if self.rotation != 0 {
                        for group in row.chunks_exact_mut(self.rotation) {
                            hadamard::rotate_group(group, &mut self.scratch);
                        }
                    }
                    if row.iter().any(|v| !v.is_finite()) {
                        return Err(invalid("nonfinite reconstructed weight"));
                    }
                }
            }
            RowDecodeState::Packed {
                bits,
                group,
                s_channel,
                s_rel,
                table,
                codes,
            } => {
                let groups_per_row = self.k / *group;
                let off = if *bits == Bits::Six { 1 } else { 0 };
                for (i, (bytes, row)) in raw
                    .chunks_exact(self.raw_row_bytes)
                    .zip(out.chunks_exact_mut(self.k))
                    .enumerate()
                {
                    let row_idx = start + i;
                    let ch = s_channel[row_idx];
                    let rel_row = &s_rel[row_idx * groups_per_row..(row_idx + 1) * groups_per_row];
                    pack::unpack_row_into(bytes, *bits, codes);
                    for (col, (&c, v)) in codes.iter().zip(row.iter_mut()).enumerate() {
                        let idx = (c as usize)
                            .checked_sub(off)
                            .ok_or_else(|| invalid("invalid packed W6 code 0"))?;
                        if idx >= table.len() {
                            return Err(invalid("packed code out of codebook bounds"));
                        }
                        let rel = numeric::e4m3_to_f32(rel_row[col / *group]);
                        if !rel.is_finite() {
                            return Err(invalid("nonfinite packed s_rel"));
                        }
                        *v = (table[idx] * rel).round_ties_even().clamp(-127.0, 127.0) * ch;
                    }
                    if self.rotation != 0 {
                        for chunk in row.chunks_exact_mut(self.rotation) {
                            hadamard::rotate_group(chunk, &mut self.scratch);
                        }
                    }
                    if row.iter().any(|v| !v.is_finite()) {
                        return Err(invalid("nonfinite reconstructed packed weight"));
                    }
                }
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
        for (bytes, &v) in self.decoded.as_chunks_mut::<4>().0.iter_mut().zip(&self.row) {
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
