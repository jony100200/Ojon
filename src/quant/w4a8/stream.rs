//! Bounded row batches, one codebook per tensor, direct writes to planned offsets.
use super::int8_source::Int8Source;
use super::ldlq::{self, PreparedGptaq};
use super::matrix::Options;

type Observer<'a> = dyn FnMut(&[f32], &[f32]) -> io::Result<()> + 'a;
use super::quantize::{Bits, RotDtype, CONVROT, GROUP};
use super::{codebook, levels, matrix, numeric, pack, quantize};

#[derive(Clone, Copy)]
pub(super) struct LdlqCalibration<'a> {
    pub gptaq: &'a PreparedGptaq,
    pub max_rel_shift: Option<f64>,
}
use crate::models::weight_patch::TensorLoc;
use serde_json::{json, Value};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};

pub const BATCH_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_ROW_BYTES: usize = 1024 * 1024;
pub const MAX_THREADS: usize = 32;

fn invalid(e: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e.into())
}

pub fn row_bytes(t: &TensorLoc) -> io::Result<usize> {
    let width =
        numeric::source_width(&t.dtype).ok_or_else(|| invalid("unsupported float dtype"))?;
    let k = *t.shape.get(1).ok_or_else(|| invalid("expected matrix"))?;
    let bytes = k
        .checked_mul(width)
        .filter(|b| *b > 0 && *b <= MAX_ROW_BYTES)
        .ok_or_else(|| invalid("row exceeds bounded-memory limit"))?;
    if (bytes as u64).checked_mul(t.shape[0] as u64) != Some(t.bytes) {
        return Err(invalid("source tensor byte count mismatch"));
    }
    Ok(bytes)
}

fn decode_row(raw: &[u8], dtype: &str, row: &mut [f32]) -> io::Result<()> {
    let width = numeric::source_width(dtype).ok_or_else(|| invalid("unsupported float dtype"))?;
    for (v, bytes) in row.iter_mut().zip(raw.chunks_exact(width)) {
        *v = numeric::decode(dtype, bytes);
        if !v.is_finite() {
            return Err(invalid("non-finite source weight"));
        }
    }
    Ok(())
}

/// Same deterministic sampling policy, regardless of the on-disk source.
fn table_rows(
    n: usize,
    k: usize,
    bits: Bits,
    rotation: Option<RotDtype>,
    load: &mut impl FnMut(usize, usize, &mut [f32]) -> io::Result<()>,
) -> io::Result<(Vec<f32>, bool)> {
    if bits == Bits::Six {
        return Ok((levels::uniform6(), false));
    }
    let mut row = vec![0.; k];
    let mut scratch = vec![0.; CONVROT];
    let mut normalized = Vec::with_capacity(
        matrix::CODEBOOK_SAMPLE_ELEMS
            .max(k)
            .min(n.saturating_mul(k)),
    );
    for r in matrix::sample_rows(n, k) {
        load(r, 1, &mut row)?;
        if let Some(dtype) = rotation {
            quantize::rotate_row(&mut row, dtype, &mut scratch);
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err(invalid("non-finite rotated weight"));
        }
        for g in row.chunks(GROUP) {
            let max = g.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-8);
            normalized.extend(g.iter().map(|v| v / max));
        }
    }
    let c = codebook::choose(&normalized);
    Ok((c.table, c.fitted))
}

fn float_loader<'a, R: Read + Seek>(
    src: &'a mut R,
    t: &'a TensorLoc,
    capacity: usize,
    bytes: usize,
) -> impl FnMut(usize, usize, &mut [f32]) -> io::Result<()> + 'a {
    let mut raw = vec![0; capacity * bytes];
    let k = t.shape[1];
    move |start, count, out| {
        let raw = &mut raw[..count * bytes];
        src.seek(SeekFrom::Start(t.offset + start as u64 * bytes as u64))?;
        src.read_exact(raw)?;
        for (b, row) in raw.chunks_exact(bytes).zip(out.chunks_exact_mut(k)) {
            decode_row(b, &t.dtype, row)?;
        }
        Ok(())
    }
}

#[cfg(test)]
fn table<R: Read + Seek>(src: &mut R, t: &TensorLoc, bits: Bits) -> io::Result<(Vec<f32>, bool)> {
    let bytes = row_bytes(t)?;
    table_rows(
        t.shape[0],
        t.shape[1],
        bits,
        Some(matrix::rot_dtype(&t.dtype)),
        &mut float_loader(src, t, 1, bytes),
    )
}

#[derive(Default, Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ErrorStats {
    pub elements: u64,
    pub source_sq: f64,
    pub error_sq: f64,
    pub max_abs: f64,
}
impl ErrorStats {
    pub fn add(&mut self, source: f32, restored: f32) -> io::Result<()> {
        if !source.is_finite() || !restored.is_finite() {
            return Err(invalid("non-finite reconstruction"));
        }
        let s = f64::from(source);
        let e = f64::from(restored) - s;
        self.elements += 1;
        self.source_sq += s * s;
        self.error_sq += e * e;
        self.max_abs = self.max_abs.max(e.abs());
        Ok(())
    }
    pub fn combine(&mut self, rhs: &Self) {
        self.elements += rhs.elements;
        self.source_sq += rhs.source_sq;
        self.error_sq += rhs.error_sq;
        self.max_abs = self.max_abs.max(rhs.max_abs);
    }
    pub fn json(&self) -> Value {
        json!({"elements":self.elements,"source_l2_squared":self.source_sq,"error_l2_squared":self.error_sq,
          "relative_l2": if self.source_sq > 0. {Some((self.error_sq/self.source_sq).sqrt())} else if self.error_sq == 0. {Some(0.)} else {None},
          "rmse": if self.elements > 0 {Some((self.error_sq/self.elements as f64).sqrt())} else {None},
          "max_abs":self.max_abs,"scope":"weight reconstruction, not activation or video quality"})
    }
}

/// Write payloads directly into their contiguous safetensors regions; no whole-tensor
/// temporary buffers or duplicate checkpoint files. Return with writer at tensor end.
pub fn write_matrix<R: Read + Seek, W: Write + Seek>(
    src: &mut R,
    out: &mut W,
    t: &TensorLoc,
    bits: Bits,
    threads: usize,
) -> io::Result<(bool, ErrorStats)> {
    write_matrix_mode(src, out, t, bits, threads, false)
}
pub(super) fn write_matrix_mode<R: Read + Seek, W: Write + Seek>(
    src: &mut R,
    out: &mut W,
    t: &TensorLoc,
    bits: Bits,
    threads: usize,
    refine: bool,
) -> io::Result<(bool, ErrorStats)> {
    write_matrix_batched(
        src,
        out,
        t,
        Options {
            bits,
            threads,
            refine,
        },
        BATCH_BYTES,
        None,
        |_, _| Ok(()),
    )
}
pub(super) fn write_calibrated_float_matrix<R: Read + Seek, W: Write + Seek>(
    src: &mut R,
    out: &mut W,
    t: &TensorLoc,
    options: Options,
    calib: LdlqCalibration<'_>,
) -> io::Result<(bool, ErrorStats)> {
    write_matrix_batched(src, out, t, options, BATCH_BYTES, Some(calib), |_, _| Ok(()))
}
/// Observe exactly the reconstructed rows used by the existing packer, without
/// materializing a dense checkpoint or introducing a second quantization path.
pub(super) fn observe_matrix<R: Read + Seek, W: Write + Seek>(
    src: &mut R,
    out: &mut W,
    t: &TensorLoc,
    bits: Bits,
    threads: usize,
    refine: bool,
    observe: impl FnMut(&[f32], &[f32]) -> io::Result<()>,
) -> io::Result<(bool, ErrorStats)> {
    write_matrix_batched(
        src,
        out,
        t,
        Options {
            bits,
            threads,
            refine,
        },
        BATCH_BYTES,
        None,
        observe,
    )
}
fn write_matrix_batched<R: Read + Seek, W: Write + Seek>(
    src: &mut R,
    out: &mut W,
    t: &TensorLoc,
    options: Options,
    budget: usize,
    calib: Option<LdlqCalibration<'_>>,
    mut observe: impl FnMut(&[f32], &[f32]) -> io::Result<()>,
) -> io::Result<(bool, ErrorStats)> {
    let (n, k) = (t.shape[0], t.shape[1]);
    matrix::check_shape(n, k, options.bits).map_err(invalid)?;
    let raw_bytes = row_bytes(t)?;
    let batch = (budget / raw_bytes).max(1).min(n);
    let mut load = float_loader(src, t, batch, raw_bytes);
    write_rows(
        out,
        [n, k],
        options,
        batch,
        Some(matrix::rot_dtype(&t.dtype)),
        calib,
        &mut load,
        Some(&mut observe),
    )
}

/// INT8/Packed ConvRot input shares the same sampler, packer, output offsets and error accounting.
/// Compatible source weights are never unrotated just to rotate them again.
pub(super) fn write_int8_matrix<W: Write + Seek>(
    src: &mut File,
    out: &mut W,
    t: &TensorLoc,
    spec: &Int8Source,
    options: Options,
    observe: Option<&mut Observer<'_>>,
) -> io::Result<(bool, ErrorStats)> {
    write_int8_matrix_calibrated(src, out, t, spec, options, None, observe)
}
pub(super) fn write_int8_matrix_calibrated<W: Write + Seek>(
    src: &mut File,
    out: &mut W,
    t: &TensorLoc,
    spec: &Int8Source,
    options: Options,
    calib: Option<LdlqCalibration<'_>>,
    observe: Option<&mut Observer<'_>>,
) -> io::Result<(bool, ErrorStats)> {
    let (n, k) = (t.shape[0], spec.logical_cols());
    matrix::check_shape(n, k, options.bits).map_err(invalid)?;
    let batch = (BATCH_BYTES / (k * 4)).max(1).min(n);
    let rotation = if spec.compatible_rotation() {
        None
    } else {
        Some(RotDtype::F32)
    };
    let mut reader = spec.rows(src, t)?;
    write_rows(
        out,
        [n, k],
        options,
        batch,
        rotation,
        calib,
        &mut |start, count, dst| reader.read(start, count, dst),
        observe,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_rows<W: Write + Seek>(
    out: &mut W,
    [n, k]: [usize; 2],
    Options {
        bits,
        threads,
        refine,
    }: Options,
    batch: usize,
    rotation: Option<RotDtype>,
    calib: Option<LdlqCalibration<'_>>,
    load: &mut impl FnMut(usize, usize, &mut [f32]) -> io::Result<()>,
    mut observe: Option<&mut Observer<'_>>,
) -> io::Result<(bool, ErrorStats)> {
    if let Some(cal) = calib {
        if cal.gptaq.dim != k {
            return Err(invalid("LDLQ calibration width does not match tensor columns"));
        }
    }
    let (table, fitted) = table_rows(n, k, bits, rotation, load)?;
    let already_rotated = rotation.is_none();
    let packed_row = k * bits.count() / 8;
    let groups = k / GROUP;
    let q_start = out.stream_position()?;
    let c_start = q_start
        .checked_add(n as u64 * packed_row as u64)
        .ok_or_else(|| invalid("offset overflow"))?;
    let s_start = c_start
        .checked_add(n as u64 * 4)
        .ok_or_else(|| invalid("offset overflow"))?;
    let cb_start = s_start
        .checked_add(n as u64 * groups as u64)
        .ok_or_else(|| invalid("offset overflow"))?;
    let mut stats = ErrorStats::default();
    let eff_threads = threads.clamp(1, MAX_THREADS);
    // Allocate for the largest batch once. The decoded source is immutable during
    // quantization, so reconstruction can reuse it without re-reading or decoding.
    let capacity = batch.min(n);
    let mut originals = std::sync::Arc::new(vec![0.; capacity * k]);
    let mut workers = if calib.is_none() {
        Some(matrix::BatchWorkers::new(
            k,
            bits,
            eff_threads,
            &table,
            rotation,
            refine,
            capacity,
        )?)
    } else {
        None
    };
    let mut qdata = vec![0; capacity * packed_row];
    let mut s_rel = vec![0; capacity * groups];
    let mut s_channel = vec![0.; capacity];
    let mut channel_bytes = vec![0; capacity * 4];
    let mut codes = vec![0; k];
    let mut restored = vec![0.; k];
    let mut scratch = vec![0.; CONVROT];
    let mut observed_source = if already_rotated && observe.is_some() {
        vec![0.; k]
    } else {
        Vec::new()
    };
    for start in (0..n).step_by(batch) {
        let count = batch.min(n - start);
        let qdata = &mut qdata[..count * packed_row];
        let s_rel = &mut s_rel[..count * groups];
        let s_channel = &mut s_channel[..count];
        let batch_input = std::sync::Arc::get_mut(&mut originals)
            .ok_or_else(|| invalid("worker retained completed input"))?;
        load(start, count, &mut batch_input[..count * k])?;
        if let Some(cal) = calib {
            let chunk_rows = count.div_ceil(eff_threads).max(1);
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for ((orig_chunk, q_chunk), (sr_chunk, sc_chunk)) in originals[..count * k]
                    .chunks(chunk_rows * k)
                    .zip(qdata.chunks_mut(chunk_rows * packed_row))
                    .zip(
                        s_rel
                            .chunks_mut(chunk_rows * groups)
                            .zip(s_channel.chunks_mut(chunk_rows)),
                    )
                {
                    let table_ref = &table;
                    handles.push(scope.spawn(move || -> io::Result<()> {
                        let mut w_rot = vec![0.0f32; k];
                        let mut w_star = vec![0.0f32; k];
                        let mut rot_scratch = vec![0.0f32; CONVROT];
                        for (((row, qp), srp), scp) in orig_chunk
                            .chunks_exact(k)
                            .zip(q_chunk.chunks_exact_mut(packed_row))
                            .zip(sr_chunk.chunks_exact_mut(groups))
                            .zip(sc_chunk.iter_mut())
                        {
                            w_rot.copy_from_slice(row);
                            if let Some(dt) = rotation {
                                quantize::rotate_row(&mut w_rot, dt, &mut rot_scratch);
                            }
                            ldlq::apply_gptaq_row_shift(
                                &w_rot,
                                &cal.gptaq.shifts,
                                cal.max_rel_shift,
                                &mut w_star,
                            )
                            .map_err(invalid)?;
                            let (ch, _) = ldlq::quantize_row_ldlq(
                                &w_star,
                                &cal.gptaq.blocks,
                                table_ref,
                                bits,
                                refine,
                                qp,
                                srp,
                            )
                            .map_err(invalid)?;
                            *scp = ch;
                        }
                        Ok(())
                    }));
                }
                for h in handles {
                    h.join().map_err(|_| invalid("LDLQ worker thread panicked"))??;
                }
                Ok::<_, io::Error>(())
            })?;
        } else {
            workers
                .as_mut()
                .unwrap()
                .run(&originals, count, qdata, s_rel, s_channel)?;
        }
        // Keep reconstruction and observation in the original deterministic row order.
        for r in 0..count {
            let original = &originals[r * k..(r + 1) * k];
            pack::unpack_row_into(
                &qdata[r * packed_row..(r + 1) * packed_row],
                bits,
                &mut codes,
            );
            for (g, (group_codes, group_output)) in codes
                .as_chunks::<GROUP>()
                .0
                .iter()
                .zip(restored.as_chunks_mut::<GROUP>().0.iter_mut())
                .enumerate()
            {
                let scale = numeric::e4m3_to_f32(s_rel[r * groups + g]);
                let channel = s_channel[r];
                match bits {
                    Bits::Four => {
                        for (&code, value) in group_codes.iter().zip(group_output) {
                            *value = (table[code as usize] * scale)
                                .round_ties_even()
                                .clamp(-127., 127.)
                                * channel;
                        }
                    }
                    Bits::Six => {
                        for (&code, value) in group_codes.iter().zip(group_output) {
                            let idx = code
                                .checked_sub(1)
                                .ok_or_else(|| invalid("invalid W6 code"))?
                                as usize;
                            *value =
                                (table[idx] * scale).round_ties_even().clamp(-127., 127.) * channel;
                        }
                    }
                }
            }
            if already_rotated {
                // Orthonormal rotation preserves squared L2 error and energy.
                // Max absolute error is coordinate-dependent: invert only the
                // error vector, not both weights. Calibration observers still
                // receive original-coordinate weights, never rotated values.
                if let Some(observer) = observe.as_deref_mut() {
                    observed_source.copy_from_slice(original);
                    quantize::rotate_row(&mut observed_source, RotDtype::F32, &mut scratch);
                    quantize::rotate_row(&mut restored, RotDtype::F32, &mut scratch);
                    for (&a, &b) in observed_source.iter().zip(&restored) {
                        stats.add(a, b)?;
                    }
                    observer(&observed_source, &restored)?;
                } else {
                    let max_before = stats.max_abs;
                    for (&a, b) in original.iter().zip(&mut restored) {
                        stats.add(a, *b)?;
                        *b -= a;
                    }
                    quantize::rotate_row(&mut restored, RotDtype::F32, &mut scratch);
                    if restored.iter().any(|x| !x.is_finite()) {
                        return Err(invalid("nonfinite reconstructed error"));
                    }
                    stats.max_abs = restored
                        .iter()
                        .fold(max_before, |m, v| m.max(f64::from(v.abs())));
                }
            } else {
                quantize::rotate_row(&mut restored, RotDtype::F32, &mut scratch);
                for (&a, &b) in original.iter().zip(&restored) {
                    stats.add(a, b)?;
                }
                if let Some(observer) = observe.as_deref_mut() {
                    observer(original, &restored)?;
                }
            }
        }
        out.seek(SeekFrom::Start(q_start + start as u64 * packed_row as u64))?;
        out.write_all(qdata)?;
        out.seek(SeekFrom::Start(c_start + start as u64 * 4))?;
        let bytes = &mut channel_bytes[..count * 4];
        for (dst, v) in bytes
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(s_channel.iter())
        {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        out.write_all(bytes)?;
        out.seek(SeekFrom::Start(s_start + start as u64 * groups as u64))?;
        out.write_all(s_rel)?;
    }
    out.seek(SeekFrom::Start(cb_start))?;
    if bits == Bits::Four {
        for v in table {
            out.write_all(&v.to_le_bytes())?;
        }
    }
    Ok((fitted, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{io::Cursor, path::PathBuf};
    #[test]
    fn reusable_batches_preserve_refined_payload_and_observations() {
        let (n, k) = (11, 256);
        for dtype in ["BF16", "F16", "F32"] {
            let width = numeric::source_width(dtype).unwrap();
            let raw: Vec<u8> = (0..n * k)
                .flat_map(|i| {
                    let value = ((i * 37 % 997) as f32 - 499.) / 499.;
                    match dtype {
                        "BF16" => ((numeric::round_bf16(value).to_bits() >> 16) as u16)
                            .to_le_bytes()
                            .to_vec(),
                        "F16" => {
                            // Exact half values, including negative and zero.
                            let v = [0x0000u16, 0x3c00, 0xbc00, 0x3800, 0xb800][i % 5];
                            v.to_le_bytes().to_vec()
                        }
                        _ => value.to_le_bytes().to_vec(),
                    }
                })
                .collect();
            let t = TensorLoc {
                file: PathBuf::new(),
                offset: 0,
                dtype: dtype.into(),
                shape: vec![n, k],
                bytes: raw.len() as u64,
            };
            for bits in [Bits::Four, Bits::Six] {
                let (lut, fitted) = table(&mut Cursor::new(&raw), &t, bits).unwrap();
                let old = matrix::quantize_with_table_mode(
                    &raw,
                    dtype,
                    [n, k],
                    Options {
                        bits,
                        threads: 2,
                        refine: true,
                    },
                    &lut,
                    if bits == Bits::Four {
                        Some(lut.clone())
                    } else {
                        None
                    },
                    fitted,
                )
                .unwrap();
                let mut expected = old.qdata;
                expected.extend(old.s_channel.iter().flat_map(|v| v.to_le_bytes()));
                expected.extend(old.s_rel);
                if let Some(cb) = old.codebook {
                    expected.extend(cb.iter().flat_map(|v| v.to_le_bytes()));
                }
                let mut baseline = None;
                for batch_rows in [1, 3, n] {
                    let mut out = Cursor::new(Vec::new());
                    let mut observed = 0;
                    let (_, stats) = write_matrix_batched(
                        &mut Cursor::new(&raw),
                        &mut out,
                        &t,
                        Options {
                            bits,
                            threads: 3,
                            refine: true,
                        },
                        batch_rows * k * width,
                        None,
                        |original, restored| {
                            for (&x, bytes) in original.iter().zip(
                                raw[observed * k * width..(observed + 1) * k * width]
                                    .chunks_exact(width),
                            ) {
                                assert_eq!(x.to_bits(), numeric::decode(dtype, bytes).to_bits());
                            }
                            assert!(restored.iter().all(|v| v.is_finite()));
                            observed += 1;
                            Ok(())
                        },
                    )
                    .unwrap();
                    assert_eq!(observed, n);
                    assert_eq!(out.into_inner(), expected);
                    assert_eq!(stats.elements, (n * k) as u64);
                    let report = stats.json();
                    if let Some(ref previous) = baseline {
                        assert_eq!(&report, previous);
                    } else {
                        baseline = Some(report);
                    }
                }
            }
        }
    }

    #[test]
    fn nonfinite_source_is_rejected_before_batch_write() {
        let k = 256;
        let mut raw = vec![0u8; 2 * k * 4];
        raw[k * 4..k * 4 + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        let t = TensorLoc {
            file: PathBuf::new(),
            offset: 0,
            dtype: "F32".into(),
            shape: vec![2, k],
            bytes: raw.len() as u64,
        };
        let mut out = Cursor::new(Vec::new());
        let error = write_matrix_batched(
            &mut Cursor::new(&raw),
            &mut out,
            &t,
            Options {
                bits: Bits::Six,
                threads: 2,
                refine: true,
            },
            raw.len(),
            None,
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert!(out.into_inner().is_empty());
    }

    #[test]
    fn streaming_matches_original_packed_layout_for_both_formats() {
        let n = 33;
        let k = 256;
        let raw: Vec<u8> = (0..n * k)
            .flat_map(|i| (((i * 37 % 997) as f32 - 499.) / 499.).to_le_bytes())
            .collect();
        let t = TensorLoc {
            file: PathBuf::new(),
            offset: 0,
            dtype: "F32".into(),
            shape: vec![n, k],
            bytes: raw.len() as u64,
        };
        for bits in [Bits::Four, Bits::Six] {
            let old = matrix::quantize_matrix(&raw, "F32", n, k, bits, 2).unwrap();
            let mut out = Cursor::new(Vec::new());
            let (_, stats) = write_matrix_batched(
                &mut Cursor::new(&raw),
                &mut out,
                &t,
                Options {
                    bits,
                    threads: 2,
                    refine: false,
                },
                3 * k * 4,
                None,
                |_, _| Ok(()),
            )
            .unwrap();
            let mut expected = old.qdata;
            expected.extend(old.s_channel.iter().flat_map(|v| v.to_le_bytes()));
            expected.extend(old.s_rel);
            if let Some(cb) = old.codebook {
                expected.extend(cb.iter().flat_map(|v| v.to_le_bytes()));
            }
            assert_eq!(out.into_inner(), expected);
            assert_eq!(stats.elements, (n * k) as u64);
            assert!(stats.error_sq > 0. && stats.error_sq < stats.source_sq);
        }
    }
}
