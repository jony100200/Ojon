//! Offline encoder matching the versioned packed row representation.
use super::{invalid, PleDecoder, HEADS, ROW_BYTES, ROW_DIM};
use crate::quant::kquant::f16_to_f32;
use std::io::{self, Read, Write};

mod accelerator;
pub use accelerator::{PleGpuAudit, PleGpuBackend, PleGpuVerification, MAX_GPU_BATCH_ROWS};

type Row = [f32; ROW_DIM];
const GRAM_LEN: usize = ROW_DIM * ROW_DIM;
const SOURCE_ROW_BYTES: usize = 88;

/// Offline code assignment; the shared decoder does not retain these metrics.
pub struct PleEncoder {
    decoder: PleDecoder,
    metrics: Vec<[f32; 16]>,
    gram: Vec<f32>,
    residual_norms: Vec<f64>,
}

impl PleEncoder {
    /// Full head-local projection Gram matrices, in head-major row-major order.
    pub fn from_books(base: &[u8], residual: &[u8], gram: &[f32]) -> io::Result<Self> {
        let decoder = PleDecoder::from_books(base, residual)?;
        if gram.len() != HEADS * GRAM_LEN || gram.iter().any(|x| !x.is_finite()) {
            return Err(invalid("invalid PLE projection matrices"));
        }
        let mut cursor = 8;
        let mut metrics = Vec::with_capacity(decoder.groups.len());
        for group in &decoder.groups {
            cursor += 1;
            metrics.push(std::array::from_fn(|i| {
                let p = cursor + 4 * i;
                f32::from_le_bytes([base[p], base[p + 1], base[p + 2], base[p + 3]])
            }));
            cursor += 64 + group.centers.len() * 8;
        }
        let mut encoder = Self {
            decoder,
            metrics,
            gram: gram.to_vec(),
            residual_norms: Vec::with_capacity(HEADS * 4 * 16),
        };
        for h in 0..HEADS {
            let g = encoder.head_gram(h);
            let mut norms = [0.0; 64];
            for j in 0..4 {
                let off = j * 32;
                for id in 0..16 {
                    let c = encoder.residual_center(h, j, id);
                    let mut norm = 0.0;
                    for i in 0..32 {
                        let mut q = 0.0;
                        for k in 0..32 {
                            q += f64::from(g[(off + i) * ROW_DIM + off + k]) * f64::from(c[k]);
                        }
                        norm += f64::from(c[i]) * q;
                    }
                    if !norm.is_finite() {
                        return Err(invalid("nonfinite residual metric"));
                    }
                    norms[j * 16 + id] = norm;
                }
            }
            encoder.residual_norms.extend(norms);
        }
        Ok(encoder)
    }

    fn head_gram(&self, head: usize) -> &[f32] {
        &self.gram[head * GRAM_LEN..(head + 1) * GRAM_LEN]
    }

    fn residual_center(&self, h: usize, j: usize, id: usize) -> &[f32] {
        let p = ((h * 4 + j) * 16 + id) * 32;
        &self.decoder.residual[p..p + 32]
    }

    /// Fixed two-pass base and residual encoding. Source values are limited to
    /// the representable Q5_0 range; invalid data never produces a row.
    pub fn encode(&self, head: usize, source: &Row) -> io::Result<[u8; ROW_BYTES]> {
        if head >= HEADS
            || source
                .iter()
                .any(|v| !v.is_finite() || v.abs() > 1_048_064.0)
        {
            return Err(invalid("invalid PLE source row"));
        }
        let (scale, ids, base) = self.encode_base(head, source);
        let mut packed = [0; ROW_BYTES];
        packed[..2].copy_from_slice(&scale.to_le_bytes());
        let groups = &self.decoder.groups[head * 32..(head + 1) * 32];
        let mut pos = 0;
        for (j, group) in groups.iter().enumerate() {
            for k in 0..group.bits {
                packed[2 + (pos + k) / 8] |= (((ids[j] >> k) & 1) << ((pos + k) % 8)) as u8;
            }
            pos += group.bits;
        }
        let residual = self.encode_residual(head, source, &base, f16_to_f32(scale));
        packed[23] = (residual[0] | residual[1] << 4) as u8;
        packed[24] = (residual[2] | residual[3] << 4) as u8;
        let mut decoded = [0.0; ROW_DIM];
        self.decoder.decode(head, &packed, &mut decoded)?;
        let gram = self.head_gram(head);
        let before = error(source, &base, gram);
        let after = error(source, &decoded, gram);
        if !before.is_finite() || !after.is_finite() {
            return Err(invalid("nonfinite encoding distortion"));
        }
        if after > before {
            packed[23..].fill(0);
        }
        Ok(packed)
    }

    fn encode_base(&self, h: usize, x: &Row) -> (u16, [usize; 32], Row) {
        let groups = &self.decoder.groups[h * 32..(h + 1) * 32];
        let gram = self.head_gram(h);
        let mut s = scale_bits(
            (x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / ROW_DIM as f64).sqrt() as f32,
        );
        let mut ids = [0usize; 32];
        let mut y = [0.0; ROW_DIM];
        let sf = f16_to_f32(s);
        for (j, group) in groups.iter().enumerate() {
            let mut best = f32::INFINITY;
            for (i, c) in group.centers.iter().enumerate() {
                let d = std::array::from_fn(|k| x[j * 4 + k] / sf - c[k]);
                let e = quad4(&d, &self.metrics[h * 32 + j]);
                if e < best {
                    best = e;
                    ids[j] = i;
                }
            }
            for k in 0..4 {
                y[j * 4 + k] = sf * group.centers[ids[j]][k];
            }
        }
        for _ in 0..2 {
            let den = dotg(&y, &y, gram);
            if den > 1e-30 {
                let factor = (dotg(x, &y, gram) / den).clamp(0.5, 1.5);
                let sn = scale_bits((f64::from(f16_to_f32(s)) * factor) as f32);
                let yn = std::array::from_fn(|k| {
                    f16_to_f32(sn) * groups[k / 4].centers[ids[k / 4]][k % 4]
                });
                if error(x, &yn, gram) < error(x, &y, gram) {
                    s = sn;
                    y = yn;
                }
            }
            let d: Row = std::array::from_fn(|i| x[i] - y[i]);
            let mut z: Row =
                std::array::from_fn(|i| (0..ROW_DIM).map(|j| gram[i * ROW_DIM + j] * d[j]).sum());
            for (j, group) in groups.iter().enumerate() {
                let m = std::array::from_fn(|i| gram[(j * 4 + i / 4) * ROW_DIM + j * 4 + i % 4]);
                let mut best = 0.0;
                let mut id = ids[j];
                let mut step = [0.0; 4];
                for (k, c) in group.centers.iter().enumerate() {
                    let delta = std::array::from_fn(|i| f16_to_f32(s) * c[i] - y[j * 4 + i]);
                    let e = quad4(&delta, &m)
                        - 2.0 * (0..4).map(|i| delta[i] * z[j * 4 + i]).sum::<f32>();
                    if e < best {
                        best = e;
                        id = k;
                        step = delta;
                    }
                }
                if id != ids[j] {
                    ids[j] = id;
                    for k in 0..4 {
                        y[j * 4 + k] = f16_to_f32(s) * group.centers[id][k];
                    }
                    for k in 0..ROW_DIM {
                        z[k] -= (0..4)
                            .map(|i| gram[k * ROW_DIM + j * 4 + i] * step[i])
                            .sum::<f32>();
                    }
                }
            }
        }
        (s, ids, y)
    }

    fn pick_residual(&self, h: usize, j: usize, target: &[f64; 32]) -> usize {
        let mut best = 0;
        let mut loss = f64::INFINITY;
        for id in 0..16 {
            let c = self.residual_center(h, j, id);
            let v = self.residual_norms[(h * 4 + j) * 16 + id]
                - 2.0
                    * c.iter()
                        .zip(target)
                        .map(|(&x, &y)| f64::from(x) * y)
                        .sum::<f64>();
            if v < loss {
                loss = v;
                best = id;
            }
        }
        best
    }

    fn encode_residual(&self, h: usize, x: &Row, y: &Row, s: f32) -> [usize; 4] {
        let g = self.head_gram(h);
        let d: Row = std::array::from_fn(|i| (x[i] - y[i]) / s);
        let mut ids = [0; 4];
        let mut v = [0.0; ROW_DIM];
        for (j, id) in ids.iter_mut().enumerate() {
            let off = j * 32;
            let target = std::array::from_fn(|i| {
                (0..32)
                    .map(|k| {
                        f64::from(g[(off + i) * ROW_DIM + off + k])
                            * f64::from(d[off + k] - v[off + k])
                    })
                    .sum()
            });
            *id = self.pick_residual(h, j, &target);
            for k in 0..32 {
                v[off + k] += self.residual_center(h, j, *id)[k];
            }
        }
        for _ in 0..2 {
            for (j, current) in ids.iter_mut().enumerate() {
                let off = j * 32;
                let old = self.residual_center(h, j, *current);
                let target = std::array::from_fn(|i| {
                    (0..ROW_DIM)
                        .map(|k| f64::from(g[(off + i) * ROW_DIM + k]) * f64::from(d[k] - v[k]))
                        .sum::<f64>()
                        + (0..32)
                            .map(|k| {
                                f64::from(g[(off + i) * ROW_DIM + off + k]) * f64::from(old[k])
                            })
                            .sum::<f64>()
                });
                let id = self.pick_residual(h, j, &target);
                let c = self.residual_center(h, j, id);
                for k in 0..32 {
                    v[off + k] += c[k] - old[k];
                }
                *current = id;
            }
        }
        ids
    }

    /// Stream contiguous Q5_0 rows for one head, with constant row scratch.
    /// The caller owns the destination and must discard partial output on error.
    pub fn encode_q5_rows<R: Read, W: Write>(
        &self,
        head: usize,
        rows: u64,
        reader: &mut R,
        writer: &mut W,
    ) -> io::Result<u64> {
        if head >= HEADS || rows.checked_mul(ROW_BYTES as u64).is_none() {
            return Err(invalid("invalid PLE streaming request"));
        }
        let mut source = [0; SOURCE_ROW_BYTES];
        for _ in 0..rows {
            reader.read_exact(&mut source)?;
            let values = decode_q5(&source);
            writer.write_all(&self.encode(head, &values)?)?;
        }
        Ok(rows * ROW_BYTES as u64)
    }
}

// This format's encoder used positive F16 rounding with ties upward. Keep the
// original quantizer rounding to reproduce its bytes (not general FP16 conversion).
fn scale_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let e = ((b >> 23) & 255) as i32 - 127 + 15;
    let v = if e <= 0 {
        (x * 16_777_216.0).round().clamp(0.0, 1024.0) as u16
    } else if e >= 31 {
        0x7bff
    } else {
        (((e as u32) << 10) + (((b & 0x7fffff) + 0x1000) >> 13)).min(0x7bff) as u16
    };
    v.max(1)
}

fn quad4(d: &[f32; 4], m: &[f32; 16]) -> f32 {
    let mut v = 0.0;
    for i in 0..4 {
        for j in 0..4 {
            v += d[i] * m[i * 4 + j] * d[j];
        }
    }
    v
}

fn dotg(x: &Row, y: &Row, g: &[f32]) -> f64 {
    let mut a = 0.0;
    for i in 0..ROW_DIM {
        let mut z = 0.0;
        for j in 0..ROW_DIM {
            z += g[i * ROW_DIM + j] * y[j];
        }
        a += f64::from(x[i]) * f64::from(z);
    }
    a
}

fn error(x: &Row, y: &Row, g: &[f32]) -> f64 {
    let d = std::array::from_fn(|i| x[i] - y[i]);
    let e = dotg(&d, &d, g);
    if e.is_finite() {
        e.max(0.0)
    } else {
        e
    }
}

fn decode_q5(bytes: &[u8; SOURCE_ROW_BYTES]) -> Row {
    std::array::from_fn(|k| {
        let j = k / 32;
        let i = k % 32;
        let a = &bytes[j * 22..j * 22 + 22];
        let s = f16_to_f32(u16::from_le_bytes([a[0], a[1]]));
        let h = u32::from_le_bytes([a[2], a[3], a[4], a[5]]);
        let q = if i < 16 {
            a[6 + i] & 15
        } else {
            a[6 + i - 16] >> 4
        };
        let q = q | (((h >> i) & 1) as u8 * 16);
        (i32::from(q) - 16) as f32 * s
    })
}
