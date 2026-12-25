//! Error-compensating re-rounding (LDLQ / GPTQ order) on the scales a K-quant file already has.
//! The target file keeps its own scales and mins (from llama-quantize, imatrix and all); only the
//! integer levels are chosen again from the higher-precision source, column by column, pushing each
//! rounding error onto the columns not yet rounded through the inverse-Hessian Cholesky factor.
//! Plain re-rounding (no feedback) on the same scales reproduces the stock file, so it is the control.
//! Types: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K. Hessians are block-diagonal in [`HB`]-column blocks (from `ks_gram`).

use super::kquant::{f16_to_f32, QK_K};

/// Hessian block width (columns): `ks_gram` stores block-diagonal input statistics in HB×HB blocks.
pub const HB: usize = 128;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Grid {
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
}

impl Grid {
    pub fn from_ggml(t: u32) -> Option<Self> {
        match t {
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            _ => None,
        }
    }
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Q2K => 84,
            Self::Q3K => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
        }
    }
    /// Level range: value = step·l − offset with l in lo..=hi.
    fn range(self) -> (i32, i32) {
        match self {
            Self::Q2K => (0, 3),
            Self::Q3K => (-4, 3),
            Self::Q4K => (0, 15),
            Self::Q5K => (0, 31),
            Self::Q6K => (0, 63),
        }
    }

    /// Step and offset of every value of one block, read from its stored scales.
    fn grid(self, b: &[u8], step: &mut [f32], off: &mut [f32]) {
        match self {
            // Q2_K: scales[16] (4-bit scale | 4-bit min per 16 values), qs[64], d, dmin; value k uses scales[k / 16]
            Self::Q2K => {
                let d = f16_to_f32(u16::from_le_bytes([b[80], b[81]]));
                let dmin = f16_to_f32(u16::from_le_bytes([b[82], b[83]]));
                for g in 0..16 {
                    step[16 * g..16 * g + 16].fill(d * (b[g] & 0xF) as f32);
                    off[16 * g..16 * g + 16].fill(dmin * (b[g] >> 4) as f32);
                }
            }
            Self::Q3K => {
                let d = f16_to_f32(u16::from_le_bytes([b[108], b[109]]));
                let s = &b[96..108];
                for j in 0..16 {
                    let lo = if j < 8 { s[j] & 0xF } else { s[j - 8] >> 4 };
                    let sc = (lo | (((s[8 + j % 4] >> (2 * (j / 4))) & 3) << 4)) as i32 - 32;
                    step[16 * j..16 * j + 16].fill(d * sc as f32);
                    off[16 * j..16 * j + 16].fill(0.0);
                }
            }
            Self::Q4K | Self::Q5K => {
                let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                let dmin = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
                let q = &b[4..16];
                for j in 0..8 {
                    let (sc, m) = if j < 4 {
                        (q[j] & 63, q[j + 4] & 63)
                    } else {
                        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
                    };
                    step[32 * j..32 * j + 32].fill(d * sc as f32);
                    off[32 * j..32 * j + 32].fill(dmin * m as f32);
                }
            }
            Self::Q6K => {
                let d = f16_to_f32(u16::from_le_bytes([b[208], b[209]]));
                for g in 0..16 {
                    let st = d * (b[192 + g] as i8) as f32;
                    step[16 * g..16 * g + 16].fill(st);
                    off[16 * g..16 * g + 16].fill(32.0 * st);
                }
            }
        }
    }

    /// Write 256 levels into the block, leaving its scale bytes as they are.
    fn pack(self, b: &mut [u8], lv: &[i32]) {
        match self {
            // value k = 128c + 32j + 16h + l lives in qs[32c + 16h + l] at bits 2j
            Self::Q2K => {
                b[16..80].fill(0);
                for (k, &l) in lv.iter().enumerate() {
                    let (c, j, h, i) = (k / 128, (k % 128) / 32, (k % 32) / 16, k % 16);
                    b[16 + 32 * c + 16 * h + i] |= ((l as u8) & 3) << (2 * j);
                }
            }
            Self::Q3K => {
                b[..96].fill(0);
                for (j, &l) in lv.iter().enumerate() {
                    let u = (l + 4) as u8;
                    if u > 3 {
                        b[j % 32] |= 1 << (j / 32);
                    }
                }
                for c in (0..QK_K).step_by(128) {
                    for l in 0..32 {
                        let q = |o: usize| ((lv[c + l + o] + 4) as u8) & 3;
                        b[32 + c / 4 + l] = q(0) | (q(32) << 2) | (q(64) << 4) | (q(96) << 6);
                    }
                }
            }
            Self::Q4K => {
                for c in 0..4 {
                    for l in 0..32 {
                        b[16 + 32 * c + l] = (lv[64 * c + l] as u8 & 0xF) | ((lv[64 * c + 32 + l] as u8 & 0xF) << 4);
                    }
                }
            }
            Self::Q5K => {
                b[16..48].fill(0);
                for c in 0..4 {
                    for l in 0..32 {
                        let (a, z) = (lv[64 * c + l] as u8, lv[64 * c + 32 + l] as u8);
                        b[48 + 32 * c + l] = (a & 0xF) | ((z & 0xF) << 4);
                        if a & 16 != 0 {
                            b[16 + l] |= 1 << (2 * c);
                        }
                        if z & 16 != 0 {
                            b[16 + l] |= 1 << (2 * c + 1);
                        }
                    }
                }
            }
            Self::Q6K => {
                for k in 0..2 {
                    let (n, ql, qh) = (128 * k, 64 * k, 128 + 32 * k);
                    for l in 0..32 {
                        let q = |o: usize| lv[n + l + o] as u8;
                        b[ql + l] = (q(0) & 0xF) | ((q(64) & 0xF) << 4);
                        b[ql + l + 32] = (q(32) & 0xF) | ((q(96) & 0xF) << 4);
                        b[qh + l] = (q(0) >> 4) | ((q(32) >> 4) << 2) | ((q(64) >> 4) << 4) | ((q(96) >> 4) << 6);
                    }
                }
            }
        }
    }
}

/// Upper Cholesky factor of H⁻¹ (GPTQ order) for one HB×HB block, damped by `damp`·mean(diag).
/// Dead inputs (zero diagonal) get unit diagonal so their weights round plainly.
pub(crate) fn inv_chol_upper(h: &[f32], damp: f64) -> Vec<f64> {
    let n = HB;
    let mut a: Vec<f64> = h.iter().map(|&v| v as f64).collect();
    let mean = (0..n).map(|i| a[i * n + i]).sum::<f64>() / n as f64;
    for i in 0..n {
        if a[i * n + i] <= 0.0 {
            for j in 0..n {
                a[i * n + j] = 0.0;
                a[j * n + i] = 0.0;
            }
            a[i * n + i] = 1.0;
        }
        a[i * n + i] += damp * mean.max(1e-12);
    }
    // lower Cholesky L of H
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = a[i * n + j] - (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>();
            l[i * n + j] = if i == j { s.max(1e-30).sqrt() } else { s / l[j * n + j] };
        }
    }
    // H⁻¹ = L⁻ᵀ L⁻¹ via forward substitution of L⁻¹
    let mut li = vec![0.0f64; n * n];
    for c in 0..n {
        for i in c..n {
            let s: f64 = (if i == c { 1.0 } else { 0.0 }) - (c..i).map(|k| l[i * n + k] * li[k * n + c]).sum::<f64>();
            li[i * n + c] = s / l[i * n + i];
        }
    }
    let mut hi = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            hi[i * n + j] = (i.max(j)..n).map(|k| li[k * n + i] * li[k * n + j]).sum();
        }
    }
    // upper Cholesky U of H⁻¹ (H⁻¹ = Uᵀ U)
    let mut u = vec![0.0f64; n * n];
    for i in 0..n {
        for j in i..n {
            let s: f64 = hi[i * n + j] - (0..i).map(|k| u[k * n + i] * u[k * n + j]).sum::<f64>();
            u[i * n + j] = if i == j { s.max(1e-30).sqrt() } else { s / u[i * n + i] };
        }
    }
    u
}

fn nearest_int(f: f32) -> i32 {
    let bits = (f + 12582912.0).to_bits() as i32;
    (bits & 0x007f_ffff) - 0x0040_0000
}

/// GPTAQ-style alignment (H5 heal, output-aware): replace `w` by W' = W·(I + (C − H)·(H + λI)⁻¹) per HB-column block, where
/// H = Σ x xᵀ over the compressed model's own inputs and C = Σ x_ref xᵀ pairs them with the reference model's inputs
/// on the same tokens. W' x ≈ W x_ref, so rounding W' (with H) targets the reference's outputs instead of the drifted ones.
/// The I + correction form leaves W exactly as it is where the two models agree (C = H), whatever the damping; the plain
/// W·C·(H+λI)⁻¹ form shrank weakly excited directions and broke MiniCPM5-2B (KLD 0.035 → 1.04, 12-25).
pub fn align_to_reference(w: &mut [f32], rows: usize, n_in: usize, h: &[f32], c: &[f32]) {
    let n = HB;
    for blk in 0..n_in / n {
        let (hb, cb) = (&h[blk * n * n..][..n * n], &c[blk * n * n..][..n * n]);
        let mean = (0..n).map(|i| hb[i * n + i] as f64).sum::<f64>() / n as f64;
        if mean <= 0.0 {
            continue;
        }
        // Cholesky of A = H + 0.01·mean·I, then M = I + (C − H)·A⁻¹, row by row as A·m_r = (C − H)_r
        let mut l = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let a = hb[i * n + j] as f64 + if i == j { 0.01 * mean } else { 0.0 };
                let s = a - (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum::<f64>();
                l[i * n + j] = if i == j { s.max(1e-30).sqrt() } else { s / l[j * n + j] };
            }
        }
        let mut m = vec![0.0f64; n * n]; // m[r][col] = row r of M
        for r in 0..n {
            let mut y = vec![0.0f64; n];
            for i in 0..n {
                y[i] = ((cb[r * n + i] - hb[r * n + i]) as f64 - (0..i).map(|k| l[i * n + k] * y[k]).sum::<f64>()) / l[i * n + i];
            }
            for i in (0..n).rev() {
                y[i] = (y[i] - (i + 1..n).map(|k| l[k * n + i] * y[k]).sum::<f64>()) / l[i * n + i];
            }
            y[r] += 1.0;
            m[r * n..][..n].copy_from_slice(&y);
        }
        for row in 0..rows {
            let wb = &mut w[row * n_in + blk * n..][..n];
            let old: Vec<f64> = wb.iter().map(|&v| v as f64).collect();
            for (j, out) in wb.iter_mut().enumerate() {
                *out = (0..n).map(|i| old[i] * m[i * n + j]).sum::<f64>() as f32;
            }
        }
    }
}

/// Re-round a row-major matrix `w` (`rows` × `n_in`) into `blocks` (its rows already quantized as `grid`,
/// scales kept). With `h` (n_in/HB Hessian blocks) the error feedback is used; with `None` it is plain rounding.
pub fn reround(grid: Grid, w: &[f32], rows: usize, n_in: usize, h: Option<&[f32]>, blocks: &mut [u8]) {
    let (nb, bb) = (n_in / QK_K, grid.block_bytes());
    assert!(n_in.is_multiple_of(QK_K) && w.len() == rows * n_in && blocks.len() == rows * nb * bb);
    let (lo, hi) = grid.range();
    let (mut step, mut off) = (vec![0.0f32; rows * n_in], vec![0.0f32; rows * n_in]);
    for r in 0..rows {
        for b in 0..nb {
            let i = r * n_in + b * QK_K;
            grid.grid(&blocks[(r * nb + b) * bb..][..bb], &mut step[i..i + QK_K], &mut off[i..i + QK_K]);
        }
    }
    let round = |v: f32, d: f32, m: f32| if d == 0.0 { lo.max(0).min(hi) } else { nearest_int((v + m) / d).clamp(lo, hi) };
    let mut lv = vec![0i32; rows * n_in];
    match h {
        None => {
            for i in 0..rows * n_in {
                lv[i] = round(w[i], step[i], off[i]);
            }
        }
        Some(h) => {
            assert_eq!(h.len(), n_in * HB);
            let mut wk = w.to_vec();
            for blk in 0..n_in / HB {
                let u = inv_chol_upper(&h[blk * HB * HB..][..HB * HB], 0.01);
                for j in 0..HB {
                    let c = blk * HB + j;
                    for r in 0..rows {
                        let i = r * n_in + c;
                        let v = wk[i];
                        let l = round(v, step[i], off[i]);
                        lv[i] = l;
                        let e = ((v - (step[i] * l as f32 - off[i])) as f64 / u[j * HB + j]) as f32;
                        let row = &mut wk[r * n_in + blk * HB..][..HB];
                        for k in j + 1..HB {
                            row[k] -= e * u[j * HB + k] as f32;
                        }
                    }
                }
            }
        }
    }
    for r in 0..rows {
        for b in 0..nb {
            grid.pack(&mut blocks[(r * nb + b) * bb..][..bb], &lv[r * n_in + b * QK_K..][..QK_K]);
        }
    }
}

#[cfg(test)]
mod tests {
    /// With the reference identical to the model (C = H) the alignment must leave W (almost) unchanged,
    /// and with x = 2·x_ref it must halve W (W' x = W x_ref).
    #[test]
    fn alignment_is_identity_on_self_and_undoes_a_known_drift() {
        let (rows, n_in, t) = (3, 128, 400);
        let mut s = 9u32;
        let mut rnd = || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; (s as f32 / u32::MAX as f32) - 0.5 };
        let w: Vec<f32> = (0..rows * n_in).map(|_| rnd()).collect();
        let xr: Vec<f32> = (0..t * n_in).map(|_| rnd()).collect();
        let gram = |a: &[f32], b: &[f32]| { let mut g = vec![0.0f32; n_in * n_in]; for k in 0..t { for i in 0..n_in { for j in 0..n_in { g[i * n_in + j] += a[k * n_in + i] * b[k * n_in + j]; } } } g };
        let h = gram(&xr, &xr);
        let mut same = w.clone();
        super::align_to_reference(&mut same, rows, n_in, &h, &h);
        let d = same.iter().zip(&w).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(d < 1e-5, "self alignment moved W by {d}");
        let xq: Vec<f32> = xr.iter().map(|v| 2.0 * v).collect();
        let (hq, c) = (gram(&xq, &xq), gram(&xr, &xq));
        let mut half = w.clone();
        super::align_to_reference(&mut half, rows, n_in, &hq, &c);
        let e = half.iter().zip(&w).map(|(a, b)| (a - 0.5 * b).abs()).fold(0.0f32, f32::max);
        assert!(e < 0.02, "drift not undone: {e}");
    }

    use super::*;
    use crate::quant::kquant::{dequantize_row, quantize_row, KQuant};

    fn sample(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32) - 0.5
            })
            .collect()
    }

    /// On correlated inputs, error feedback (same stored scales) must give a lower output error than plain rounding.
    #[test]
    fn error_feedback_lowers_output_error_on_correlated_inputs() {
        let (rows, n_in, t) = (16, 512, 1024);
        let mut s = 11u32;
        let mut rnd = || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; (s as f32 / u32::MAX as f32) - 0.5 };
        let w: Vec<f32> = (0..rows * n_in).map(|_| rnd()).collect();
        let load: Vec<f32> = (0..4 * n_in).map(|_| rnd()).collect();
        let mut x = vec![0.0f32; t * n_in];
        for k in 0..t {
            let f: Vec<f32> = (0..4).map(|_| rnd()).collect();
            for c in 0..n_in { x[k * n_in + c] = 4.0 * (0..4).map(|j| f[j] * load[j * n_in + c]).sum::<f32>() + 0.3 * rnd(); }
        }
        let mut h = vec![0.0f32; n_in * HB];
        for k in 0..t { for b in 0..n_in / HB { for i in 0..HB { for j in 0..HB {
            h[b * HB * HB + i * HB + j] += x[k * n_in + b * HB + i] * x[k * n_in + b * HB + j];
        } } } }
        let rb = KQuant::Q4K.row_bytes(n_in);
        let mut q = vec![0u8; rows * rb];
        for r in 0..rows { quantize_row(KQuant::Q4K, &w[r * n_in..][..n_in], &mut q[r * rb..][..rb]); }
        let (mut plain, mut fb) = (q.clone(), q);
        reround(Grid::Q4K, &w, rows, n_in, None, &mut plain);
        reround(Grid::Q4K, &w, rows, n_in, Some(&h), &mut fb);
        let err = |qq: &[u8]| {
            let mut y = vec![0.0f32; rows * n_in];
            for r in 0..rows { dequantize_row(KQuant::Q4K, &qq[r * rb..][..rb], &mut y[r * n_in..][..n_in]); }
            let (mut e, mut sg) = (0.0f64, 0.0f64);
            for k in 0..t { for r in 0..rows {
                let (mut a, mut b) = (0.0f64, 0.0f64);
                for c in 0..n_in { a += (w[r * n_in + c] * x[k * n_in + c]) as f64; b += (y[r * n_in + c] * x[k * n_in + c]) as f64; }
                e += (a - b).powi(2); sg += a * a;
            } }
            (e / sg).sqrt()
        };
        let (ep, ef) = (err(&plain), err(&fb));
        assert!(ef < 0.9 * ep, "feedback {ef} vs plain {ep}");
    }

    /// Plain re-rounding on a block's own scales must give back the same levels (round-trip of the layout).
    #[test]
    fn plain_reround_reproduces_reference_quantizer() {
        for (kind, grid) in [(KQuant::Q4K, Grid::Q4K), (KQuant::Q5K, Grid::Q5K), (KQuant::Q6K, Grid::Q6K)] {
            let (rows, n) = (3, 512);
            let w = sample(rows * n, 99);
            let mut q = vec![0u8; rows * kind.row_bytes(n)];
            for r in 0..rows {
                quantize_row(kind, &w[r * n..][..n], &mut q[r * kind.row_bytes(n)..][..kind.row_bytes(n)]);
            }
            let mut again = q.clone();
            reround(grid, &w, rows, n, None, &mut again);
            let (mut a, mut b) = (vec![0.0f32; rows * n], vec![0.0f32; rows * n]);
            for r in 0..rows {
                dequantize_row(kind, &q[r * kind.row_bytes(n)..][..kind.row_bytes(n)], &mut a[r * n..][..n]);
                dequantize_row(kind, &again[r * kind.row_bytes(n)..][..kind.row_bytes(n)], &mut b[r * n..][..n]);
            }
            let diff = a.iter().zip(&b).filter(|(x, y)| (*x - *y).abs() > 1e-6).count();
            assert!(diff * 100 < rows * n, "{kind:?}: {diff} values differ");
        }
    }
}
