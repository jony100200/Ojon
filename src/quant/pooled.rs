//! Pooled-statistics rounding for mixture-of-experts layers, in the stock Q2_K / Q3_K block layouts.
//!
//! LDLQ needs the second moments H of each matrix's inputs. In a layer of hundreds of experts most experts
//! see far fewer calibration tokens than H has columns, so a per-expert H is noise and is usually cut into small
//! diagonal blocks. All experts of a layer read the same space, so here every expert gets one full-width H:
//! the layer's shared estimate, blended with its own by how many tokens it saw ([`Pool`]). For the matrix after the
//! nonlinearity the shared estimate comes from passing other experts' tokens through this expert.
//!
//! With H = U·D·Uᵀ (U unit upper), a row error e costs Σⱼ Dⱼ (eⱼ + Σ_{k<j} eₖUₖⱼ)², so columns are rounded left to
//! right against `w + e·U`, and scales are fitted per 256-value block on that corrected target, weighted by D.

use super::kquant::{f16_to_f32, f32_to_f16, QK_K};

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum LowBit {
    Q2K,
    Q3K,
}

impl LowBit {
    pub fn block_bytes(self) -> usize {
        if self == Self::Q2K {
            84
        } else {
            110
        }
    }
    pub fn ggml_type(self) -> u32 {
        if self == Self::Q2K {
            10
        } else {
            11
        }
    }
}

const LANES: usize = 16;

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let ((ca, ra), (cb, rb)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    let tail: f32 = ra.iter().zip(rb).map(|(x, y)| x * y).sum();
    let mut s = [0.0f32; LANES];
    for (x, y) in ca.iter().zip(cb) {
        for i in 0..LANES {
            s[i] += x[i] * y[i];
        }
    }
    s.iter().sum::<f32>() + tail
}

fn axpy(a: f32, x: &[f32], y: &mut [f32]) {
    y.iter_mut().zip(x).for_each(|(y, x)| *y += a * x);
}

/// XᵀX for `x` = tokens × `n`, each token multiplied by its entry in `weight` (empty: 1).
pub fn gram(x: &[f32], n: usize, weight: &[f32]) -> Vec<f32> {
    let mut h = vec![0.0f32; n * n];
    for (b, block) in x.chunks(64 * n).enumerate() {
        for i in 0..n {
            let row = &mut h[i * n + i..(i + 1) * n];
            for (t, x) in block.chunks_exact(n).enumerate() {
                let w = weight.get(b * 64 + t).map_or(1.0, |w| w * w);
                axpy(w * x[i], &x[i..], row);
            }
        }
    }
    for i in 0..n {
        for j in 0..i {
            h[i * n + j] = h[j * n + i];
        }
    }
    h
}

/// How far an expert's own statistics are trusted over the shared ones: `cap·c / (c + half)` for `c` own tokens.
#[derive(Debug, Clone, Copy)]
pub struct Pool {
    pub half: f32,
    pub cap: f32,
    /// Factor on off-diagonal entries (1 keeps them).
    pub off_diagonal: f32,
    /// Added to the diagonal, as a share of its mean.
    pub damp: f32,
}

impl Pool {
    /// Matrices that read the layer's shared input.
    pub const INPUT: Self = Self {
        half: 1200.0,
        cap: 1.0,
        off_diagonal: 1.0,
        damp: 0.03,
    };
    /// Matrices behind an expert's own nonlinearity: borrowed statistics are only a likeness there.
    pub const HIDDEN: Self = Self {
        half: 500.0,
        cap: 0.5,
        off_diagonal: 0.5,
        damp: 0.01,
    };

    /// Blend two second-moment matrices, each brought to mean diagonal 1 first.
    pub fn blend(&self, shared: &[f32], own: &[f32], tokens: usize, n: usize) -> Vec<f32> {
        let inv_mean = |h: &[f32]| {
            let s: f32 = (0..n).map(|i| h[i * n + i]).sum();
            if s > 0.0 {
                n as f32 / s
            } else {
                0.0
            }
        };
        let (gs, go) = (inv_mean(shared), inv_mean(own));
        let c = tokens as f32;
        let m = if go == 0.0 {
            0.0
        } else if gs == 0.0 {
            1.0
        } else {
            self.cap * c / (c + self.half)
        };
        let mut h: Vec<f32> = shared
            .iter()
            .zip(own)
            .map(|(s, o)| self.off_diagonal * ((1.0 - m) * gs * s + m * go * o))
            .collect();
        for i in 0..n {
            h[i * n + i] = h[i * n + i] / self.off_diagonal + self.damp;
        }
        h
    }
}

/// H = U·D·Uᵀ with U unit upper triangular.
pub struct Factor {
    pub(crate) n: usize,
    pub(crate) u: Vec<f32>,
    pub(crate) d: Vec<f32>,
}

impl Factor {
    pub fn new(h: &[f32], n: usize) -> Self {
        assert_eq!(h.len(), n * n);
        let (mut u, mut d, mut v) = (vec![0.0f32; n * n], vec![0.0f32; n], vec![0.0f32; n]);
        for j in (0..n).rev() {
            let rest = j + 1..n;
            for k in rest.clone() {
                v[k] = u[j * n + k] * d[k];
            }
            d[j] = (h[j * n + j] - dot(&u[j * n..][rest.clone()], &v[rest.clone()])).max(1e-9);
            u[j * n + j] = 1.0;
            for i in 0..j {
                u[i * n + j] =
                    (h[i * n + j] - dot(&u[i * n..][rest.clone()], &v[rest.clone()])) / d[j];
            }
        }
        Self { n, u, d }
    }
}

/// Step and offset of each 16-value group as the file will store them, already written into `out`.
fn fit_scales(kind: LowBit, t: &[f32], w: &[f32], out: &mut [u8]) -> ([f32; 16], [f32; 16]) {
    let (mut step, mut low) = ([0.0f32; 16], [0.0f32; 16]);
    for g in 0..16 {
        let (t, w) = (&t[16 * g..][..16], &w[16 * g..][..16]);
        let mut best = f32::INFINITY;
        let mut keep = |s: f32, a: f32, levels: (f32, f32)| {
            let err: f32 = t
                .iter()
                .zip(w)
                .map(|(t, w)| {
                    let e = t - a - s * level(*t, s_or(s), a, levels);
                    w * e * e
                })
                .sum();
            if err < best {
                (best, step[g], low[g]) = (err, s, a);
            }
        };
        match kind {
            LowBit::Q3K => {
                let peak = t
                    .iter()
                    .fold(0.0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
                for f in [1.0, 0.93, 0.86, 0.79, 0.72, 0.65, 0.58f32] {
                    let s = s_or(peak / -4.0 * f);
                    let (mut a, mut b) = (0.0f32, 1e-30f32);
                    for (t, w) in t.iter().zip(w) {
                        let q = level(*t, s, 0.0, (-4.0, 3.0));
                        a += w * q * t;
                        b += w * q * q;
                    }
                    keep(a / b, 0.0, (-4.0, 3.0));
                }
            }
            LowBit::Q2K => {
                let (lo, hi) = t.iter().fold((0.0f32, f32::NEG_INFINITY), |(l, h), &v| {
                    (l.min(v), h.max(v))
                });
                let sw = w.iter().sum::<f32>().max(1e-30);
                let mt = t.iter().zip(w).map(|(t, w)| t * w).sum::<f32>() / sw;
                for f in [1.0, 0.92, 0.84, 0.76, 0.68, 0.6f32] {
                    let c = (lo + hi) / 2.0;
                    let (mut a, mut s) = (c + (lo - c) * f, ((hi - lo) * f / 3.0).max(1e-12));
                    for _ in 0..2 {
                        let q: Vec<f32> = t.iter().map(|t| level(*t, s, a, (0.0, 3.0))).collect();
                        let mq = q.iter().zip(w).map(|(q, w)| q * w).sum::<f32>() / sw;
                        let (mut x, mut y) = (0.0f32, 1e-30f32);
                        for i in 0..16 {
                            x += w[i] * (q[i] - mq) * (t[i] - mt);
                            y += w[i] * (q[i] - mq) * (q[i] - mq);
                        }
                        s = (x / y).max(1e-12);
                        a = (mt - s * mq).min(0.0);
                    }
                    keep(s, a, (0.0, 3.0));
                }
            }
        }
    }
    match kind {
        LowBit::Q2K => {
            let mut put = |v: &mut [f32; 16], sign: f32, shift: u32, at: usize| {
                let top = v.iter().fold(0.0f32, |m, x| m.max(x * sign)) / 15.0;
                let half = f32_to_f16(top);
                out[at..at + 2].copy_from_slice(&half.to_le_bytes());
                for (g, x) in v.iter_mut().enumerate() {
                    let q = (*x * sign / top.max(1e-30)).round().clamp(0.0, 15.0);
                    out[g] |= (q as u8) << shift;
                    *x = sign * f16_to_f32(half) * q;
                }
            };
            put(&mut step, 1.0, 0, 80);
            put(&mut low, -1.0, 4, 82);
        }
        LowBit::Q3K => {
            let peak = step
                .iter()
                .fold(0.0f32, |m, &v| if v.abs() > m.abs() { v } else { m });
            let unit = peak / -32.0;
            let half = f32_to_f16(unit);
            out[108..110].copy_from_slice(&half.to_le_bytes());
            for (g, s) in step.iter_mut().enumerate() {
                let q = (*s / s_or(unit)).round().clamp(-32.0, 31.0);
                let l = (q as i32 + 32) as u8;
                out[96 + g % 8] |= (l & 15) << (4 * (g / 8));
                out[104 + g % 4] |= (l >> 4) << (2 * (g / 4));
                *s = f16_to_f32(half) * q;
            }
        }
    }
    (step, low)
}

fn s_or(s: f32) -> f32 {
    if s == 0.0 {
        1.0
    } else {
        s
    }
}

fn level(t: f32, step: f32, low: f32, (min, max): (f32, f32)) -> f32 {
    ((t - low) / step).round_ties_even().clamp(min, max)
}

/// Round `w` (rows × n, n a multiple of 256) into `out`; returns the weights the engine will read back.
pub fn quantize(kind: LowBit, w: &[f32], f: &Factor, out: &mut [u8]) -> Vec<f32> {
    let (n, bytes) = (f.n, kind.block_bytes());
    assert!(
        n.is_multiple_of(QK_K) && w.len().is_multiple_of(n) && out.len() == w.len() / QK_K * bytes
    );
    out.fill(0);
    let mut back = vec![0.0f32; w.len()];
    let mut e = vec![0.0f32; n];
    for ((w, back), out) in w
        .chunks_exact(n)
        .zip(back.chunks_exact_mut(n))
        .zip(out.chunks_exact_mut(n / QK_K * bytes))
    {
        for (b, out) in out.chunks_exact_mut(bytes).enumerate() {
            let c0 = b * QK_K;
            let mut t = [0.0f32; QK_K];
            t.copy_from_slice(&w[c0..c0 + QK_K]);
            for (k, e) in e[..c0].iter().enumerate() {
                axpy(*e, &f.u[k * n + c0..][..QK_K], &mut t);
            }
            let (step, low) = fit_scales(kind, &t, &f.d[c0..c0 + QK_K], out);
            for j in 0..QK_K {
                let (s, a) = (step[j / 16], low[j / 16]);
                let q = match kind {
                    LowBit::Q2K => level(t[j], s_or(s), a, (0.0, 3.0)),
                    LowBit::Q3K => level(t[j], s_or(s), 0.0, (-4.0, 3.0)),
                };
                back[c0 + j] = a + s * q;
                e[c0 + j] = w[c0 + j] - back[c0 + j];
                axpy(
                    e[c0 + j],
                    &f.u[(c0 + j) * n + c0 + j + 1..][..QK_K - 1 - j],
                    &mut t[j + 1..],
                );
                let (at, l) = (j / 128 * 32 + j % 32, j % 128 / 32 * 2);
                match kind {
                    LowBit::Q2K => out[16 + at] |= (q as u8) << l,
                    LowBit::Q3K => {
                        let v = (q as i32 + 4) as u8;
                        out[j % 32] |= (v >> 2) << (j / 32);
                        out[32 + at] |= (v & 3) << l;
                    }
                }
            }
        }
    }
    back
}

/// Round one row by itself: `heat` says how much each input column matters and nothing is known of how the inputs move
/// together, so no error is carried on.
pub fn quantize_alone(kind: LowBit, x: &[f32], heat: &[f32], out: &mut [u8]) {
    out.fill(0);
    let blocks = x
        .as_chunks::<QK_K>()
        .0
        .iter()
        .zip(heat.as_chunks::<QK_K>().0);
    for ((x, heat), out) in blocks.zip(out.chunks_exact_mut(kind.block_bytes())) {
        let (step, low) = fit_scales(kind, x, heat, out);
        for (j, &x) in x.iter().enumerate() {
            let (at, shift) = (j / 128 * 32 + j % 32, j % 128 / 32 * 2);
            match kind {
                LowBit::Q2K => {
                    let q = level(x, s_or(step[j / 16]), low[j / 16], (0.0, 3.0));
                    out[16 + at] |= (q as u8) << shift;
                }
                LowBit::Q3K => {
                    let q = (level(x, s_or(step[j / 16]), 0.0, (-4.0, 3.0)) as i32 + 4) as u8;
                    out[j % 32] |= (q >> 2) << (j / 32);
                    out[32 + at] |= (q & 3) << shift;
                }
            }
        }
    }
}

/// The weights an engine reads back from Q3_K blocks.
pub fn decode_q3k(data: &[u8], out: &mut [f32]) {
    for (b, out) in data
        .as_chunks::<110>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<QK_K>().0)
    {
        let unit = f16_to_f32(u16::from_le_bytes([b[108], b[109]]));
        for (j, out) in out.iter_mut().enumerate() {
            let g = j / 16;
            let l =
                (b[96 + g % 8] >> (4 * (g / 8)) & 15) | (b[104 + g % 4] >> (2 * (g / 4)) & 3) << 4;
            let q = (b[32 + j / 128 * 32 + j % 32] >> (j % 128 / 32 * 2) & 3)
                | (b[j % 32] >> (j / 32) & 1) << 2;
            *out = unit * (i32::from(l) - 32) as f32 * (i32::from(q) - 4) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u32);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            self.0 as f32 / u32::MAX as f32 - 0.5
        }
    }

    /// Tokens that share a few directions, like real activations.
    fn tokens(count: usize, n: usize, r: &mut Rng, load: &[f32]) -> Vec<f32> {
        let mut x = vec![0.0; count * n];
        for x in x.chunks_exact_mut(n) {
            x.iter_mut().for_each(|v| *v = 0.3 * r.next());
            for l in load.chunks_exact(n) {
                axpy(4.0 * r.next(), l, x);
            }
        }
        x
    }

    fn output_error(w: &[f32], q: &[f32], x: &[f32], n: usize) -> f32 {
        let (mut e, mut s) = (0.0, 0.0);
        for (w, q) in w.chunks_exact(n).zip(q.chunks_exact(n)) {
            for x in x.chunks_exact(n) {
                let y = dot(w, x);
                e += (y - dot(q, x)).powi(2);
                s += y * y;
            }
        }
        e / s
    }

    #[test]
    fn factor_rebuilds_the_matrix() {
        let (n, mut r) = (48, Rng(5));
        let x: Vec<f32> = (0..200 * n).map(|_| r.next()).collect();
        let h = gram(&x, n, &[]);
        let f = Factor::new(&h, n);
        for i in 0..n {
            for j in 0..n {
                let got: f32 = (0..n)
                    .map(|k| f.u[i * n + k] * f.d[k] * f.u[j * n + k])
                    .sum();
                assert!(
                    (got - h[i * n + j]).abs() < 1e-2,
                    "{i},{j}: {got} vs {}",
                    h[i * n + j]
                );
            }
        }
    }

    /// The bytes must mean what ggml's dequantize_row_q2_K / q3_K read out of them.
    #[test]
    fn file_bytes_decode_to_the_returned_weights() {
        let mut r = Rng(9);
        let w: Vec<f32> = (0..2 * 512).map(|_| r.next()).collect();
        let mut eye = vec![0.0; 512 * 512];
        (0..512).for_each(|i| eye[i * 513] = 1.0);
        let f = Factor::new(&eye, 512);
        for kind in [LowBit::Q2K, LowBit::Q3K] {
            let mut out = vec![0u8; 4 * kind.block_bytes()];
            let back = quantize(kind, &w, &f, &mut out);
            for (b, y) in out
                .chunks_exact(kind.block_bytes())
                .zip(back.as_chunks::<256>().0.iter())
            {
                let half = |i: usize| f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]));
                for (j, y) in y.iter().enumerate() {
                    let (g, at, l) = (j / 16, j / 128 * 32 + j % 32, j % 128 / 32 * 2);
                    let v = match kind {
                        LowBit::Q2K => {
                            half(80) * (b[g] & 15) as f32 * ((b[16 + at] >> l) & 3) as f32
                                - half(82) * (b[g] >> 4) as f32
                        }
                        LowBit::Q3K => {
                            let s = ((b[96 + g % 8] >> (4 * (g / 8))) & 15)
                                | (((b[104 + g % 4] >> (2 * (g / 4))) & 3) << 4);
                            let high = if (b[j % 32] >> (j / 32)) & 1 == 1 {
                                0
                            } else {
                                4
                            };
                            half(108)
                                * (s as i32 - 32) as f32
                                * (((b[32 + at] >> l) & 3) as i32 - high) as f32
                        }
                    };
                    assert!((v - y).abs() < 1e-6, "{kind:?} value {j}: {v} vs {y}");
                }
            }
        }
    }

    #[test]
    fn pooling_beats_both_no_feedback_and_scarce_own_statistics() {
        let (n, rows, mut r) = (256, 24, Rng(3));
        let load: Vec<f32> = (0..60 * n).map(|_| r.next()).collect();
        let w: Vec<f32> = (0..rows * n).map(|_| r.next()).collect();
        let (all, own, test) = (
            tokens(2000, n, &mut r, &load),
            tokens(20, n, &mut r, &load),
            tokens(300, n, &mut r, &load),
        );
        let (hs, ho) = (gram(&all, n, &[]), gram(&own, n, &[]));
        for kind in [LowBit::Q2K, LowBit::Q3K] {
            let mut out = vec![0u8; rows * kind.block_bytes()];
            let mut score = |h: Vec<f32>| {
                output_error(
                    &w,
                    &quantize(kind, &w, &Factor::new(&h, n), &mut out),
                    &test,
                    n,
                )
            };
            let mut diagonal = Pool::INPUT.blend(&hs, &ho, 20, n);
            (0..n * n)
                .filter(|i| i % (n + 1) != 0)
                .for_each(|i| diagonal[i] = 0.0);
            let (plain, scarce, pooled) = (
                score(diagonal),
                score(Pool::INPUT.blend(&ho, &ho, 20, n)),
                score(Pool::INPUT.blend(&hs, &ho, 20, n)),
            );
            assert!(
                pooled < 0.8 * plain && pooled < 0.8 * scarce,
                "{kind:?}: pooled {pooled}, plain {plain}, own only {scarce}"
            );
        }
    }
}
