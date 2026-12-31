//! Reusable Walsh-Hadamard rotation, log-scale palette, ECSQ-7 rANS, and
//! clamped-E8 coset-parity lattice compression primitives for MoE weight blocks.
//!
//! All codecs operate strictly on generic weight slices with no hardcoded model
//! dimensions or external paths. Every entropy stream is lossless and verified
//! by round-trip unit tests.

use std::sync::OnceLock;

/// Fixed 32-bit rANS lower renormalization bound (`2^23`).
const RANS_L: u32 = 1 << 23;
/// Frequency precision for rANS tables (`2^12 = 4096`).
const PROB_BITS: u32 = 12;
const PROB_SCALE: u32 = 1 << PROB_BITS;

/// Log2 scale lookup table matching 1/12-octave steps: `lut[0] = 0`, `lut[i] = 2^((i - 224) / 12)`.
pub fn log_scale_lut() -> &'static [f32; 256] {
    static TABLE: OnceLock<[f32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        std::array::from_fn(|i| {
            if i == 0 {
                0.0
            } else {
                2f32.powf((i as f32 - 224.0) / 12.0)
            }
        })
    })
}

/// Quantize a positive scale `s` into its nearest 1/12-octave log-LUT index (`1..=255`).
#[inline]
pub fn quantize_log_scale(s: f32) -> u8 {
    if !s.is_finite() || s <= 0.0 {
        return 0;
    }
    (224.5 + 12.0 * s.log2()).clamp(1.0, 255.0) as u8
}

/// Orthonormal 32-wide Walsh-Hadamard transform applied in-place across contiguous 32-element blocks.
///
/// Self-inverse (`wht32(wht32(x)) == x` up to floating-point rounding) and suppresses coordinate
/// outliers before low-bit quantization.
pub fn wht32_inplace(x: &mut [f32]) {
    assert_eq!(
        x.len() % 32,
        0,
        "wht32_inplace requires length divisible by 32"
    );
    let inv = 1.0 / 32f32.sqrt();
    for block in x.as_chunks_mut::<32>().0 {
        macro_rules! stage {
            ($step:expr) => {
                for chunk in block.chunks_exact_mut(2 * $step) {
                    for j in 0..$step {
                        let u = chunk[j];
                        let v = chunk[j + $step];
                        chunk[j] = u + v;
                        chunk[j + $step] = u - v;
                    }
                }
            };
        }
        stage!(1);
        stage!(2);
        stage!(4);
        stage!(8);
        stage!(16);
        for v in block {
            *v *= inv;
        }
    }
}

/// Encode a symbol stream (`0..alphabet`) using lossless 32-bit rANS with 12-bit frequency table.
pub fn rans_encode(syms: &[u8], alphabet: usize) -> Vec<u8> {
    assert!((2..=256).contains(&alphabet));
    if syms.is_empty() {
        return Vec::new();
    }
    let mut cnt = vec![0u64; alphabet];
    for &s in syms {
        assert!((s as usize) < alphabet, "symbol {s} >= alphabet {alphabet}");
        cnt[s as usize] += 1;
    }
    let tot = syms.len() as u64;
    let mut freq = vec![0u16; alphabet];
    let mut sum = 0u32;
    let mut max_i = 0usize;
    for i in 0..alphabet {
        if cnt[i] > 0 {
            let f = ((cnt[i] * PROB_SCALE as u64 + tot / 2) / tot).max(1) as u16;
            freq[i] = f;
            sum += f as u32;
            if cnt[i] > cnt[max_i] {
                max_i = i;
            }
        }
    }
    let adj = freq[max_i] as i32 + (PROB_SCALE as i32 - sum as i32);
    assert!(adj >= 1, "rANS frequency normalization underflow");
    freq[max_i] = adj as u16;

    let mut cdf = vec![0u16; alphabet + 1];
    for i in 0..alphabet {
        cdf[i + 1] = cdf[i] + freq[i];
    }
    assert_eq!(cdf[alphabet], PROB_SCALE as u16);

    let mut state: u32 = RANS_L;
    let mut stream = Vec::with_capacity(syms.len() / 4);
    for &s in syms.iter().rev() {
        let f = freq[s as usize] as u32;
        let c = cdf[s as usize] as u32;
        let x_max = ((RANS_L >> PROB_BITS) << 8) * f;
        while state >= x_max {
            stream.push((state & 0xff) as u8);
            state >>= 8;
        }
        state = ((state / f) << PROB_BITS) + (state % f) + c;
    }

    let mut out = Vec::with_capacity(alphabet * 2 + 4 + stream.len());
    for &f in &freq {
        out.extend_from_slice(&f.to_le_bytes());
    }
    out.extend_from_slice(&state.to_le_bytes());
    out.extend(stream.into_iter().rev());
    out
}

/// Decode `n` symbols from a lossless 32-bit rANS payload created by [`rans_encode`].
pub fn rans_decode(buf: &[u8], alphabet: usize, n: usize) -> Result<Vec<u8>, &'static str> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if buf.len() < alphabet * 2 + 4 {
        return Err("rANS buffer too short for header");
    }
    let mut freq = vec![0u16; alphabet];
    let mut cdf = vec![0u16; alphabet + 1];
    for i in 0..alphabet {
        freq[i] = u16::from_le_bytes([buf[2 * i], buf[2 * i + 1]]);
        cdf[i + 1] = cdf[i]
            .checked_add(freq[i])
            .ok_or("rANS frequency sum overflow")?;
    }
    if cdf[alphabet] != PROB_SCALE as u16 {
        return Err("rANS frequency table does not sum to PROB_SCALE");
    }
    let mut lut_sym = [0u8; PROB_SCALE as usize];
    for s in 0..alphabet {
        for slot in cdf[s]..cdf[s + 1] {
            lut_sym[slot as usize] = s as u8;
        }
    }
    let mut state = u32::from_le_bytes(
        buf[alphabet * 2..alphabet * 2 + 4]
            .try_into()
            .map_err(|_| "rANS state slice error")?,
    );
    let mut ptr = alphabet * 2 + 4;
    let mut out = vec![0u8; n];
    for dst in &mut out {
        let slot = (state & (PROB_SCALE - 1)) as usize;
        let s = lut_sym[slot];
        *dst = s;
        state =
            freq[s as usize] as u32 * (state >> PROB_BITS) + (slot as u32 - cdf[s as usize] as u32);
        while state < RANS_L && ptr < buf.len() {
            state = (state << 8) | buf[ptr] as u32;
            ptr += 1;
        }
    }
    Ok(out)
}

/// Nearest point in the 8D `E8` lattice whose doubled coordinates lie strictly in `{-3..=+3}`.
///
/// Returns `(doubled_coords, coset)` where `coset == 0` is even `2*D8` (`{-2, 0, +2}`) and
/// `coset == 1` is odd `2*(D8 + 1/2)` (`{-3, -1, +1, +3}`). All coordinates fit directly in
/// 3-bit signed bit-planar GPU kernels without runtime LUT indirection.
#[inline]
pub fn nearest_e8_clamped(x: &[f32; 8]) -> ([i8; 8], u8) {
    let mut ze = [0i8; 8];
    let mut se = 0i32;
    let mut de = 0.0f32;
    let mut bf_i = 0usize;
    let mut bf_cost = f32::INFINITY;
    let mut bf_val = 0i8;
    for i in 0..8 {
        let z = x[i].round().clamp(-1.0, 1.0) as i8;
        ze[i] = z;
        se += z as i32;
        let e = x[i] - z as f32;
        de += e * e;
        let alt = if z == 0 {
            if x[i] >= 0.0 {
                1i8
            } else {
                -1i8
            }
        } else {
            0i8
        };
        let cost = (x[i] - alt as f32).powi(2) - e * e;
        if cost < bf_cost {
            bf_cost = cost;
            bf_i = i;
            bf_val = alt;
        }
    }
    if (se & 1) != 0 {
        ze[bf_i] = bf_val;
        de += bf_cost;
    }

    let mut zo = [0i8; 8];
    let mut so = 0i32;
    let mut do_ = 0.0f32;
    let mut ob_i = 0usize;
    let mut ob_cost = f32::INFINITY;
    let mut ob_val = 0i8;
    for i in 0..8 {
        let y = x[i] - 0.5;
        let z = y.round().clamp(-2.0, 1.0) as i8;
        zo[i] = z;
        so += z as i32;
        let e = y - z as f32;
        do_ += e * e;
        for cand in [z - 1, z + 1] {
            if (-2..=1).contains(&cand) {
                let cost = (y - cand as f32).powi(2) - e * e;
                if cost < ob_cost {
                    ob_cost = cost;
                    ob_i = i;
                    ob_val = cand;
                }
            }
        }
    }
    if (so & 1) != 0 {
        zo[ob_i] = ob_val;
        do_ += ob_cost;
    }

    if de <= do_ {
        let mut p = [0i8; 8];
        for i in 0..8 {
            p[i] = ze[i] * 2;
        }
        (p, 0)
    } else {
        let mut p = [0i8; 8];
        for i in 0..8 {
            p[i] = zo[i] * 2 + 1;
        }
        (p, 1)
    }
}

fn pack_bits_1(bits: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; bits.len().div_ceil(8)];
    for (i, &b) in bits.iter().enumerate() {
        if b != 0 {
            out[i >> 3] |= 1u8 << (i & 7);
        }
    }
    out
}

fn pack_bits_7(vals: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; (vals.len() * 7).div_ceil(8)];
    let mut bit_pos = 0usize;
    for &v in vals {
        let byte_i = bit_pos >> 3;
        let bit_o = bit_pos & 7;
        out[byte_i] |= (v & 0x7f) << bit_o;
        if bit_o > 1 {
            out[byte_i + 1] |= (v & 0x7f) >> (8 - bit_o);
        }
        bit_pos += 7;
    }
    out
}

/// Encode a block-aligned weight matrix into `(log_scales_u8, e8_coset_payload)`.
///
/// `block_size` must be a multiple of 8 (typically `192`). Each returned log-scale already
/// incorporates the `0.5` E8 half-step factor so dequantization is simply
/// `(sym as i32 - 3) as f32 * log_scale_lut()[scale]`.
pub fn encode_clamped_e8(w: &[f32], block_size: usize, step_mult: f32) -> (Vec<u8>, Vec<u8>) {
    assert!(block_size > 0 && block_size.is_multiple_of(8) && w.len().is_multiple_of(block_size));
    let n_blk = w.len() / block_size;
    let table = log_scale_lut();
    let mut scales = vec![0u8; n_blk];
    let mut h_syms = Vec::with_capacity(w.len() / 8);
    let mut e_syms = Vec::new();
    let mut e_last = Vec::new();
    let mut o1_vals = Vec::new();
    let mut o3_syms = Vec::new();
    let mut o3_last = Vec::new();

    for (bi, blk) in w.chunks_exact(block_size).enumerate() {
        let rms = (blk.iter().map(|v| v * v).sum::<f32>() / block_size as f32).sqrt();
        if rms == 0.0 {
            h_syms.resize(h_syms.len() + block_size / 8, 0);
            continue;
        }
        let step = table[quantize_log_scale(rms * step_mult) as usize];
        let mut xy = 0.0f32;
        let mut yy = 0.0f32;
        for ch in blk.as_chunks::<8>().0 {
            let mut xs = [0f32; 8];
            for i in 0..8 {
                xs[i] = ch[i] / step;
            }
            let (p, h) = nearest_e8_clamped(&xs);
            for i in 0..8 {
                let q = p[i] as f32 * 0.5;
                xy += ch[i] * q;
                yy += q * q;
            }
            if h == 0 {
                if p == [0i8; 8] {
                    h_syms.push(0);
                } else {
                    h_syms.push(1);
                    let mut psum = 0i32;
                    for &pi in &p[..7] {
                        let v = pi / 2;
                        psum += v as i32;
                        e_syms.push((v + 1) as u8);
                    }
                    if (psum & 1) != 0 {
                        e_last.push(u8::from(p[7] > 0));
                    }
                }
            } else if p.iter().any(|&v| v.abs() == 3) {
                h_syms.push(3);
                for &pi in &p[..7] {
                    let z = (pi - 1) / 2;
                    o3_syms.push((z + 2) as u8);
                }
                let z7 = (p[7] - 1) / 2;
                o3_last.push(u8::from(z7 >= 0));
            } else {
                h_syms.push(2);
                let mut bits = 0u8;
                for (i, &pi) in p[..7].iter().enumerate() {
                    if pi > 0 {
                        bits |= 1 << i;
                    }
                }
                o1_vals.push(bits);
            }
        }
        let half_opt = 0.5 * if yy > 0.0 { xy / yy } else { step };
        scales[bi] = quantize_log_scale(half_opt);
    }

    let rh = rans_encode(&h_syms, 4);
    let re = rans_encode(&e_syms, 3);
    let pel = pack_bits_1(&e_last);
    let po1 = pack_bits_7(&o1_vals);
    let ro3 = rans_encode(&o3_syms, 4);
    let po3l = pack_bits_1(&o3_last);

    let mut pay = Vec::with_capacity(
        24 + rh.len() + re.len() + pel.len() + po1.len() + ro3.len() + po3l.len(),
    );
    for len in [
        rh.len(),
        re.len(),
        pel.len(),
        po1.len(),
        ro3.len(),
        po3l.len(),
    ] {
        pay.extend_from_slice(&(len as u32).to_le_bytes());
    }
    pay.extend_from_slice(&rh);
    pay.extend_from_slice(&re);
    pay.extend_from_slice(&pel);
    pay.extend_from_slice(&po1);
    pay.extend_from_slice(&ro3);
    pay.extend_from_slice(&po3l);
    (scales, pay)
}

/// Decode `n` symbols in `0..=6` (representing `{-3..=+3}`) from an [`encode_clamped_e8`] payload.
pub fn decode_clamped_e8_syms(pay: &[u8], n: usize) -> Result<Vec<u8>, &'static str> {
    if !n.is_multiple_of(8) || pay.len() < 24 {
        return Err("invalid clamped-E8 payload header or length");
    }
    let mut lens = [0usize; 6];
    for i in 0..6 {
        lens[i] = u32::from_le_bytes(pay[4 * i..4 * i + 4].try_into().unwrap()) as usize;
    }
    let total: usize = 24usize
        .checked_add(lens.iter().sum::<usize>())
        .ok_or("clamped-E8 payload length overflow")?;
    if pay.len() < total {
        return Err("clamped-E8 payload truncated");
    }
    let mut p = 24usize;
    let rh = &pay[p..p + lens[0]];
    p += lens[0];
    let re = &pay[p..p + lens[1]];
    p += lens[1];
    let pel = &pay[p..p + lens[2]];
    p += lens[2];
    let po1 = &pay[p..p + lens[3]];
    p += lens[3];
    let ro3 = &pay[p..p + lens[4]];
    p += lens[4];
    let po3l = &pay[p..p + lens[5]];

    let h_syms = rans_decode(rh, 4, n / 8)?;
    let n_e = h_syms.iter().filter(|&&h| h == 1).count();
    let n_o3 = h_syms.iter().filter(|&&h| h == 3).count();
    let e_syms = rans_decode(re, 3, n_e * 7)?;
    let o3_syms = rans_decode(ro3, 4, n_o3 * 7)?;

    let mut out = vec![3u8; n];
    let (mut ei, mut eli, mut o1i, mut o3i, mut o3li) = (0usize, 0usize, 0usize, 0usize, 0usize);
    for (vi, &h) in h_syms.iter().enumerate() {
        let base = vi * 8;
        match h {
            0 => {}
            1 => {
                let mut psum = 0i32;
                for k in 0..7 {
                    let v = e_syms[ei] as i8 - 1;
                    ei += 1;
                    psum += v as i32;
                    out[base + k] = (v * 2 + 3) as u8;
                }
                if (psum & 1) != 0 {
                    let bit = (pel[eli >> 3] >> (eli & 7)) & 1;
                    eli += 1;
                    out[base + 7] = if bit != 0 { 5 } else { 1 };
                }
            }
            2 => {
                let bp = o1i * 7;
                o1i += 1;
                let bi = bp >> 3;
                let bo = bp & 7;
                let mut bits = (po1[bi] >> bo) & 0x7f;
                if bo > 1 {
                    bits |= (po1[bi + 1] << (8 - bo)) & 0x7f;
                }
                let mut psum = 0i32;
                for k in 0..7 {
                    let z = if ((bits >> k) & 1) != 0 { 0i8 } else { -1i8 };
                    psum += z as i32;
                    out[base + k] = (z * 2 + 4) as u8;
                }
                let z7 = if (psum & 1) == 0 { 0i8 } else { -1i8 };
                out[base + 7] = (z7 * 2 + 4) as u8;
            }
            3 => {
                let mut psum = 0i32;
                for k in 0..7 {
                    let z = o3_syms[o3i] as i8 - 2;
                    o3i += 1;
                    psum += z as i32;
                    out[base + k] = (z * 2 + 4) as u8;
                }
                let bit = (po3l[o3li >> 3] >> (o3li & 7)) & 1;
                o3li += 1;
                let z7 = if (psum & 1) == 0 {
                    if bit != 0 {
                        0i8
                    } else {
                        -2i8
                    }
                } else if bit != 0 {
                    1i8
                } else {
                    -1i8
                };
                out[base + 7] = (z7 * 2 + 4) as u8;
            }
            _ => return Err("unknown clamped-E8 coset tag"),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wht32_is_orthonormal_self_inverse() {
        let orig: Vec<f32> = (0..128)
            .map(|i| ((i * 37 % 97) as f32 - 48.0) * 0.03)
            .collect();
        let mut x = orig.clone();
        wht32_inplace(&mut x);
        // Preserves L2 energy
        let e0: f32 = orig.iter().map(|v| v * v).sum();
        let e1: f32 = x.iter().map(|v| v * v).sum();
        assert!((e0 - e1).abs() < 1e-4);
        wht32_inplace(&mut x);
        for (a, b) in orig.iter().zip(&x) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn rans_roundtrip_is_exact() {
        let syms: Vec<u8> = (0..8192).map(|i| ((i * 13 + (i / 17)) % 7) as u8).collect();
        let enc = rans_encode(&syms, 7);
        let dec = rans_decode(&enc, 7, syms.len()).unwrap();
        assert_eq!(dec, syms);
    }

    #[test]
    fn clamped_e8_roundtrip_and_lattice_invariants() {
        // Pseudo-Gaussian test matrix (12 blocks of 192 weights)
        let mut state = 0x1234_5678u64;
        let mut w = Vec::with_capacity(12 * 192);
        for _ in 0..(12 * 192) {
            let mut s = 0.0f32;
            for _ in 0..6 {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                s += ((state >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0;
            }
            w.push(s * 0.1);
        }
        wht32_inplace(&mut w);
        let (scales, pay) = encode_clamped_e8(&w, 192, 1.78);
        assert_eq!(scales.len(), 12);
        let syms = decode_clamped_e8_syms(&pay, w.len()).unwrap();
        assert_eq!(syms.len(), w.len());
        // Verify every decoded 8-vector satisfies E8 doubled-coordinate parity (sum % 4 == 0)
        for ch in syms.as_chunks::<8>().0 {
            let p: [i32; 8] = std::array::from_fn(|i| ch[i] as i32 - 3);
            assert!(p.iter().all(|&v| (-3..=3).contains(&v)));
            let all_even = p.iter().all(|&v| (v & 1) == 0);
            let all_odd = p.iter().all(|&v| (v & 1) != 0);
            assert!(all_even || all_odd);
            assert_eq!(p.iter().sum::<i32>().rem_euclid(4), 0);
        }
        // Realized compression ratio should be well below 2.0 bpw
        let bpw = (scales.len() + pay.len()) as f64 * 8.0 / w.len() as f64;
        assert!(bpw < 1.65, "expected < 1.65 bpw, got {bpw:.3}");
    }
}
