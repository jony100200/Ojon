//! FITQ-compatible one-sided LDLQ (OBS / GPTQ) calibration for Ojon's ConvRot W4A8/W6A8 layout.
//!
//! Operates directly in rotated ConvRot-256 weight space (`W_rot = W * R`, `X_rot = X * R`)
//! and emits the exact existing Comfy-Kitchen / Rupokar packed format (`packed` I8 +
//! `F8_E4M3` `s_rel` + `f32` `s_channel`) without requiring any new engine storage format.
//!
//! Math:
//! - `H = (1/N) X_rot^T X_rot`, symmetrized, dead inputs (`diag <= 0`) zeroed, damped by
//!   `damp * mean(diag(H_live))`. Non-PD Hessians are a hard error (no silent damping retries).
//! - Single-pass FP64 reverse Cholesky: `U = J * inv(chol(J H J)) * J`, giving upper triangular
//!   `U` with `U^T U = H^-1`.
//! - Column-wise OBS feedback with group-just-in-time scale fitting (`GROUP = 16`):
//!   `e_j = (w_j - q_j) / U_{j,j}`, `w_k -= e_j * U_{j,k}` for `k > j`.

use super::convert::glob;
use super::hadamard::rotate_group;
use super::int8_source::Int8Source;
use super::levels::{grid_levels, nearest, uniform6};
use super::numeric::{decode, e4m3_to_f32, f32_to_e4m3};
use super::output_calibration::Trace;
use super::pack::{pack_row, unpack_row};
use super::quantize::{quantize_row_mode, rotate_row, Bits, RotDtype, CONVROT, GROUP};
use super::{codebook, stream};
use crate::models::weight_patch::{read_safetensors_header, sha256_file, TensorLoc};
use serde_json::{json, Value};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

const E4M3_MAX_FINITE: u8 = 0x7E;
const ALS_ITERS: usize = 2;

/// Prepared FP64 inverse-Cholesky factor `U` (`U^T U = H^-1`, upper triangular) and dead mask.
#[derive(Clone, Debug)]
pub struct PreparedHessian {
    pub dim: usize,
    pub dead: Vec<bool>,
    pub dead_count: usize,
    /// Row-major `dim x dim` upper triangular `U` in FP64 (`u[r * dim + c] = 0` for `c < r`).
    pub u_upper: Vec<f64>,
}

/// Accumulate rotated input activations `X` (`[n_samples, dim]`) into symmetric `H = (1/N) X_rot^T X_rot`.
/// Each row is rotated in 256-column ConvRot blocks so `H` lives in the exact same rotated basis as `W_rot`.
pub fn accumulate_rotated_hessian(samples: &[&[f32]], dim: usize) -> Result<Vec<f64>, String> {
    if samples.is_empty() || dim == 0 || !dim.is_multiple_of(CONVROT) {
        return Err(format!(
            "invalid calibration geometry: samples={}, dim={} (must be non-empty and multiple of {CONVROT})",
            samples.len(),
            dim
        ));
    }
    let mut h = vec![0.0f64; dim * dim];
    let mut rot = vec![0.0f32; dim];
    let mut scratch = vec![0.0f32; CONVROT];
    let inv_n = 1.0 / (samples.len() as f64);
    for (idx, s) in samples.iter().enumerate() {
        if s.len() != dim {
            return Err(format!("sample {idx} length {} != expected {dim}", s.len()));
        }
        if s.iter().any(|v| !v.is_finite()) {
            return Err(format!("sample {idx} contains non-finite activation"));
        }
        rot.copy_from_slice(s);
        for g in rot.chunks_mut(CONVROT) {
            rotate_group(g, &mut scratch);
        }
        for r in 0..dim {
            let xr = f64::from(rot[r]) * inv_n;
            if xr == 0.0 {
                continue;
            }
            let row = &mut h[r * dim..];
            for c in r..dim {
                row[c] += xr * f64::from(rot[c]);
            }
        }
    }
    for r in 0..dim {
        for c in (r + 1)..dim {
            let v = h[r * dim + c];
            h[c * dim + r] = v;
        }
    }
    Ok(h)
}

/// Accumulate block-diagonal `256x256` rotated Hessians (`dim / 256` independent ConvRot blocks).
/// Fast and memory-lean for wide DiT layers (`dim = 5376..14336`) while capturing 100% of
/// intra-ConvRot-block correlations.
pub fn accumulate_rotated_block_hessians(samples: &[&[f32]], dim: usize) -> Result<Vec<Vec<f64>>, String> {
    if samples.is_empty() || dim == 0 || !dim.is_multiple_of(CONVROT) {
        return Err(format!(
            "invalid calibration geometry: samples={}, dim={} (must be non-empty and multiple of {CONVROT})",
            samples.len(),
            dim
        ));
    }
    let n_blocks = dim / CONVROT;
    let mut hs = vec![vec![0.0f64; CONVROT * CONVROT]; n_blocks];
    let mut block = vec![0.0f32; CONVROT];
    let mut scratch = vec![0.0f32; CONVROT];
    let inv_n = 1.0 / (samples.len() as f64);
    for (idx, s) in samples.iter().enumerate() {
        if s.len() != dim {
            return Err(format!("sample {idx} length {} != expected {dim}", s.len()));
        }
        if s.iter().any(|v| !v.is_finite()) {
            return Err(format!("sample {idx} contains non-finite activation"));
        }
        for (b, chunk) in s.as_chunks::<CONVROT>().0.iter().enumerate() {
            block.copy_from_slice(chunk);
            rotate_group(&mut block, &mut scratch);
            let hb = &mut hs[b];
            for r in 0..CONVROT {
                let xr = f64::from(block[r]) * inv_n;
                if xr == 0.0 {
                    continue;
                }
                let row = &mut hb[r * CONVROT..];
                for c in r..CONVROT {
                    row[c] += xr * f64::from(block[c]);
                }
            }
        }
    }
    for hb in &mut hs {
        for r in 0..CONVROT {
            for c in (r + 1)..CONVROT {
                hb[c * CONVROT + r] = hb[r * CONVROT + c];
            }
        }
    }
    Ok(hs)
}

/// Prepare damped Hessian and compute exact FP64 reverse-Cholesky upper factor `U` (`U^T U = H^-1`).
/// Hard-fails on NaN/Inf or non-positive-definite Hessian (no silent damping retries).
pub fn prepare_ldlq(h_in: &[f64], dim: usize, damp: f64) -> Result<PreparedHessian, String> {
    if dim == 0 || h_in.len() != dim * dim {
        return Err(format!("Hessian shape mismatch: len={} for dim={dim}", h_in.len()));
    }
    if !damp.is_finite() || damp < 0.0 {
        return Err(format!("invalid LDLQ damping `{damp}` (must be finite and >= 0)"));
    }
    if h_in.iter().any(|v| !v.is_finite()) {
        return Err("prepare_ldlq: input Hessian contains NaN or Inf".into());
    }
    let mut h = vec![0.0f64; dim * dim];
    for r in 0..dim {
        for c in r..dim {
            let v = 0.5 * (h_in[r * dim + c] + h_in[c * dim + r]);
            h[r * dim + c] = v;
            h[c * dim + r] = v;
        }
    }
    let mut dead = vec![false; dim];
    let mut live_sum = 0.0f64;
    let mut live_count = 0usize;
    for i in 0..dim {
        let d = h[i * dim + i];
        if d <= 0.0 {
            dead[i] = true;
        } else {
            live_sum += d;
            live_count += 1;
        }
    }
    let dead_count = dim - live_count;
    if dead_count > 0 {
        for i in 0..dim {
            if dead[i] {
                for j in 0..dim {
                    h[i * dim + j] = 0.0;
                    h[j * dim + i] = 0.0;
                }
            }
        }
    }
    let mean_live = if live_count > 0 { live_sum / live_count as f64 } else { 1.0 };
    let add_diag = damp * mean_live;
    for i in 0..dim {
        if dead[i] {
            h[i * dim + i] = 1.0;
        } else {
            h[i * dim + i] += add_diag;
        }
    }
    let u_upper = hinv_onepass_fp64(&h, dim)?;
    Ok(PreparedHessian { dim, dead, dead_count, u_upper })
}

/// Single-pass reverse Cholesky + triangular solve in FP64: `U = J * inv(chol(J H J)) * J`.
/// Matches `fitq/convert/rounding.py:_hinv_onepass_fp64` with ~1e-13 relative error.
fn hinv_onepass_fp64(h: &[f64], n: usize) -> Result<Vec<f64>, String> {
    // 1. Reverse H: H_rev[i, j] = H[n-1-i, n-1-j], then compute lower Cholesky L_rev in-place.
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        let ri = n - 1 - i;
        for j in 0..=i {
            let rj = n - 1 - j;
            let mut sum = h[ri * n + rj];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return Err(format!(
                        "Hessian is not positive definite after stated damping (failed at reverse pivot {i}, value={sum})"
                    ));
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }

    // 2. Invert lower triangular L_rev -> U_rev (also lower triangular): L_rev * U_rev = I.
    let mut u_rev = vec![0.0f64; n * n];
    for j in 0..n {
        let diag_inv = 1.0 / l[j * n + j];
        u_rev[j * n + j] = diag_inv;
        for i in (j + 1)..n {
            let mut sum = 0.0f64;
            for k in j..i {
                sum += l[i * n + k] * u_rev[k * n + j];
            }
            u_rev[i * n + j] = -sum / l[i * n + i];
        }
    }

    // 3. Reverse rows & cols back: U[r, c] = U_rev[n-1-r, n-1-c] (upper triangular).
    let mut u = vec![0.0f64; n * n];
    for r in 0..n {
        let rr = n - 1 - r;
        for c in r..n {
            let rc = n - 1 - c;
            let val = u_rev[rr * n + rc];
            if !val.is_finite() {
                return Err(format!("hinv_onepass_fp64: non-finite U[{r},{c}]"));
            }
            u[r * n + c] = val;
        }
    }
    Ok(u)
}

fn als_group_local(gw: &[f32], table: &[f32], bits: Bits) -> f32 {
    let amax = gw.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let mut s = match bits {
        Bits::Six => (amax / 31.0).max(1e-8),
        Bits::Four => amax.max(1e-8),
    };
    let mut q = [0usize; GROUP];
    for _ in 0..=ALS_ITERS {
        for (i, &x) in gw.iter().enumerate() {
            q[i] = match bits {
                Bits::Six => ((x / s).round_ties_even().clamp(-31.0, 31.0) + 31.0) as usize,
                Bits::Four => nearest(table, x / s),
            };
        }
        let (mut num, mut den) = (0.0f32, 0.0f32);
        for (i, &x) in gw.iter().enumerate() {
            let l = table[q[i]];
            num += x * l;
            den += l * l;
        }
        s = (num / den.max(1e-8)).max(1e-8);
    }
    s
}

fn choose_group_s_rel(gw: &[f32], s_channel: f32, table: &[f32], bits: Bits, refine: bool, levels: &mut Vec<f32>) -> u8 {
    let s = als_group_local(gw, table, bits);
    let raw = f32_to_e4m3(s / s_channel).min(E4M3_MAX_FINITE);
    let (lo, hi) = if refine {
        (raw.saturating_sub(4), raw.saturating_add(4).min(E4M3_MAX_FINITE))
    } else if bits == Bits::Six {
        (raw.saturating_sub(1).max(1), (raw + 1).min(E4M3_MAX_FINITE))
    } else {
        return raw;
    };
    let mut best = raw;
    let mut best_err = f64::INFINITY;
    for c in lo..=hi {
        grid_levels(table, e4m3_to_f32(c), levels);
        let err: f64 = gw
            .iter()
            .map(|&x| {
                let idx = nearest(levels, x / s_channel);
                let d = f64::from(levels[idx] * s_channel) - f64::from(x);
                d * d
            })
            .sum();
        if err < best_err {
            best_err = err;
            best = c;
        }
    }
    best
}

/// Quantize one already-rotated row using FITQ LDLQ error feedback into the exact Ojon ConvRot layout.
/// `blocks` may be a single full-dim `PreparedHessian` or `dim / CONVROT` per-256-block `PreparedHessian`s.
/// Returns `(s_channel, decoded_rotated_row)`.
pub fn quantize_row_ldlq(
    w_rot: &[f32],
    blocks: &[PreparedHessian],
    table: &[f32],
    bits: Bits,
    refine: bool,
    packed: &mut [u8],
    s_rel: &mut [u8],
) -> Result<(f32, Vec<f32>), String> {
    let dim = w_rot.len();
    let total_dim: usize = blocks.iter().map(|b| b.dim).sum();
    if total_dim != dim || !dim.is_multiple_of(GROUP) {
        return Err(format!("LDLQ block dims sum to {total_dim} != row len {dim}"));
    }
    if blocks.iter().any(|b| b.dim % GROUP != 0) {
        return Err("each LDLQ Hessian block dimension must be a multiple of 16".into());
    }

    // Work copy in f64 for exact OBS error accumulation; zero dead columns up front.
    let mut work: Vec<f64> = w_rot.iter().map(|&v| f64::from(v)).collect();
    let mut offset_col = 0usize;
    for blk in blocks {
        for (i, &is_dead) in blk.dead.iter().enumerate() {
            if is_dead {
                work[offset_col + i] = 0.0;
            }
        }
        offset_col += blk.dim;
    }

    // Compute row s_channel matching Ojon's dynamic range (with 2% safety margin for OBS drift).
    let mut max_abs = 0.0f64;
    for &v in &work {
        max_abs = max_abs.max(v.abs());
    }
    let s_channel = ((max_abs * 1.02) as f32 / 127.0).max(1e-8);

    let mut codes = vec![0u8; dim];
    let mut decoded = vec![0.0f32; dim];
    let mut levels = Vec::with_capacity(table.len());
    let code_offset = if bits == Bits::Six { 1usize } else { 0usize };

    let mut base_col = 0usize;
    for blk in blocks {
        let n = blk.dim;
        let groups = n / GROUP;
        for g in 0..groups {
            let g_start = g * GROUP;
            let abs_start = base_col + g_start;
            let mut gw_f32 = [0.0f32; GROUP];
            for i in 0..GROUP {
                gw_f32[i] = work[abs_start + i] as f32;
            }
            let chosen = choose_group_s_rel(&gw_f32, s_channel, table, bits, refine, &mut levels);
            s_rel[abs_start / GROUP] = chosen;
            grid_levels(table, e4m3_to_f32(chosen), &mut levels);

            for i in 0..GROUP {
                let local_j = g_start + i;
                let abs_j = base_col + local_j;
                let wj = work[abs_j];
                let idx = nearest(&levels, (wj as f32) / s_channel);
                codes[abs_j] = (idx + code_offset) as u8;
                let qj = f64::from(levels[idx] * s_channel);
                decoded[abs_j] = qj as f32;

                // Exact OBS error feedback across remaining columns in this Hessian block.
                let u_jj = blk.u_upper[local_j * n + local_j];
                let err_scaled = (wj - qj) / u_jj;
                let u_row = &blk.u_upper[local_j * n..];
                for local_k in (local_j + 1)..n {
                    work[base_col + local_k] -= err_scaled * u_row[local_k];
                }
            }
        }
        base_col += n;
    }

    pack_row(&codes, bits, packed);
    Ok((s_channel, decoded))
}

fn decode_row_from_packed(
    packed: &[u8],
    s_rel: &[u8],
    s_channel: f32,
    table: &[f32],
    bits: Bits,
    dim: usize,
) -> Vec<f32> {
    let codes = unpack_row(packed, dim, bits);
    let mut levels = Vec::with_capacity(table.len());
    let off = if bits == Bits::Six { 1 } else { 0 };
    codes
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            grid_levels(table, e4m3_to_f32(s_rel[i / GROUP]), &mut levels);
            levels[c as usize - off] * s_channel
        })
        .collect()
}

/// Prepared GPTAQ/LDLQ calibration state per 256-column ConvRot block.
#[derive(Clone, Debug)]
pub struct PreparedGptaq {
    pub dim: usize,
    pub blocks: Vec<PreparedHessian>,
    /// Per-256-block `[256 * 256]` row-major right-multiply shift `S_b = alpha * C_b * H_hat_b^-1`.
    /// Empty when `clean_samples` is absent or `alpha == 0.0` (standard LDLQ).
    pub shifts: Vec<Vec<f64>>,
    pub dead_total: usize,
}

/// Accumulate block-diagonal `256x256` asymmetric cross-error `C_b = (1/N) (X_clean - X_hat)^T X_hat`
/// in rotated ConvRot-256 space.
pub fn accumulate_rotated_gptaq_cross_blocks(
    clean_samples: &[&[f32]],
    quant_samples: &[&[f32]],
    dim: usize,
) -> Result<Vec<Vec<f64>>, String> {
    if clean_samples.len() != quant_samples.len()
        || quant_samples.is_empty()
        || dim == 0
        || !dim.is_multiple_of(CONVROT)
    {
        return Err(format!(
            "invalid GPTAQ cross geometry: clean={}, quant={}, dim={dim}",
            clean_samples.len(),
            quant_samples.len()
        ));
    }
    let n_blocks = dim / CONVROT;
    let mut cs = vec![vec![0.0f64; CONVROT * CONVROT]; n_blocks];
    let mut c_blk = vec![0.0f32; CONVROT];
    let mut q_blk = vec![0.0f32; CONVROT];
    let mut scratch = vec![0.0f32; CONVROT];
    let inv_n = 1.0 / (quant_samples.len() as f64);
    for (idx, (xc, xq)) in clean_samples.iter().zip(quant_samples.iter()).enumerate() {
        if xc.len() != dim || xq.len() != dim {
            return Err(format!(
                "GPTAQ sample {idx} length mismatch: clean={}, quant={}, expected={dim}",
                xc.len(),
                xq.len()
            ));
        }
        if xc.iter().any(|v| !v.is_finite()) || xq.iter().any(|v| !v.is_finite()) {
            return Err(format!("GPTAQ sample {idx} contains non-finite activation"));
        }
        for (b, (cc, qq)) in xc
            .as_chunks::<CONVROT>().0.iter()
            .zip(xq.as_chunks::<CONVROT>().0.iter())
            .enumerate()
        {
            c_blk.copy_from_slice(cc);
            q_blk.copy_from_slice(qq);
            rotate_group(&mut c_blk, &mut scratch);
            rotate_group(&mut q_blk, &mut scratch);
            let cb = &mut cs[b];
            for r in 0..CONVROT {
                let diff = (f64::from(c_blk[r]) - f64::from(q_blk[r])) * inv_n;
                if diff == 0.0 {
                    continue;
                }
                let row = &mut cb[r * CONVROT..];
                for c in 0..CONVROT {
                    row[c] += diff * f64::from(q_blk[c]);
                }
            }
        }
    }
    Ok(cs)
}

/// Prepare block-diagonal FP64 inverse-Cholesky factors and optional GPTAQ target shifts.
pub fn prepare_gptaq_blocks(
    clean_samples: Option<&[&[f32]]>,
    quant_samples: &[&[f32]],
    dim: usize,
    damp: f64,
    alpha: f64,
) -> Result<PreparedGptaq, String> {
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(format!("invalid gptaq alpha `{alpha}` (expected [0, 1])"));
    }
    let h_blocks = accumulate_rotated_block_hessians(quant_samples, dim)?;
    let mut blocks = Vec::with_capacity(h_blocks.len());
    let mut dead_total = 0usize;
    for hb in &h_blocks {
        let p = prepare_ldlq(hb, CONVROT, damp)?;
        dead_total += p.dead_count;
        blocks.push(p);
    }
    let mut shifts = Vec::new();
    if let Some(clean) = clean_samples {
        if alpha > 0.0 {
            let c_blocks = accumulate_rotated_gptaq_cross_blocks(clean, quant_samples, dim)?;
            shifts.reserve(blocks.len());
            let mut h_inv = vec![0.0f64; CONVROT * CONVROT];
            for (prep, cb) in blocks.iter().zip(&c_blocks) {
                // U^T * U == (H_damped)^-1 because U is upper-triangular.
                h_inv.fill(0.0);
                for k in 0..CONVROT {
                    let u_row = &prep.u_upper[k * CONVROT..];
                    for i in k..CONVROT {
                        let u_ki = u_row[i];
                        if u_ki == 0.0 {
                            continue;
                        }
                        let inv_row = &mut h_inv[i * CONVROT..];
                        for j in k..CONVROT {
                            inv_row[j] += u_ki * u_row[j];
                        }
                    }
                }
                let mut sb = vec![0.0f64; CONVROT * CONVROT];
                for r in 0..CONVROT {
                    for m in 0..CONVROT {
                        if prep.dead[m] {
                            continue;
                        }
                        let crm = cb[r * CONVROT + m] * alpha;
                        if crm == 0.0 {
                            continue;
                        }
                        let inv_row = &h_inv[m * CONVROT..];
                        let s_row = &mut sb[r * CONVROT..];
                        for c in 0..CONVROT {
                            s_row[c] += crm * inv_row[c];
                        }
                    }
                }
                if sb.iter().any(|v| !v.is_finite()) {
                    return Err("prepare_gptaq_blocks produced non-finite shift matrix".into());
                }
                shifts.push(sb);
            }
        }
    }
    Ok(PreparedGptaq {
        dim,
        blocks,
        shifts,
        dead_total,
    })
}

/// Apply optional per-block GPTAQ target shift `w* = w + delta` with optional per-row relative cap.
pub fn apply_gptaq_row_shift(
    w_rot: &[f32],
    shifts: &[Vec<f64>],
    max_rel_shift: Option<f64>,
    out: &mut [f32],
) -> Result<(), String> {
    if out.len() != w_rot.len() {
        return Err("GPTAQ shift output buffer length mismatch".into());
    }
    if shifts.is_empty() {
        out.copy_from_slice(w_rot);
        return Ok(());
    }
    if shifts.len() * CONVROT != w_rot.len() {
        return Err("GPTAQ shift block count mismatch".into());
    }
    let mut delta = vec![0.0f64; w_rot.len()];
    for (b, sb) in shifts.iter().enumerate() {
        let off = b * CONVROT;
        for r in 0..CONVROT {
            let wr = f64::from(w_rot[off + r]);
            if wr == 0.0 {
                continue;
            }
            let s_row = &sb[r * CONVROT..];
            for c in 0..CONVROT {
                delta[off + c] += wr * s_row[c];
            }
        }
    }
    let mut scale = 1.0f64;
    if let Some(cap) = max_rel_shift {
        if !cap.is_finite() || cap <= 0.0 {
            return Err(format!("invalid gptaq_max_rel_shift `{cap}`"));
        }
        let w_norm = w_rot.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
        let d_norm = delta.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if d_norm > cap * w_norm && d_norm > 1e-12 {
            scale = (cap * w_norm) / d_norm;
        }
    }
    for ((&w, &d), o) in w_rot.iter().zip(&delta).zip(out.iter_mut()) {
        let val = (f64::from(w) + d * scale) as f32;
        if !val.is_finite() {
            return Err("GPTAQ row shift produced non-finite value".into());
        }
        *o = val;
    }
    Ok(())
}

/// Compare RTN, Ojon refined-ALS, and FITQ block-256 LDLQ at identical ConvRot W4A8/W6A8 layout
/// on real checkpoint layers using an authenticated `ojon.linear_activation_trace.v1` file.
pub fn compare_checkpoint_ldlq(
    source: &Path,
    trace: &Trace,
    bits: Bits,
    damp: f64,
    max_rows: usize,
) -> io::Result<Value> {
    compare_checkpoint_gptaq(source, trace, None, bits, damp, 1.0, None, max_rows, true)
}

pub(super) fn validate_trace_source(
    source: &Path,
    trace: &Trace,
    strict_hash: bool,
) -> io::Result<(String, bool)> {
    let inv = |s: String| io::Error::new(io::ErrorKind::InvalidInput, s);
    if trace.schema != "ojon.linear_activation_trace.v1" || trace.layers.is_empty() {
        return Err(inv("invalid trace schema or empty layers".into()));
    }
    let hash = sha256_file(source)?;
    let matched = hash.eq_ignore_ascii_case(&trace.source_sha256);
    if strict_hash && !matched {
        return Err(inv(format!(
            "activation trace source SHA256 mismatch: expected {}, got {hash}",
            trace.source_sha256
        )));
    }
    Ok((hash, matched))
}

fn read_strided_rotated_rows(
    src: &mut File,
    name: &str,
    t: &TensorLoc,
    catalog: &BTreeMap<String, TensorLoc>,
    max_rows: usize,
) -> io::Result<(usize, usize, String, Vec<Vec<f32>>)> {
    let inv = |s: String| io::Error::new(io::ErrorKind::InvalidInput, s);
    let n = t.shape[0];
    let want = if max_rows == 0 { n } else { n.min(max_rows) };
    let indices: Vec<usize> = if want >= n {
        (0..n).collect()
    } else if want == 1 {
        vec![0]
    } else {
        (0..want)
            .map(|i| (i * (n - 1)) / (want - 1))
            .collect()
    };
    let mut scratch = vec![0.0f32; CONVROT];
    let mut out = Vec::with_capacity(indices.len());
    if t.dtype == "I8" {
        let spec = Int8Source::inspect(src, name, t, catalog)?;
        if !spec.compatible_rotation() {
            return Err(inv(format!("{name}: packed source is not ConvRot-256 rotated")));
        }
        let dim = spec.logical_cols();
        if dim == 0 || dim % CONVROT != 0 {
            return Err(inv(format!("{name}: logical width {dim} must be a multiple of {CONVROT}")));
        }
        let mut reader = spec.rows(src, t)?;
        let mut buf = vec![0.0f32; dim];
        for r in indices {
            reader.read(r, 1, &mut buf)?;
            out.push(buf.clone());
        }
        Ok((n, dim, spec.source_label().to_string(), out))
    } else {
        if t.shape.len() != 2 || t.shape[1] == 0 || !t.shape[1].is_multiple_of(CONVROT) {
            return Err(inv(format!(
                "{name}: expected 2D weight with in_dim multiple of {CONVROT}, got {:?}",
                t.shape
            )));
        }
        let dim = t.shape[1];
        let rot = match t.dtype.as_str() {
            "BF16" => RotDtype::Bf16,
            "F16" => RotDtype::F16,
            "F32" => RotDtype::F32,
            other => return Err(inv(format!("{name}: unsupported source dtype `{other}`"))),
        };
        let rbytes = stream::row_bytes(t)?;
        let mut raw_row = vec![0u8; rbytes];
        let elem_w = rbytes / dim;
        for r in indices {
            src.seek(SeekFrom::Start(t.offset + r as u64 * rbytes as u64))?;
            src.read_exact(&mut raw_row)?;
            let mut w_rot = Vec::with_capacity(dim);
            for c in 0..dim {
                let v = decode(&t.dtype, &raw_row[c * elem_w..(c + 1) * elem_w]);
                if !v.is_finite() {
                    return Err(inv(format!("{name}: non-finite source weight at row {r}")));
                }
                w_rot.push(v);
            }
            rotate_row(&mut w_rot, rot, &mut scratch);
            out.push(w_rot);
        }
        Ok((n, dim, t.dtype.clone(), out))
    }
}

/// Compare RTN, Ojon refined-ALS, FITQ LDLQ, and optional GPTAQ (paired `clean_trace`)
/// across all traced layers of floating, `int8_tensorwise`, or packed `w6a8_int8` checkpoints.
#[allow(clippy::too_many_arguments)]
pub fn compare_checkpoint_gptaq(
    source: &Path,
    trace: &Trace,
    clean_trace: Option<&Trace>,
    bits: Bits,
    damp: f64,
    gptaq_alpha: f64,
    gptaq_max_rel_shift: Option<f64>,
    max_rows: usize,
    strict_hash: bool,
) -> io::Result<Value> {
    let inv = |s: String| io::Error::new(io::ErrorKind::InvalidInput, s);
    let (hash, hash_matched) = validate_trace_source(source, trace, strict_hash)?;
    if let Some(ct) = clean_trace {
        let (_, cmatch) = validate_trace_source(source, ct, strict_hash)?;
        if strict_hash && !cmatch {
            return Err(inv("clean trace SHA256 mismatch".into()));
        }
    }
    let catalog = read_safetensors_header(source)?;
    let mut src = File::open(source)?;
    let mut layer_reports = BTreeMap::new();
    let (mut agg_ref, mut agg_rtn, mut agg_ref_als, mut agg_ldlq, mut agg_gptaq) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let t_total = Instant::now();

    for (name, layer) in &trace.layers {
        let t = catalog
            .get(name)
            .ok_or_else(|| inv(format!("trace tensor `{name}` missing from checkpoint")))?;
        let t_layer = Instant::now();
        let (_total_n, dim, src_fmt, rot_rows) =
            read_strided_rotated_rows(&mut src, name, t, &catalog, max_rows)?;

        let quant_refs: Vec<&[f32]> = layer.samples.iter().map(|s| s.input.as_slice()).collect();
        let clean_layer = clean_trace.and_then(|ct| ct.layers.get(name));
        let clean_refs: Option<Vec<&[f32]>> =
            clean_layer.map(|l| l.samples.iter().map(|s| s.input.as_slice()).collect());
        let prep_ldlq_only = prepare_gptaq_blocks(None, &quant_refs, dim, damp, 0.0).map_err(inv)?;
        let prep_gptaq = if let Some(ref cr) = clean_refs {
            Some(
                prepare_gptaq_blocks(Some(cr.as_slice()), &quant_refs, dim, damp, gptaq_alpha)
                    .map_err(inv)?,
            )
        } else {
            None
        };

        let table: Vec<f32> = match bits {
            Bits::Four => {
                let mut norm = Vec::with_capacity(rot_rows.len() * dim);
                for w_rot in &rot_rows {
                    for g in w_rot.chunks(GROUP) {
                        let amax = g.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-8);
                        norm.extend(g.iter().map(|v| v / amax));
                    }
                }
                codebook::choose(&norm).table
            }
            Bits::Six => uniform6(),
        };

        let mut rot_scratch = vec![0.0f32; CONVROT];
        let mut rot_quant: Vec<Vec<f32>> = layer.samples.iter().map(|s| s.input.clone()).collect();
        for s in &mut rot_quant {
            rotate_row(s, RotDtype::F32, &mut rot_scratch);
        }
        let rot_clean: Vec<Vec<f32>> = if let Some(cl) = clean_layer {
            let mut v: Vec<Vec<f32>> = cl.samples.iter().map(|s| s.input.clone()).collect();
            for s in &mut v {
                rotate_row(s, RotDtype::F32, &mut rot_scratch);
            }
            v
        } else {
            rot_quant.clone()
        };

        let packed_len = match bits {
            Bits::Four => dim / 2,
            Bits::Six => (dim * 3) / 4,
        };
        let mut p_buf = vec![0u8; packed_len];
        let mut s_buf = vec![0u8; dim / GROUP];
        let mut w_star = vec![0.0f32; dim];
        let (mut l_ref, mut l_rtn, mut l_als, mut l_ldlq, mut l_gptaq) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);

        for w_rot in &rot_rows {
            let sc_rtn = quantize_row_mode(w_rot, &table, bits, &mut p_buf, &mut s_buf, false);
            let q_rtn = decode_row_from_packed(&p_buf, &s_buf, sc_rtn, &table, bits, dim);

            let sc_als = quantize_row_mode(w_rot, &table, bits, &mut p_buf, &mut s_buf, true);
            let q_als = decode_row_from_packed(&p_buf, &s_buf, sc_als, &table, bits, dim);

            let (_sc_ldlq, q_ldlq) = quantize_row_ldlq(
                w_rot,
                &prep_ldlq_only.blocks,
                &table,
                bits,
                true,
                &mut p_buf,
                &mut s_buf,
            )
            .map_err(inv)?;

            let q_gptaq = if let Some(ref pg) = prep_gptaq {
                apply_gptaq_row_shift(w_rot, &pg.shifts, gptaq_max_rel_shift, &mut w_star)
                    .map_err(inv)?;
                let (_sc_g, qg) = quantize_row_ldlq(
                    &w_star,
                    &pg.blocks,
                    &table,
                    bits,
                    true,
                    &mut p_buf,
                    &mut s_buf,
                )
                .map_err(inv)?;
                qg
            } else {
                q_ldlq.clone()
            };

            for (xq, xc) in rot_quant.iter().zip(&rot_clean) {
                let (mut y_ref, mut y_rtn, mut y_als, mut y_ldlq, mut y_gptaq) =
                    (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
                for j in 0..dim {
                    let wv = f64::from(w_rot[j]);
                    let xqv = f64::from(xq[j]);
                    let xcv = f64::from(xc[j]);
                    y_ref += wv * xcv;
                    y_rtn += f64::from(q_rtn[j]) * xqv;
                    y_als += f64::from(q_als[j]) * xqv;
                    y_ldlq += f64::from(q_ldlq[j]) * xqv;
                    y_gptaq += f64::from(q_gptaq[j]) * xqv;
                }
                l_ref += y_ref * y_ref;
                l_rtn += (y_rtn - y_ref).powi(2);
                l_als += (y_als - y_ref).powi(2);
                l_ldlq += (y_ldlq - y_ref).powi(2);
                l_gptaq += (y_gptaq - y_ref).powi(2);
            }
        }

        let metric = |err_sq: f64| {
            let rel = if l_ref > 0.0 { (err_sq / l_ref).sqrt() } else { 0.0 };
            let sqnr = if err_sq > 0.0 && l_ref > 0.0 { 10.0 * (l_ref / err_sq).log10() } else { 99.0 };
            (rel, sqnr)
        };
        let (rel_rtn, sqnr_rtn) = metric(l_rtn);
        let (rel_als, sqnr_als) = metric(l_als);
        let (rel_ldlq, sqnr_ldlq) = metric(l_ldlq);
        let (rel_gptaq, sqnr_gptaq) = metric(l_gptaq);
        let gain_vs_rtn = if rel_rtn > 0.0 { (1.0 - rel_ldlq / rel_rtn) * 100.0 } else { 0.0 };
        let gain_vs_als = if rel_als > 0.0 { (1.0 - rel_ldlq / rel_als) * 100.0 } else { 0.0 };

        agg_ref += l_ref;
        agg_rtn += l_rtn;
        agg_ref_als += l_als;
        agg_ldlq += l_ldlq;
        agg_gptaq += l_gptaq;

        layer_reports.insert(
            name.clone(),
            json!({
                "shape": t.shape,
                "logical_shape": [_total_n, dim],
                "rows_evaluated": rot_rows.len(),
                "samples": layer.samples.len(),
                "source_dtype": t.dtype,
                "source_format": src_fmt,
                "dead_columns": prep_ldlq_only.dead_total,
                "rtn_rel_l2": rel_rtn,
                "rtn_sqnr_db": sqnr_rtn,
                "ojon_refined_als_rel_l2": rel_als,
                "ojon_refined_als_sqnr_db": sqnr_als,
                "fitq_ldlq_rel_l2": rel_ldlq,
                "fitq_ldlq_sqnr_db": sqnr_ldlq,
                "fitq_gptaq_rel_l2": if prep_gptaq.is_some() { Some(rel_gptaq) } else { None },
                "fitq_gptaq_sqnr_db": if prep_gptaq.is_some() { Some(sqnr_gptaq) } else { None },
                "ldlq_error_reduction_vs_rtn_pct": gain_vs_rtn,
                "ldlq_error_reduction_vs_refined_pct": gain_vs_als,
                "elapsed_ms": t_layer.elapsed().as_millis(),
            }),
        );
    }

    let agg_rel = |e: f64| if agg_ref > 0.0 { (e / agg_ref).sqrt() } else { 0.0 };
    let agg_sqnr = |e: f64| if e > 0.0 && agg_ref > 0.0 { 10.0 * (agg_ref / e).log10() } else { 99.0 };
    let r_rtn = agg_rel(agg_rtn);
    let r_als = agg_rel(agg_ref_als);
    let r_ldlq = agg_rel(agg_ldlq);
    let r_gptaq = agg_rel(agg_gptaq);

    Ok(json!({
        "schema": "ojon.fitq_ldlq_compare.v1",
        "source": source,
        "source_sha256": hash,
        "trace_source_sha256": trace.source_sha256,
        "trace_source_hash_matched": hash_matched,
        "trace_provenance": trace.provenance,
        "clean_trace_provenance": clean_trace.map(|c| c.provenance.as_str()),
        "bits": bits.count(),
        "damp": damp,
        "gptaq_alpha": if clean_trace.is_some() { Some(gptaq_alpha) } else { None },
        "hessian_mode": "convrot256_block_fp64_reverse_cholesky",
        "compatible_layout": if bits == Bits::Four { "comfy_kitchen_w4a8_convrot" } else { "comfy_kitchen_w6a8_convrot" },
        "aggregate": {
            "rtn_rel_l2": r_rtn,
            "rtn_sqnr_db": agg_sqnr(agg_rtn),
            "ojon_refined_als_rel_l2": r_als,
            "ojon_refined_als_sqnr_db": agg_sqnr(agg_ref_als),
            "fitq_ldlq_rel_l2": r_ldlq,
            "fitq_ldlq_sqnr_db": agg_sqnr(agg_ldlq),
            "fitq_gptaq_rel_l2": if clean_trace.is_some() { Some(r_gptaq) } else { None },
            "fitq_gptaq_sqnr_db": if clean_trace.is_some() { Some(agg_sqnr(agg_gptaq)) } else { None },
            "ldlq_error_reduction_vs_rtn_pct": if r_rtn > 0.0 { (1.0 - r_ldlq / r_rtn) * 100.0 } else { 0.0 },
            "ldlq_error_reduction_vs_refined_pct": if r_als > 0.0 { (1.0 - r_ldlq / r_als) * 100.0 } else { 0.0 },
            "gptaq_error_reduction_vs_ldlq_pct": if clean_trace.is_some() && r_ldlq > 0.0 { Some((1.0 - r_gptaq / r_ldlq) * 100.0) } else { None },
            "elapsed_ms": t_total.elapsed().as_millis(),
        },
        "layers": layer_reports,
    }))
}

#[derive(Clone, Copy, Debug)]
pub enum AllocationBudget {
    TargetBpw(f64),
    TargetBytes(u64),
    MaxRelL2(f64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UntracedPolicy {
    Source,
    W4a8,
    W6a8,
}

impl UntracedPolicy {
    fn as_precision(self) -> super::convert::Precision {
        match self {
            Self::Source => super::convert::Precision::Source,
            Self::W4a8 => super::convert::Precision::W4a8,
            Self::W6a8 => super::convert::Precision::W6a8,
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::Source => "source",
            Self::W4a8 => "w4a8",
            Self::W6a8 => "w6a8",
        }
    }
}

struct LayerRd {
    name: String,
    shape: [usize; 2],
    numel: u64,
    ref_energy_sq: f64,
    steps: Vec<RdStep>,
}

#[derive(Clone, Copy)]
struct RdStep {
    precision: super::convert::Precision,
    bytes: u64,
    distortion_sq: f64,
    rel_l2: f64,
}

#[derive(Clone, Copy)]
struct HeapItem {
    gain_per_byte: f64,
    layer_idx: usize,
    next_step: usize,
}
impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.gain_per_byte == other.gain_per_byte && self.layer_idx == other.layer_idx
    }
}
impl Eq for HeapItem {}
impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.gain_per_byte
            .total_cmp(&other.gain_per_byte)
            .then_with(|| other.layer_idx.cmp(&self.layer_idx))
    }
}

/// F03 Adaptive Precision Allocation (marginal distortion gain per byte across W4A8/W6A8/Source)
/// using calibrated LDLQ/GPTAQ linear output error on real activations.
#[allow(clippy::too_many_arguments)]
pub fn allocate_fitq_precision(
    source: &Path,
    layers: &[String],
    trace: &Trace,
    clean_trace: Option<&Trace>,
    budget: AllocationBudget,
    untraced: UntracedPolicy,
    damp: f64,
    gptaq_alpha: f64,
    gptaq_max_rel_shift: Option<f64>,
    max_rows: usize,
    threads: usize,
    strict_hash: bool,
) -> io::Result<(super::convert::PrecisionMap, Value)> {
    let inv = |s: String| io::Error::new(io::ErrorKind::InvalidInput, s);
    let (hash, hash_matched) = validate_trace_source(source, trace, strict_hash)?;
    let catalog = read_safetensors_header(source)?;
    let mut src = File::open(source)?;
    let t0 = Instant::now();
    let threads = threads.clamp(1, stream::MAX_THREADS);

    let mut all_selected = Vec::new();
    let mut untraced_base_bytes = 0u64;
    let mut untraced_target_bytes = 0u64;
    let mut untraced_names = Vec::new();
    let mut traced_names = Vec::new();
    let mut aux_bytes_map: BTreeMap<String, u64> = BTreeMap::new();
    let mut logical_shapes: BTreeMap<String, [usize; 2]> = BTreeMap::new();

    for (name, t) in &catalog {
        let Some(stem) = name.strip_suffix(".weight") else {
            continue;
        };
        if !layers.iter().any(|g| glob(g, stem)) {
            continue;
        }
        let (logical_n, logical_k, src_aux_bytes) = if t.dtype == "I8" {
            let Ok(spec) = Int8Source::inspect(&mut src, name, t, &catalog) else {
                continue;
            };
            (t.shape[0], spec.logical_cols(), spec.total_aux_bytes(stem, &catalog))
        } else if matches!(t.dtype.as_str(), "F16" | "BF16" | "F32") && t.shape.len() == 2 {
            (t.shape[0], t.shape[1], 0u64)
        } else {
            continue;
        };
        logical_shapes.insert(name.clone(), [logical_n, logical_k]);
        aux_bytes_map.insert(name.clone(), t.bytes + src_aux_bytes);
        all_selected.push(name.clone());
        if trace.layers.contains_key(name) {
            traced_names.push(name.clone());
        } else {
            untraced_base_bytes += t.bytes + src_aux_bytes;
            let dst_b = match untraced {
                UntracedPolicy::Source => t.bytes + src_aux_bytes,
                UntracedPolicy::W4a8 => super::convert::quant_entries(stem, logical_n, logical_k, Bits::Four)
                    .iter()
                    .map(|e| e.bytes)
                    .sum::<u64>(),
                UntracedPolicy::W6a8 => super::convert::quant_entries(stem, logical_n, logical_k, Bits::Six)
                    .iter()
                    .map(|e| e.bytes)
                    .sum::<u64>(),
            };
            untraced_target_bytes += dst_b;
            untraced_names.push(name.clone());
        }
    }

    if traced_names.is_empty() {
        return Err(inv("no selected checkpoint layer matched trace.layers".into()));
    }

    let u6_table = uniform6();
    let mut rds = Vec::with_capacity(traced_names.len());
    for name in &traced_names {
        let layer = &trace.layers[name];
        let t = &catalog[name];
        let (total_n, dim, _fmt, rot_rows) =
            read_strided_rotated_rows(&mut src, name, t, &catalog, max_rows)?;
        let stem = name.trim_end_matches(".weight");
        let quant_refs: Vec<&[f32]> = layer.samples.iter().map(|s| s.input.as_slice()).collect();
        let clean_layer = clean_trace.and_then(|ct| ct.layers.get(name));
        let clean_refs: Option<Vec<&[f32]>> =
            clean_layer.map(|l| l.samples.iter().map(|s| s.input.as_slice()).collect());
        let prep = prepare_gptaq_blocks(
            clean_refs.as_deref(),
            &quant_refs,
            dim,
            damp,
            if clean_refs.is_some() { gptaq_alpha } else { 0.0 },
        )
        .map_err(inv)?;

        let mut rot_scratch = vec![0.0f32; CONVROT];
        let mut rot_quant: Vec<Vec<f32>> = layer.samples.iter().map(|s| s.input.clone()).collect();
        for s in &mut rot_quant {
            rotate_row(s, RotDtype::F32, &mut rot_scratch);
        }
        let rot_clean: Vec<Vec<f32>> = if let Some(cl) = clean_layer {
            let mut v: Vec<Vec<f32>> = cl.samples.iter().map(|s| s.input.clone()).collect();
            for s in &mut v {
                rotate_row(s, RotDtype::F32, &mut rot_scratch);
            }
            v
        } else {
            rot_quant.clone()
        };

        let mut norm = Vec::with_capacity(rot_rows.len() * dim);
        for w_rot in &rot_rows {
            for g in w_rot.chunks(GROUP) {
                let amax = g.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-8);
                norm.extend(g.iter().map(|v| v / amax));
            }
        }
        let table4 = codebook::choose(&norm).table;

        let eval_bits = |bits: Bits, table: &[f32]| -> io::Result<(f64, f64)> {
            let packed_len = match bits {
                Bits::Four => dim / 2,
                Bits::Six => (dim * 3) / 4,
            };
            let chunk_sz = rot_rows.len().div_ceil(threads);
            let partial: Vec<(f64, f64)> = std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for chunk in rot_rows.chunks(chunk_sz.max(1)) {
                    let prep_ref = &prep;
                    let rq_ref = &rot_quant;
                    let rc_ref = &rot_clean;
                    handles.push(scope.spawn(move || -> io::Result<(f64, f64)> {
                        let mut p_buf = vec![0u8; packed_len];
                        let mut s_buf = vec![0u8; dim / GROUP];
                        let mut w_star = vec![0.0f32; dim];
                        let (mut r_sq, mut e_sq) = (0.0f64, 0.0f64);
                        for w_rot in chunk {
                            apply_gptaq_row_shift(w_rot, &prep_ref.shifts, gptaq_max_rel_shift, &mut w_star)
                                .map_err(inv)?;
                            let (_sc, q) = quantize_row_ldlq(
                                &w_star,
                                &prep_ref.blocks,
                                table,
                                bits,
                                true,
                                &mut p_buf,
                                &mut s_buf,
                            )
                            .map_err(inv)?;
                            for (xq, xc) in rq_ref.iter().zip(rc_ref) {
                                let (mut yr, mut yq) = (0.0f64, 0.0f64);
                                for j in 0..dim {
                                    yr += f64::from(w_rot[j]) * f64::from(xc[j]);
                                    yq += f64::from(q[j]) * f64::from(xq[j]);
                                }
                                r_sq += yr * yr;
                                e_sq += (yq - yr).powi(2);
                            }
                        }
                        Ok((r_sq, e_sq))
                    }));
                }
                let mut out = Vec::with_capacity(handles.len());
                for h in handles {
                    out.push(h.join().map_err(|_| inv("worker panicked".into()))??);
                }
                Ok::<_, io::Error>(out)
            })?;
            let ref_sq: f64 = partial.iter().map(|p| p.0).sum();
            let err_sq: f64 = partial.iter().map(|p| p.1).sum();
            // Scale sampled error up to full matrix energy so layers with different row counts weights compare fairly.
            let scale = if rot_rows.is_empty() { 1.0 } else { total_n as f64 / rot_rows.len() as f64 };
            Ok((ref_sq * scale, err_sq * scale))
        };

        let (ref_sq4, err_sq4) = eval_bits(Bits::Four, &table4)?;
        let (ref_sq6, err_sq6) = eval_bits(Bits::Six, &u6_table)?;
        let ref_sq = ref_sq4.max(ref_sq6).max(1e-12);
        let b4: u64 = super::convert::quant_entries(stem, total_n, dim, Bits::Four)
            .iter()
            .map(|e| e.bytes)
            .sum();
        let b6: u64 = super::convert::quant_entries(stem, total_n, dim, Bits::Six)
            .iter()
            .map(|e| e.bytes)
            .sum();
        let b_src = aux_bytes_map[name];

        // Pareto-ordered precision ladder ordered by strictly increasing bytes and non-increasing error.
        let mut raw_cands = vec![
            RdStep {
                precision: super::convert::Precision::W4a8,
                bytes: b4,
                distortion_sq: err_sq4,
                rel_l2: (err_sq4 / ref_sq).sqrt(),
            },
            RdStep {
                precision: super::convert::Precision::W6a8,
                bytes: b6,
                distortion_sq: err_sq6,
                rel_l2: (err_sq6 / ref_sq).sqrt(),
            },
            RdStep {
                precision: super::convert::Precision::Source,
                bytes: b_src,
                distortion_sq: 0.0,
                rel_l2: 0.0,
            },
        ];
        // Sort ascending by bytes; on ties keep lowest distortion first, then prune dominated options.
        raw_cands.sort_by(|a, b| a.bytes.cmp(&b.bytes).then_with(|| a.distortion_sq.total_cmp(&b.distortion_sq)));
        let mut steps: Vec<RdStep> = Vec::with_capacity(3);
        let mut best_dist = f64::INFINITY;
        for c in raw_cands {
            if c.distortion_sq < best_dist - 1e-15 {
                if let Some(last) = steps.last_mut() {
                    if last.bytes == c.bytes {
                        *last = c;
                        best_dist = c.distortion_sq;
                        continue;
                    }
                }
                best_dist = c.distortion_sq;
                steps.push(c);
            }
        }
        rds.push(LayerRd {
            name: name.clone(),
            shape: [total_n, dim],
            numel: (total_n as u64) * (dim as u64),
            ref_energy_sq: ref_sq,
            steps,
        });
    }

    let traced_params: u64 = rds.iter().map(|l| l.numel).sum();
    let mut chosen_idx = vec![0usize; rds.len()];
    match budget {
        AllocationBudget::MaxRelL2(limit) => {
            if !limit.is_finite() || !(0.0..=1.0).contains(&limit) {
                return Err(inv(format!("invalid max_l2 `{limit}`")));
            }
            for (li, rd) in rds.iter().enumerate() {
                chosen_idx[li] = rd
                    .steps
                    .iter()
                    .position(|s| s.rel_l2 <= limit)
                    .unwrap_or(rd.steps.len() - 1);
            }
        }
        AllocationBudget::TargetBpw(bpw) => {
            if !bpw.is_finite() || bpw <= 0.0 {
                return Err(inv(format!("invalid target_bpw `{bpw}`")));
            }
            // Translate target_bpw directly to traced layer byte budget (8 bits/byte).
            let traced_budget = ((bpw / 8.0) * (traced_params as f64)).round() as u64;
            solve_rd_heap(&rds, traced_budget, &mut chosen_idx);
        }
        AllocationBudget::TargetBytes(total_budget) => {
            let traced_budget = total_budget.saturating_sub(untraced_target_bytes);
            solve_rd_heap(&rds, traced_budget, &mut chosen_idx);
        }
    }

    let mut precision_map = super::convert::PrecisionMap::new();
    let mut traced_reports = BTreeMap::new();
    let mut hist = BTreeMap::<String, usize>::new();
    let (mut traced_bytes, mut agg_ref, mut agg_err) = (0u64, 0.0f64, 0.0f64);
    for (li, rd) in rds.iter().enumerate() {
        let st = rd.steps[chosen_idx[li]];
        precision_map.insert(rd.name.clone(), st.precision);
        let label = match st.precision {
            super::convert::Precision::W4a8 => "w4a8",
            super::convert::Precision::W6a8 => "w6a8",
            super::convert::Precision::Source => "source",
            super::convert::Precision::Bf16 => "bf16",
        };
        *hist.entry(label.to_string()).or_default() += 1;
        traced_bytes += st.bytes;
        agg_ref += rd.ref_energy_sq;
        agg_err += st.distortion_sq;
        traced_reports.insert(
            rd.name.clone(),
            json!({
                "shape": rd.shape,
                "chosen": label,
                "chosen_bytes": st.bytes,
                "chosen_rel_l2": st.rel_l2,
                "candidates": rd.steps.iter().map(|c| json!({
                    "precision": match c.precision {
                        super::convert::Precision::W4a8 => "w4a8",
                        super::convert::Precision::W6a8 => "w6a8",
                        _ => "source",
                    },
                    "bytes": c.bytes,
                    "rel_l2": c.rel_l2,
                })).collect::<Vec<_>>(),
            }),
        );
    }
    for name in &untraced_names {
        precision_map.insert(name.clone(), untraced.as_precision());
    }
    let achieved_bpw = (traced_bytes as f64) * 8.0 / (traced_params.max(1) as f64);
    let source_traced_bytes: u64 = traced_names.iter().map(|n| aux_bytes_map[n]).sum();
    let agg_rel = if agg_ref > 0.0 { (agg_err / agg_ref).sqrt() } else { 0.0 };

    let report = json!({
        "schema": "ojon.fitq_precision_allocation.v1",
        "source": source,
        "source_sha256": hash,
        "trace_source_sha256": trace.source_sha256,
        "trace_source_hash_matched": hash_matched,
        "trace_provenance": trace.provenance,
        "gptaq_enabled": clean_trace.is_some(),
        "traced_layers": traced_names.len(),
        "untraced_layers": untraced_names.len(),
        "untraced_policy": untraced.label(),
        "traced_params": traced_params,
        "source_traced_bytes": source_traced_bytes,
        "allocated_traced_bytes": traced_bytes,
        "achieved_traced_bpw": (achieved_bpw * 10000.0).round() / 10000.0,
        "estimated_selected_bytes": traced_bytes + untraced_target_bytes,
        "source_selected_bytes": source_traced_bytes + untraced_base_bytes,
        "aggregate_traced_rel_l2": agg_rel,
        "histogram": hist,
        "elapsed_ms": t0.elapsed().as_millis(),
        "precision_map": precision_map,
        "layers": traced_reports,
    });
    Ok((precision_map, report))
}

fn solve_rd_heap(rds: &[LayerRd], budget_bytes: u64, chosen_idx: &mut [usize]) {
    let mut used_bytes: u64 = rds.iter().enumerate().map(|(i, rd)| rd.steps[chosen_idx[i]].bytes).sum();
    let mut heap = BinaryHeap::new();
    for (li, rd) in rds.iter().enumerate() {
        if rd.steps.len() > 1 {
            let db = (rd.steps[1].bytes - rd.steps[0].bytes).max(1) as f64;
            let dg = (rd.steps[0].distortion_sq - rd.steps[1].distortion_sq).max(0.0);
            heap.push(HeapItem { gain_per_byte: dg / db, layer_idx: li, next_step: 1 });
        }
    }
    while let Some(item) = heap.pop() {
        let cur = chosen_idx[item.layer_idx];
        if item.next_step != cur + 1 {
            continue;
        }
        let rd = &rds[item.layer_idx];
        let step_delta = rd.steps[item.next_step].bytes - rd.steps[cur].bytes;
        if used_bytes.saturating_add(step_delta) <= budget_bytes {
            chosen_idx[item.layer_idx] = item.next_step;
            used_bytes += step_delta;
            if item.next_step + 1 < rd.steps.len() {
                let c0 = item.next_step;
                let c1 = item.next_step + 1;
                let db = (rd.steps[c1].bytes - rd.steps[c0].bytes).max(1) as f64;
                let dg = (rd.steps[c0].distortion_sq - rd.steps[c1].distortion_sq).max(0.0);
                heap.push(HeapItem { gain_per_byte: dg / db, layer_idx: item.layer_idx, next_step: c1 });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::levels::{uniform6, FIXED_LUT};
    use super::super::pack::unpack_row;
    use super::super::quantize::{quantize_row_mode, rotate_row, RotDtype};

    fn decode_packed(packed: &[u8], s_rel: &[u8], s_channel: f32, table: &[f32], bits: Bits, dim: usize) -> Vec<f32> {
        let codes = unpack_row(packed, dim, bits);
        let mut levels = Vec::new();
        let off = if bits == Bits::Six { 1 } else { 0 };
        codes
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                grid_levels(table, e4m3_to_f32(s_rel[i / GROUP]), &mut levels);
                levels[c as usize - off] * s_channel
            })
            .collect()
    }

    #[test]
    fn reverse_cholesky_inverts_correlated_hessian_in_fp64() {
        let n = 16;
        let mut h = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                h[i * n + j] = 0.7f64.powi((i as i32 - j as i32).abs());
            }
        }
        let prep = prepare_ldlq(&h, n, 0.01).unwrap();
        // Verify H_damped * (U^T * U) == I
        let mut h_d = h.clone();
        for i in 0..n {
            h_d[i * n + i] += 0.01;
        }
        let mut hinv = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = 0.0;
                for k in 0..=i.min(j) {
                    s += prep.u_upper[k * n + i] * prep.u_upper[k * n + j];
                }
                hinv[i * n + j] = s;
            }
        }
        let mut max_err = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                let mut prod = 0.0;
                for k in 0..n {
                    prod += h_d[i * n + k] * hinv[k * n + j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                max_err = max_err.max((prod - expected).abs());
            }
        }
        assert!(max_err < 1e-11, "U^T U inversion error too large: {max_err}");
    }

    #[test]
    fn non_pd_and_non_finite_hessians_fail_closed() {
        // Negative eigenvalue with zero damping must fail hard (no silent retry).
        let bad_pd = vec![1.0, 2.0, 2.0, 1.0];
        assert!(prepare_ldlq(&bad_pd, 2, 0.0).is_err());
        let bad_nan = vec![1.0, f64::NAN, 0.0, 1.0];
        assert!(prepare_ldlq(&bad_nan, 2, 0.01).is_err());
    }

    #[test]
    fn ldlq_strictly_improves_correlated_output_error_and_roundtrips_packed_layout() {
        let dim = CONVROT; // 256
        let n_samples = 64;
        // Generate correlated activation samples (strong low-rank + seasonal structure, like DiT activations).
        let mut raw_samples = Vec::with_capacity(n_samples);
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next_f = || -> f32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((state >> 33) as f32) / (u32::MAX as f32)) * 2.0 - 1.0
        };
        for _ in 0..n_samples {
            let mut s = vec![0.0f32; dim];
            let f0 = next_f() * 3.0;
            let f1 = next_f() * 2.5;
            let f2 = next_f() * 2.0;
            for (j, v) in s.iter_mut().enumerate() {
                let t = j as f32 * 0.05;
                *v = f0 * t.sin() + f1 * (2.0 * t).cos() + f2 * (0.5 * t).sin() + next_f() * 0.15;
            }
            raw_samples.push(s);
        }
        let sample_refs: Vec<&[f32]> = raw_samples.iter().map(Vec::as_slice).collect();
        let h = accumulate_rotated_hessian(&sample_refs, dim).unwrap();
        let prep = prepare_ldlq(&h, dim, 0.01).unwrap();

        // Rotate samples once for ground-truth linear output evaluation in rotated space.
        let mut rot_samples = raw_samples.clone();
        let mut scratch = vec![0.0f32; CONVROT];
        for s in &mut rot_samples {
            rotate_row(s, RotDtype::F32, &mut scratch);
        }

        // Test both 4-bit and 6-bit on 16 synthetic rows.
        for (bits, table, packed_len) in [
            (Bits::Four, FIXED_LUT.to_vec(), dim / 2),
            (Bits::Six, uniform6(), dim * 3 / 4),
        ] {
            let (mut ref_sq, mut rtn_err_sq, mut ldlq_err_sq) = (0.0f64, 0.0f64, 0.0f64);
            for _row in 0..16 {
                let mut w_rot: Vec<f32> = (0..dim).map(|_| next_f() * 0.4).collect();
                rotate_row(&mut w_rot, RotDtype::Bf16, &mut scratch);

                let mut p_rtn = vec![0u8; packed_len];
                let mut s_rtn = vec![0u8; dim / GROUP];
                let sc_rtn = quantize_row_mode(&w_rot, &table, bits, &mut p_rtn, &mut s_rtn, true);
                let q_rtn = decode_packed(&p_rtn, &s_rtn, sc_rtn, &table, bits, dim);

                let mut p_ldlq = vec![0u8; packed_len];
                let mut s_ldlq = vec![0u8; dim / GROUP];
                let (sc_ldlq, q_ret) =
                    quantize_row_ldlq(&w_rot, std::slice::from_ref(&prep), &table, bits, true, &mut p_ldlq, &mut s_ldlq)
                        .unwrap();
                let q_unpacked = decode_packed(&p_ldlq, &s_ldlq, sc_ldlq, &table, bits, dim);
                assert_eq!(q_ret, q_unpacked, "packed round-trip must be exact");

                for x in &rot_samples {
                    let y_ref: f64 = w_rot.iter().zip(x).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                    let y_rtn: f64 = q_rtn.iter().zip(x).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                    let y_ldlq: f64 = q_unpacked.iter().zip(x).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                    ref_sq += y_ref * y_ref;
                    rtn_err_sq += (y_rtn - y_ref).powi(2);
                    ldlq_err_sq += (y_ldlq - y_ref).powi(2);
                }
            }
            let rel_rtn = (rtn_err_sq / ref_sq).sqrt();
            let rel_ldlq = (ldlq_err_sq / ref_sq).sqrt();
            assert!(
                rel_ldlq < rel_rtn,
                "LDLQ ({bits:?}) should reduce correlated output error: ldlq={rel_ldlq:.6} vs rtn={rel_rtn:.6}"
            );
        }
    }

    #[test]
    fn gptaq_reduces_asymmetric_drift_error_below_ldlq_and_rtn() {
        let n_rows = 32usize;
        let dim = CONVROT;
        let n_samples = 96usize;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_f = || -> f32 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((state >> 33) as f32) / (u32::MAX as f32)) * 2.0 - 1.0
        };
        let mut x_clean = Vec::with_capacity(n_samples);
        let mut x_quant = Vec::with_capacity(n_samples);
        for _ in 0..n_samples {
            let f0 = next_f() * 2.4;
            let f1 = next_f() * 1.8;
            let mut xc = vec![0.0f32; dim];
            let mut xq = vec![0.0f32; dim];
            for j in 0..dim {
                let t = j as f32 * 0.04;
                let base = f0 * t.sin() + f1 * (1.7 * t).cos() + next_f() * 0.25;
                xc[j] = base;
                // Systematic upstream quantization shrinkage + correlated residual shift.
                xq[j] = base * 0.80 + f0 * 0.25 * (t + 0.4).cos();
            }
            x_clean.push(xc);
            x_quant.push(xq);
        }
        let clean_refs: Vec<&[f32]> = x_clean.iter().map(Vec::as_slice).collect();
        let quant_refs: Vec<&[f32]> = x_quant.iter().map(Vec::as_slice).collect();
        let prep_ldlq = prepare_gptaq_blocks(None, &quant_refs, dim, 0.01, 0.0).unwrap();
        let prep_gptaq = prepare_gptaq_blocks(Some(&clean_refs), &quant_refs, dim, 0.01, 1.0).unwrap();
        assert_eq!(prep_gptaq.shifts.len(), 1);

        let mut scratch = vec![0.0f32; dim];
        let mut rot_clean = x_clean.clone();
        let mut rot_quant = x_quant.clone();
        for (xc, xq) in rot_clean.iter_mut().zip(&mut rot_quant) {
            rotate_row(xc, RotDtype::F32, &mut scratch);
            rotate_row(xq, RotDtype::F32, &mut scratch);
        }

        let table = FIXED_LUT.to_vec();
        let mut p_buf = vec![0u8; dim / 2];
        let mut s_buf = vec![0u8; dim / GROUP];
        let mut w_star = vec![0.0f32; dim];
        let (mut ref_sq, mut rtn_sq, mut ldlq_sq, mut gptaq_sq) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for _ in 0..n_rows {
            let mut w_rot: Vec<f32> = (0..dim).map(|_| next_f() * 0.5).collect();
            rotate_row(&mut w_rot, RotDtype::Bf16, &mut scratch);

            let sc_rtn = quantize_row_mode(&w_rot, &table, Bits::Four, &mut p_buf, &mut s_buf, true);
            let q_rtn = decode_row_from_packed(&p_buf, &s_buf, sc_rtn, &table, Bits::Four, dim);
            let (_, q_ldlq) = quantize_row_ldlq(
                &w_rot,
                &prep_ldlq.blocks,
                &table,
                Bits::Four,
                true,
                &mut p_buf,
                &mut s_buf,
            )
            .unwrap();
            apply_gptaq_row_shift(&w_rot, &prep_gptaq.shifts, None, &mut w_star).unwrap();
            let (_, q_gptaq) = quantize_row_ldlq(
                &w_star,
                &prep_gptaq.blocks,
                &table,
                Bits::Four,
                true,
                &mut p_buf,
                &mut s_buf,
            )
            .unwrap();

            for (xc, xq) in rot_clean.iter().zip(&rot_quant) {
                let y_ref: f64 = w_rot.iter().zip(xc).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                let y_rtn: f64 = q_rtn.iter().zip(xq).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                let y_ldlq: f64 = q_ldlq.iter().zip(xq).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                let y_gptaq: f64 = q_gptaq.iter().zip(xq).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
                ref_sq += y_ref * y_ref;
                rtn_sq += (y_rtn - y_ref).powi(2);
                ldlq_sq += (y_ldlq - y_ref).powi(2);
                gptaq_sq += (y_gptaq - y_ref).powi(2);
            }
        }
        let e_rtn = (rtn_sq / ref_sq).sqrt();
        let e_ldlq = (ldlq_sq / ref_sq).sqrt();
        let e_gptaq = (gptaq_sq / ref_sq).sqrt();
        assert!(
            e_gptaq < e_ldlq && e_gptaq < e_rtn,
            "GPTAQ must strictly beat LDLQ & RTN under drift: gptaq={e_gptaq:.5}, ldlq={e_ldlq:.5}, rtn={e_rtn:.5}"
        );
    }

    #[test]
    fn adaptive_allocator_and_fitq_export_roundtrip() {
        use super::super::convert::{run_with_calibration_cancellable, Calibration, Precision};
        use super::super::st_writer::{header, Entry};
        use std::io::Write;
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("ojon-fitq-f03-f04-{}-{stamp}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        struct Clean(std::path::PathBuf);
        impl Drop for Clean {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _clean = Clean(dir.clone());
        let src_path = dir.join("source.safetensors");
        let (n, k) = (8usize, CONVROT);
        let l0 = "blocks.0.attn.qkv_proj.weight";
        let l1 = "blocks.0.mlp.fc1.weight";
        // Large weight magnitude on l0 vs small magnitude on l1 so l0 dominates output MSE.
        let make_weights = |scale: f32| -> Vec<u8> {
            (0..n * k)
                .flat_map(|i| ((((i * 97 % 991) as f32 / 495.0) - 1.0) * scale).to_le_bytes())
                .collect()
        };
        let b0 = make_weights(4.0);
        let b1 = make_weights(0.15);
        let entries = [
            Entry { name: l0.into(), dtype: "F32", shape: vec![n, k], bytes: b0.len() as u64 },
            Entry { name: l1.into(), dtype: "F32", shape: vec![n, k], bytes: b1.len() as u64 },
        ];
        let mut f = File::create(&src_path).unwrap();
        f.write_all(&header(&entries, &Default::default())).unwrap();
        f.write_all(&b0).unwrap();
        f.write_all(&b1).unwrap();
        drop(f);

        let mut samples = Vec::new();
        for s in 0..32usize {
            let v: Vec<f32> = (0..k).map(|j| ((s * 31 + j * 13) % 97) as f32 / 48.0 - 1.0).collect();
            samples.push(super::super::output_calibration::Sample { group: "g0".into(), input: v });
        }
        let trace = Trace {
            schema: "ojon.linear_activation_trace.v1".into(),
            source_sha256: sha256_file(&src_path).unwrap(),
            provenance: "synthetic f03 f04".into(),
            layers: BTreeMap::from([
                (l0.into(), super::super::output_calibration::Layer { samples: samples.clone() }),
                (l1.into(), super::super::output_calibration::Layer { samples }),
            ]),
        };

        // Allocate mid budget (~5.9 bpw on 8-row matrices including fixed codebook/metadata):
        // fits one W6 upgrade (`1275 + 1718 = 2993 B <= 3021 B`) -> must pick W6 for sensitive l0 and W4 for robust l1.
        let (pmap, alloc_rep) = allocate_fitq_precision(
            &src_path,
            &["blocks.*.attn.qkv_proj".into(), "blocks.*.mlp.fc1".into()],
            &trace,
            None,
            AllocationBudget::TargetBpw(5.9),
            UntracedPolicy::Source,
            0.01,
            1.0,
            None,
            16,
            2,
            true,
        )
        .unwrap();
        assert_eq!(pmap.get(l0), Some(&Precision::W6a8), "report={alloc_rep}");
        assert_eq!(pmap.get(l1), Some(&Precision::W4a8), "report={alloc_rep}");

        // Export F04 full ConvRot checkpoint using the allocated PrecisionMap + LDLQ calibration.
        let out_path = dir.join("out_fitq.safetensors");
        let req = super::super::convert::Request {
            source: src_path.clone(),
            output: out_path.clone(),
            bits: Bits::Four,
            layers: vec!["blocks.*.attn.qkv_proj".into(), "blocks.*.mlp.fc1".into()],
            threads: 2,
        };
        let cal = Calibration {
            trace: &trace,
            clean_trace: None,
            damp: 0.01,
            gptaq_alpha: 1.0,
            gptaq_max_rel_shift: None,
            strict_hash: true,
        };
        let export_rep = run_with_calibration_cancellable(&req, &pmap, true, false, &cal, |_| {}, || false).unwrap();
        assert_eq!(export_rep["calibrated_ldlq_layers"], 2);
        assert_eq!(export_rep["calibrated_gptaq_layers"], 0);
        assert_eq!(export_rep["als_fallback_layers"], 0);

        // Now verify W6A8 g16/g32 ConvRot source recompression via Int8Source.
        let re_map = BTreeMap::from([
            (l0.into(), Precision::Source),
            (l1.into(), Precision::W4a8),
        ]);
        let re_out = dir.join("recompressed_from_fitq.safetensors");
        let re_req = super::super::convert::Request {
            source: out_path,
            output: re_out.clone(),
            bits: Bits::Four,
            layers: vec!["blocks.*.attn.qkv_proj".into(), "blocks.*.mlp.fc1".into()],
            threads: 2,
        };
        let re_rep = run_with_calibration_cancellable(
            &re_req,
            &re_map,
            true,
            false,
            &Calibration { strict_hash: false, ..cal },
            |_| {},
            || false,
        )
        .unwrap();
        assert_eq!(re_rep["tensors_quantized"], 1);
        assert_eq!(re_rep["tensors_copied"], 4);
        let h_re = read_safetensors_header(&re_out).unwrap();
        assert!(h_re.contains_key("blocks.0.attn.qkv_proj.weight_s_rel"));
        assert!(h_re.contains_key("blocks.0.mlp.fc1.weight_codebook"));
    }
}
