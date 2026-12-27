//! ojon_ldlq <source.gguf> <grams.bin> <target.gguf> [--plain]
//! The target is the same model already quantized by llama-quantize (any mix of Q3_K/Q4_K/Q5_K/Q6_K,
//! imatrix or not). Every K-quant tensor that has input statistics in grams.bin keeps its scales and
//! gets its levels re-rounded from the source with error feedback (ldlq_grid). The file is changed in
//! place; tensors without statistics (embeddings, other types) are left as they are.
//! --plain re-rounds without feedback (the control; it reproduces the stock file).
//! --cross FILE: GPTAQ alignment first (W' = W·C·H⁻¹, cross terms from ks_gram -mt; GRAMS must then be the same paired
//!   run's H of the compressed model's own inputs), then LDLQ rounding of W'. Tensors without cross terms get plain LDLQ.
//! Source tensors may be F32, F16, BF16, Q8_0, NVFP4 or Q6_K. grams.bin comes from ks_gram.
use ojon_backend::gguf::{inspect_gguf, inspect_gguf_tensors};
use ojon_backend::quant::kquant::{dequantize_row, f16_to_f32, KQuant, QK_K};
use ojon_backend::quant::ldlq_grid::{align_to_reference, reround, Grid};
use ojon_backend::quant::grams::Grams;
use ojon_backend::quant::pio::{read_exact_at, write_all_at};
use ojon_backend::quant::ldlq_grid::HB;
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};

/// FP4 E2M1 values as ggml stores them (kvalues_fp4).
const E2M1: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Unsigned E4M3 block scale of NVFP4, decoded as ggml does (0 and 0x7F mean zero; the result is halved).
fn ue4m3(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let (e, m) = (((x >> 3) & 15) as i32, (x & 7) as f32);
    let raw = if e == 0 { m * 2f32.powi(-9) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
    raw * 0.5
}

/// Bytes of one source row of `n` values, and its decoder.
fn source_row(t: u32, n: usize) -> io::Result<usize> {
    Ok(match t {
        0 => 4 * n,
        1 | 30 => 2 * n,
        8 => n / 32 * 34, // Q8_0: per 32 values one f16 scale + 32 i8
        40 => n / 64 * 36, // NVFP4: per 64 values four UE4M3 scales + 32 bytes of E2M1 pairs
        14 => KQuant::Q6K.row_bytes(n),
        _ => return Err(io::Error::other(format!("source type {t} not supported (F32/F16/BF16/Q8_0/NVFP4/Q6_K)"))),
    })
}

fn decode(t: u32, raw: &[u8], out: &mut [f32]) {
    match t {
        0 => raw.as_chunks::<4>().0.iter().zip(out).for_each(|(c, o)| *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]])),
        1 => raw.as_chunks::<2>().0.iter().zip(out).for_each(|(c, o)| *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]))),
        30 => raw.as_chunks::<2>().0.iter().zip(out).for_each(|(c, o)| *o = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)),
        8 => raw.as_chunks::<34>().0.iter().zip(out.chunks_mut(32)).for_each(|(b, o)| {
            let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
            o.iter_mut().zip(&b[2..]).for_each(|(v, &q)| *v = d * (q as i8) as f32);
        }),
        40 => raw.as_chunks::<36>().0.iter().zip(out.chunks_mut(64)).for_each(|(b, o)| {
            for (s, sub) in o.chunks_mut(16).enumerate() {
                let d = ue4m3(b[s]);
                for (j, &q) in b[4 + s * 8..4 + s * 8 + 8].iter().enumerate() {
                    sub[j] = E2M1[(q & 15) as usize] as f32 * d;
                    sub[j + 8] = E2M1[(q >> 4) as usize] as f32 * d;
                }
            }
        }),
        _ => dequantize_row(KQuant::Q6K, raw, out),
    }
}

fn trim(v: &[u64]) -> Vec<u64> {
    let mut v = v.to_vec();
    while v.len() > 2 && v.last() == Some(&1) {
        v.pop();
    }
    v
}

fn run() -> io::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "usage: SOURCE.gguf GRAMS.bin TARGET.gguf [--plain]"));
    }
    let (src, grams, dst) = (Path::new(&a[1]), Path::new(&a[2]), Path::new(&a[3]));
    let feedback = !a.iter().any(|x| x == "--plain");
    let g = Grams::open(grams)?;
    let cross = match a.iter().position(|x| x == "--cross") {
        Some(i) => Some(Grams::open(Path::new(a.get(i + 1).ok_or_else(|| io::Error::other("--cross needs a file"))?))?),
        None => None,
    };
    let aligned = AtomicUsize::new(0);
    let (s_base, d_base) = (inspect_gguf(src)?.data_offset, inspect_gguf(dst)?.data_offset);
    let s_t: BTreeMap<String, _> = inspect_gguf_tensors(src)?.into_iter().map(|t| (t.name.clone(), t)).collect();
    let sf = File::open(src)?;
    let df = OpenOptions::new().read(true).write(true).open(dst)?;
    let (mut done, mut skipped) = (0usize, Vec::new());
    for t in inspect_gguf_tensors(dst)? {
        let Some(grid) = Grid::from_ggml(t.storage_type) else { continue };
        let Some((ne, n_in)) = g.shape(&t.name) else {
            skipped.push(t.name.clone());
            continue;
        };
        let s = s_t.get(&t.name).ok_or_else(|| io::Error::other(format!("{} missing in source", t.name)))?;
        let shape = trim(&t.shape);
        if trim(&s.shape) != shape || shape[0] as usize != n_in || !n_in.is_multiple_of(QK_K) {
            return Err(io::Error::other(format!("{}: shapes differ", t.name)));
        }
        let rows = shape[1] as usize;
        let n_exp = if shape.len() >= 3 { shape[2] as usize } else { 1 };
        if ne != n_exp {
            return Err(io::Error::other(format!("{}: {ne} gram sets for {n_exp} matrices", t.name)));
        }
        let (s_row, d_row) = (source_row(s.storage_type, n_in)?, n_in / QK_K * grid.block_bytes());
        // a dense matrix is split into row bands so all four threads work; feedback runs along columns
        let bands = if n_exp == 1 { 4.min(rows) } else { 1 };
        let jobs = n_exp * bands;
        let next = AtomicUsize::new(0);
        std::thread::scope(|sc| -> io::Result<()> {
            let ws: Vec<_> = (0..4)
                .map(|_| {
                    sc.spawn(|| -> io::Result<()> {
                        loop {
                            let job = next.fetch_add(1, Ordering::Relaxed);
                            if job >= jobs {
                                return Ok(());
                            }
                            let (e, band) = (job / bands, job % bands);
                            let (r0, r1) = (rows * band / bands, rows * (band + 1) / bands);
                            let nr = r1 - r0;
                            let row0 = e * rows + r0;
                            let mut raw = vec![0u8; nr * s_row];
                            read_exact_at(&sf, &mut raw, s_base + s.relative_offset + (row0 * s_row) as u64)?;
                            let mut w = vec![0.0f32; nr * n_in];
                            let h = if feedback { Some(g.read(&t.name, e)?) } else { None };
                            for r in 0..nr {
                                decode(s.storage_type, &raw[r * s_row..][..s_row], &mut w[r * n_in..][..n_in]);
                            }
                            let mut q = vec![0u8; nr * d_row];
                            let at = d_base + t.relative_offset + (row0 * d_row) as u64;
                            read_exact_at(&df, &mut q, at)?;
                            // too few samples (e.g. the last layer and output head only see the final token) cannot pin the solve down
                            let enough = |c: &Grams| c.shape(&t.name).is_some() && c.samples(&t.name, e).map(|n| n >= 4 * HB as u64).unwrap_or(false);
                            if let (Some(c), Some(h)) = (cross.as_ref().filter(|c| enough(c)), h.as_deref()) {
                                align_to_reference(&mut w, nr, n_in, h, &c.read(&t.name, e)?);
                                aligned.fetch_add(1, Ordering::Relaxed);
                            }
                            reround(grid, &w, nr, n_in, h.as_deref(), &mut q);
                            write_all_at(&df, &q, at)?;
                        }
                    })
                })
                .collect();
            for w in ws {
                w.join().map_err(|_| io::Error::other("worker panicked"))??;
            }
            Ok(())
        })?;
        done += 1;
        eprintln!("{} {:?} x{} {}", t.name, grid, n_exp, if feedback { "ldlq" } else { "plain" });
    }
    df.sync_all()?;
    let mode = if cross.is_some() { "gptaq align + ldlq" } else if feedback { "ldlq" } else { "plain" };
    println!("DONE {done} tensors ({mode}); aligned matrices: {}; without statistics, left as is: {}", aligned.load(Ordering::Relaxed), skipped.len());
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ojon_ldlq: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvfp4_decodes_like_ggml() {
        // one block: scales 0x38 (2^0 * 1.0 * 0.5 = 0.5), 0x40 (2^1 * 0.5 = 1.0), 0, 0x39 ((1 + 1/8) * 0.5); codes 0..15 repeating
        let mut b = [0u8; 36];
        b[..4].copy_from_slice(&[0x38, 0x40, 0x00, 0x39]);
        for (i, q) in b[4..].iter_mut().enumerate() {
            *q = (i as u8 % 16) | ((15 - i as u8 % 16) << 4);
        }
        let mut out = [0f32; 64];
        decode(40, &b, &mut out);
        assert_eq!(out[0], 0.0); // low nibble 0
        assert_eq!(out[8], -12.0 * 0.5); // high nibble 15 → -12, sub-block 0 scale 0.5
        assert_eq!(out[16 + 5], -6.0); // sub-block 1, byte 13, low nibble 13 → -6, scale 1.0
        assert!(out[32..48].iter().all(|v| *v == 0.0), "zero scale gives zeros");
        assert_eq!(out[48 + 1], -0.5625); // sub-block 3, byte 25, low nibble 9 → -1, scale 1.125 * 0.5
    }
}
