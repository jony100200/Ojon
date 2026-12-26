//! Turn a raw MoE capture (one file per layer: records of i32[3] = rows, width, k; then rows×width f16 inputs;
//! rows×k u16 expert ids; rows×k f32 routing weights) into ks_gram statistics for `ojon_ldlq` (per-expert block-diagonal
//! input Grams, HB = 128) plus per-expert routing counts for bits-by-usage.
//! usage: ojon_grams_from_capture OUT.grams COUNTS.json L0.bin [L1.bin ...]
//! Each Lk.bin becomes `blk.k.ffn_gate_exps.weight` (ffn_up_exps reads the same inputs). The capture holds the layer's
//! input only, so ffn_down_exps gets no statistics and stays as it is.
use ojon_backend::quant::kquant::f16_to_f32;
use ojon_backend::quant::ldlq_grid::HB;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

struct Layer {
    width: usize,
    n_expert: usize,
    counts: Vec<i64>,
    h: Vec<f32>, // [expert][block][HB][HB]
}

fn read_records(path: &Path, threads: usize) -> Result<Layer, String> {
    let mut f = BufReader::with_capacity(16 << 20, File::open(path).map_err(|e| format!("{}: {e}", path.display()))?);
    let mut layer: Option<Layer> = None;
    loop {
        let mut hdr = [0u8; 12];
        match f.read_exact(&mut hdr) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.to_string()),
        }
        let w = |i: usize| i32::from_le_bytes(hdr[4 * i..4 * i + 4].try_into().unwrap()) as usize;
        let (rows, width, k) = (w(0), w(1), w(2));
        if width % HB != 0 {
            return Err(format!("width {width} is not a multiple of {HB}"));
        }
        let mut xb = vec![0u8; rows * width * 2];
        let mut ib = vec![0u8; rows * k * 2];
        let mut wb = vec![0u8; rows * k * 4];
        for b in [&mut xb, &mut ib, &mut wb] {
            f.read_exact(b).map_err(|e| e.to_string())?;
        }
        let x: Vec<f32> = xb.as_chunks::<2>().0.iter().map(|c| f16_to_f32(u16::from_le_bytes(*c))).collect();
        let ids: Vec<usize> = ib.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c) as usize).collect();
        let n_expert = ids.iter().copied().max().map_or(0, |m| m + 1).max(layer.as_ref().map_or(0, |l| l.n_expert));
        let lay = layer.get_or_insert_with(|| Layer { width, n_expert: 0, counts: Vec::new(), h: Vec::new() });
        if lay.width != width {
            return Err(format!("width changed inside {}", path.display()));
        }
        let nb = width / HB;
        if n_expert > lay.n_expert {
            lay.counts.resize(n_expert, 0);
            lay.h.resize(n_expert * nb * HB * HB, 0.0);
            lay.n_expert = n_expert;
        }
        // Rows routed to each expert.
        let mut by: Vec<Vec<usize>> = vec![Vec::new(); lay.n_expert];
        for r in 0..rows {
            for j in 0..k {
                by[ids[r * k + j]].push(r);
            }
        }
        for (e, rs) in by.iter().enumerate() {
            lay.counts[e] += rs.len() as i64;
        }
        // Experts split across threads; each thread owns its experts' Gram blocks.
        let per = lay.n_expert.div_ceil(threads.max(1));
        let stride = nb * HB * HB;
        std::thread::scope(|s| {
            for (ci, chunk) in lay.h.chunks_mut(per * stride).enumerate() {
                let (x, by) = (&x, &by);
                s.spawn(move || {
                    for (li, he) in chunk.chunks_mut(stride).enumerate() {
                        let e = ci * per + li;
                        for &r in &by[e] {
                            let row = &x[r * width..(r + 1) * width];
                            for (bi, blk) in he.chunks_mut(HB * HB).enumerate() {
                                let v = &row[bi * HB..(bi + 1) * HB];
                                for (a, out) in v.iter().zip(blk.chunks_mut(HB)) {
                                    for (o, b) in out.iter_mut().zip(v) {
                                        *o += a * b;
                                    }
                                }
                            }
                        }
                    }
                });
            }
        });
    }
    layer.ok_or(format!("{}: no records", path.display()))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: ojon_grams_from_capture OUT.grams COUNTS.json L0.bin [L1.bin ...]");
        std::process::exit(2);
    }
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut layers: Vec<(usize, Layer)> = Vec::new();
    for p in &a[3..] {
        let name = Path::new(p).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let Some(idx) = name.strip_prefix('L').and_then(|n| n.parse::<usize>().ok()) else {
            eprintln!("skip {p}: name must be L<layer>.bin");
            continue;
        };
        match read_records(Path::new(p), threads) {
            Ok(l) => {
                eprintln!("layer {idx}: {} experts, {} routed rows", l.n_expert, l.counts.iter().sum::<i64>());
                layers.push((idx, l));
            }
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
    }
    layers.sort_by_key(|(i, _)| *i);
    let tmp = format!("{}.tmp", a[1]);
    let write = || -> std::io::Result<()> {
        let mut w = BufWriter::with_capacity(16 << 20, File::create(&tmp)?);
        w.write_all(b"KSGRAM1")?;
        w.write_all(&(layers.len() as i32).to_le_bytes())?;
        for (i, l) in &layers {
            let name = format!("blk.{i}.ffn_gate_exps.weight");
            w.write_all(&(name.len() as i32).to_le_bytes())?;
            w.write_all(name.as_bytes())?;
            for v in [l.n_expert, l.width, HB] {
                w.write_all(&(v as i32).to_le_bytes())?;
            }
            for c in &l.counts {
                w.write_all(&c.to_le_bytes())?;
            }
            for v in &l.h {
                w.write_all(&v.to_le_bytes())?;
            }
        }
        w.flush()
    };
    if let Err(e) = write().and_then(|_| std::fs::rename(&tmp, &a[1])) {
        eprintln!("error writing {}: {e}", a[1]);
        std::process::exit(1);
    }
    let counts: Vec<String> = layers.iter().map(|(i, l)| {
        format!("\"{i}\": [{}]", l.counts.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(","))
    }).collect();
    if let Err(e) = std::fs::write(&a[2], format!("{{\"contract\":\"ojon.routing_counts.v1\",\"layers\":{{{}}}}}\n", counts.join(","))) {
        eprintln!("error writing {}: {e}", a[2]);
        std::process::exit(1);
    }
    eprintln!("wrote {} ({} layers) and routing counts {}", a[1], layers.len(), a[2]);
}
