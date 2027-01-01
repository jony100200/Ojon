//! `3d-probe`: weight-space error map of an image-to-3D checkpoint before any quant is chosen.
//!
//! Every tensor whose rows are a multiple of 256 values is quantized to Q4_K, Q5_K and Q6_K and
//! read back; the relative RMS error `||w - q(w)|| / ||w||` is recorded per tensor and summed per
//! component kind (attention, MLP, conv, decoder head ...). Nothing is written but the report.
//! This is the cheap first look (CPU only); the geometry parity gate decides what ships.

use crate::models::three_d::{read_header, source_f32, SrcTensor};
use crate::quant::kquant::{dequantize_row, quantize_row, KQuant, QK_K};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

pub const KINDS: [KQuant; 3] = [KQuant::Q4K, KQuant::Q5K, KQuant::Q6K];

/// Sum of squared error and squared norm of one tensor at one quant.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ErrSum {
    pub err2: f64,
    pub norm2: f64,
}

impl ErrSum {
    pub fn rel_rmse(self) -> f64 {
        if self.norm2 > 0.0 {
            (self.err2 / self.norm2).sqrt()
        } else {
            0.0
        }
    }
    fn add(&mut self, o: ErrSum) {
        self.err2 += o.err2;
        self.norm2 += o.norm2;
    }
}

/// `(kind, block)`: `blocks.7.self_attn.to_qkv.weight` -> (`self_attn.to_qkv`, Some(7));
/// anything else keeps its first two name segments, e.g. `decoder.up` or `input_layer.weight`.
pub fn component(name: &str) -> (String, Option<usize>) {
    let stem = name.strip_suffix(".weight").unwrap_or(name);
    let mut parts = stem.split('.');
    let first = parts.next().unwrap_or("");
    if first == "blocks" {
        if let Some(Ok(i)) = parts.next().map(str::parse::<usize>) {
            let rest: Vec<&str> = parts.collect();
            return (rest.join("."), Some(i));
        }
    }
    let kind: Vec<&str> = stem.split('.').filter(|p| p.parse::<usize>().is_err()).take(2).collect();
    (kind.join("."), None)
}

/// Rows x cols view used for k-quants: the first dimension is the row count.
fn matrix(t: &SrcTensor) -> Option<(usize, usize)> {
    if t.shape.len() < 2 {
        return None;
    }
    let rows = t.shape[0] as usize;
    let cols: usize = t.shape[1..].iter().product::<u64>() as usize;
    (cols > 0 && cols.is_multiple_of(QK_K)).then_some((rows, cols))
}

/// Error of quantizing `values` (rows x cols) with `kind`, rows split over `threads`.
pub fn tensor_error(values: &[f32], cols: usize, kind: KQuant, threads: usize) -> ErrSum {
    let rows = values.len() / cols;
    let per = rows.div_ceil(threads.max(1)).max(1);
    std::thread::scope(|scope| {
        let handles: Vec<_> = values
            .chunks(per * cols)
            .map(|chunk| {
                scope.spawn(move || {
                    let mut buf = vec![0u8; kind.row_bytes(cols)];
                    let mut back = vec![0f32; cols];
                    let mut sum = ErrSum::default();
                    for row in chunk.chunks_exact(cols) {
                        quantize_row(kind, row, &mut buf);
                        dequantize_row(kind, &buf, &mut back);
                        for (a, b) in row.iter().zip(&back) {
                            let d = f64::from(a - b);
                            sum.err2 += d * d;
                            sum.norm2 += f64::from(*a) * f64::from(*a);
                        }
                    }
                    sum
                })
            })
            .collect();
        let mut total = ErrSum::default();
        for h in handles {
            total.add(h.join().expect("probe worker panicked"));
        }
        total
    })
}

#[derive(Default)]
struct KindSum {
    tensors: usize,
    params: u64,
    src_bytes: u64,
    err: [ErrSum; 3],
    worst: [f64; 3],
    worst_name: String,
}

/// Probe one safetensors file (all tensors under `prefix`). `limit` stops after that many
/// quantizable tensors (0 = all), for a quick look.
pub fn probe(path: &Path, prefix: &str, threads: usize, limit: usize, mut log: impl FnMut(&str)) -> io::Result<Value> {
    let started = Instant::now();
    let tensors = read_header(path, prefix)?;
    let mut file = File::open(path)?;
    let mut kinds: BTreeMap<String, KindSum> = BTreeMap::new();
    let mut rows_out = Vec::new();
    let (mut kept_bytes, mut total_bytes, mut total_params) = (0u64, 0u64, 0u64);
    let mut out_bytes = [0u64; 3];
    let mut done = 0usize;
    for t in &tensors {
        let bytes = t.end - t.begin;
        total_bytes += bytes;
        total_params += t.shape.iter().product::<u64>();
        let Some((rows, cols)) = matrix(t).filter(|_| limit == 0 || done < limit) else {
            kept_bytes += bytes;
            out_bytes.iter_mut().for_each(|o| *o += bytes);
            continue;
        };
        let mut raw = vec![0u8; bytes as usize];
        file.seek(SeekFrom::Start(t.begin))?;
        file.read_exact(&mut raw)?;
        let mut scales = Vec::new();
        if let Some((b, e)) = t.scale {
            scales = vec![0u8; (e - b) as usize];
            file.seek(SeekFrom::Start(b))?;
            file.read_exact(&mut scales)?;
        }
        let values = source_f32(&raw, t, &scales);
        let errs: Vec<ErrSum> = KINDS.iter().map(|&k| tensor_error(&values, cols, k, threads)).collect();
        let (kind, block) = component(&t.name);
        let e = kinds.entry(kind.clone()).or_default();
        e.tensors += 1;
        e.params += (rows * cols) as u64;
        e.src_bytes += bytes;
        for (i, err) in errs.iter().enumerate() {
            e.err[i].add(*err);
            out_bytes[i] += (rows * KINDS[i].row_bytes(cols)) as u64;
            if err.rel_rmse() > e.worst[i] {
                e.worst[i] = err.rel_rmse();
                if i == 0 {
                    e.worst_name.clone_from(&t.name);
                }
            }
        }
        rows_out.push(json!({
            "name": t.name, "kind": kind, "block": block, "dtype": t.dtype, "shape": t.shape,
            "q4k": errs[0].rel_rmse(), "q5k": errs[1].rel_rmse(), "q6k": errs[2].rel_rmse(),
        }));
        done += 1;
        if done.is_multiple_of(25) {
            log(&format!("{done} tensors, {:.0} s, {}", started.elapsed().as_secs_f64(), t.name));
        }
    }
    let kind_rows: Vec<Value> = kinds
        .iter()
        .map(|(k, s)| {
            json!({
                "kind": k, "tensors": s.tensors, "params": s.params, "source_bytes": s.src_bytes,
                "q4k": s.err[0].rel_rmse(), "q5k": s.err[1].rel_rmse(), "q6k": s.err[2].rel_rmse(),
                "worst_q4k": s.worst[0], "worst_q4k_tensor": s.worst_name,
            })
        })
        .collect();
    Ok(json!({
        "schema": "ojon.3d_probe.v1",
        "source": path.to_string_lossy(),
        "tensors": tensors.len(),
        "probed_tensors": done,
        "params": total_params,
        "source_bytes": total_bytes,
        "kept_bytes": kept_bytes,
        "uniform_output_bytes": {"Q4_K": out_bytes[0], "Q5_K": out_bytes[1], "Q6_K": out_bytes[2]},
        "seconds": started.elapsed().as_secs_f64(),
        "kinds": kind_rows,
        "per_tensor": rows_out,
        "note": "weight-space error only; the geometry parity gate decides what ships",
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn component_names() {
        assert_eq!(component("blocks.7.self_attn.to_qkv.weight"), ("self_attn.to_qkv".into(), Some(7)));
        assert_eq!(component("decoder.up.3.conv.weight"), ("decoder.up".into(), None));
        assert_eq!(component("input_layer.weight"), ("input_layer".into(), None));
    }

    #[test]
    fn more_bits_means_less_error_and_threads_agree() {
        let cols = 512;
        let values: Vec<f32> = (0..cols * 37).map(|i| ((i as f32) * 0.61).sin() * (1.0 + (i % 7) as f32)).collect();
        let e: Vec<f64> = KINDS.iter().map(|&k| tensor_error(&values, cols, k, 3).rel_rmse()).collect();
        assert!(e[0] > e[1] && e[1] > e[2] && e[2] > 0.0, "{e:?}");
        assert!(e[0] < 0.1, "Q4_K error too large: {}", e[0]);
        let one = tensor_error(&values, cols, KQuant::Q5K, 1);
        let many = tensor_error(&values, cols, KQuant::Q5K, 5);
        assert!((one.err2 - many.err2).abs() < 1e-9 * one.err2.max(1.0));
    }

    #[test]
    fn zero_tensor_has_zero_error() {
        let values = vec![0f32; 256 * 4];
        assert_eq!(tensor_error(&values, 256, KQuant::Q4K, 2).rel_rmse(), 0.0);
    }
}
