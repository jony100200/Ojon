//! Whole-tensor W4A8/W6A8 quantization: one codebook decision per tensor, then rows in parallel.

use super::codebook;
use super::levels::uniform6;
use super::numeric::decode;
use super::quantize::{
    quantize_row_with_scratch, rotate_row, Bits, RotDtype, RowScratch, CONVROT, GROUP,
};

pub(super) const CODEBOOK_SAMPLE_ELEMS: usize = 1 << 22;

/// Shared quantization policy; copied by value, no heap allocation.
#[derive(Clone, Copy)]
pub(super) struct Options {
    pub bits: Bits,
    pub threads: usize,
    pub refine: bool,
}

#[derive(Clone, Copy)]
struct RowKernel<'a> {
    k: usize,
    bits: Bits,
    table: &'a [f32],
    dtype: Option<RotDtype>,
    refine: bool,
}

struct OutputSlices<'a> {
    q: &'a mut [u8],
    s: &'a mut [u8],
    c: &'a mut [f32],
}

pub struct Packed {
    pub qdata: Vec<u8>,
    pub s_rel: Vec<u8>,
    pub s_channel: Vec<f32>,
    /// 4-bit only: the 16-entry table stored as `weight_codebook`.
    pub codebook: Option<Vec<f32>>,
    pub codebook_fitted: bool,
}

pub fn check_shape(n: usize, k: usize, bits: Bits) -> Result<(), String> {
    if n == 0 || k == 0 || !k.is_multiple_of(GROUP) || !k.is_multiple_of(CONVROT) {
        return Err(format!(
            "K={k} must be divisible by {GROUP} and the ConvRot group {CONVROT}"
        ));
    }
    if bits == Bits::Six && !k.is_multiple_of(32) {
        return Err(format!("6-bit storage needs K divisible by 32, got {k}"));
    }
    Ok(())
}

pub(super) fn rot_dtype(dtype: &str) -> RotDtype {
    match dtype {
        "BF16" => RotDtype::Bf16,
        "F16" => RotDtype::F16,
        _ => RotDtype::F32,
    }
}

fn load_row(src: &[u8], width: usize, dtype: &str, r: usize, k: usize, out: &mut [f32]) {
    let base = r * k * width;
    for (c, v) in out.iter_mut().enumerate() {
        *v = decode(dtype, &src[base + c * width..base + (c + 1) * width]);
    }
}

/// Evenly strided rows, like `torch.linspace(0, n-1, max_rows).long()`.
pub(super) fn sample_rows(n: usize, k: usize) -> Vec<usize> {
    let max_rows = (CODEBOOK_SAMPLE_ELEMS / k.max(1)).max(1);
    if n <= max_rows {
        return (0..n).collect();
    }
    let step = (n - 1) as f32 / (max_rows - 1).max(1) as f32;
    (0..max_rows)
        .map(|i| ((i as f32 * step) as usize).min(n - 1))
        .collect()
}

fn choose_table(src: &[u8], width: usize, dtype: &str, n: usize, k: usize) -> codebook::Choice {
    let mut row = vec![0f32; k];
    let mut scratch = vec![0f32; CONVROT];
    let mut normalized = Vec::new();
    for r in sample_rows(n, k) {
        load_row(src, width, dtype, r, k, &mut row);
        rotate_row(&mut row, rot_dtype(dtype), &mut scratch);
        for g in row.chunks(GROUP) {
            let amax = g.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-8);
            normalized.extend(g.iter().map(|v| v / amax));
        }
    }
    codebook::choose(&normalized)
}

/// Quantize an [n, k] floating tensor given as raw little-endian bytes of `dtype`.
pub fn quantize_matrix(
    src: &[u8],
    dtype: &str,
    n: usize,
    k: usize,
    bits: Bits,
    threads: usize,
) -> Result<Packed, String> {
    check_shape(n, k, bits)?;
    let width = super::numeric::source_width(dtype)
        .ok_or_else(|| format!("unsupported source dtype {dtype}"))?;
    if n.checked_mul(k).and_then(|x| x.checked_mul(width)) != Some(src.len()) {
        return Err("tensor byte size does not match its shape".into());
    }
    let (table, codebook, fitted) = match bits {
        Bits::Six => (uniform6(), None, false),
        Bits::Four => {
            let c = choose_table(src, width, dtype, n, k);
            (c.table.clone(), Some(c.table), c.fitted)
        }
    };
    quantize_with_table_mode(
        src,
        dtype,
        [n, k],
        Options {
            bits,
            threads,
            refine: false,
        },
        &table,
        codebook,
        fitted,
    )
}

/// Quantize a bounded row batch with the tensor-wide codebook.
pub(super) fn quantize_with_table_mode(
    src: &[u8],
    dtype: &str,
    [n, k]: [usize; 2],
    Options {
        bits,
        threads,
        refine,
    }: Options,
    table: &[f32],
    codebook: Option<Vec<f32>>,
    fitted: bool,
) -> Result<Packed, String> {
    check_shape(n, k, bits)?;
    let width = super::numeric::source_width(dtype)
        .ok_or_else(|| format!("unsupported source dtype {dtype}"))?;
    if n.checked_mul(k).and_then(|x| x.checked_mul(width)) != Some(src.len()) {
        return Err("tensor byte size does not match its shape".into());
    }
    let row_bytes = k * bits.count() / 8;
    let groups = k / GROUP;
    let mut qdata = vec![0u8; n * row_bytes];
    let mut s_rel = vec![0u8; n * groups];
    let mut s_channel = vec![0f32; n];
    quantize_rows_into(
        n,
        RowKernel {
            k,
            bits,
            table,
            dtype: Some(rot_dtype(dtype)),
            refine,
        },
        threads,
        OutputSlices {
            q: &mut qdata,
            s: &mut s_rel,
            c: &mut s_channel,
        },
        |r, row| load_row(src, width, dtype, r, k, row),
    );
    Ok(Packed {
        qdata,
        s_rel,
        s_channel,
        codebook,
        codebook_fitted: fitted,
    })
}

/// Quantize into caller-owned batch storage. None means the source already uses target ConvRot.
fn quantize_rows_into(
    n: usize,
    RowKernel {
        k,
        bits,
        table,
        dtype,
        refine,
    }: RowKernel<'_>,
    threads: usize,
    OutputSlices {
        q: qdata,
        s: s_rel,
        c: s_channel,
    }: OutputSlices<'_>,
    load: impl Fn(usize, &mut [f32]) + Sync,
) {
    let row_bytes = k * bits.count() / 8;
    let groups = k / GROUP;
    let per = n.div_ceil(threads.max(1));
    std::thread::scope(|scope| {
        let load = &load;
        let parts = qdata
            .chunks_mut(per * row_bytes)
            .zip(s_rel.chunks_mut(per * groups))
            .zip(s_channel.chunks_mut(per));
        for (t, ((q, s), c)) in parts.enumerate() {
            scope.spawn(move || {
                let mut row = vec![0f32; k];
                let mut scratch = vec![0f32; CONVROT];
                let mut quant_scratch = RowScratch::new(k, table.len());
                for (i, ch) in c.iter_mut().enumerate() {
                    load(t * per + i, &mut row);
                    if let Some(dtype) = dtype {
                        rotate_row(&mut row, dtype, &mut scratch);
                    }
                    *ch = quantize_row_with_scratch(
                        &row,
                        table,
                        bits,
                        &mut q[i * row_bytes..(i + 1) * row_bytes],
                        &mut s[i * groups..(i + 1) * groups],
                        refine,
                        &mut quant_scratch,
                    );
                }
            });
        }
    });
}

use std::sync::{mpsc, Arc};

struct WorkerScratch {
    row: Vec<f32>,
    rotation: Vec<f32>,
    quant: RowScratch,
}
impl WorkerScratch {
    fn new(k: usize, table_len: usize) -> Self {
        Self {
            row: vec![0.; k],
            rotation: vec![0.; CONVROT],
            quant: RowScratch::new(k, table_len),
        }
    }
    fn run(
        &mut self,
        input: &[f32],
        RowKernel {
            k,
            bits,
            table,
            dtype,
            refine,
        }: RowKernel<'_>,
        OutputSlices { q, s, c }: OutputSlices<'_>,
    ) {
        let row_bytes = k * bits.count() / 8;
        let groups = k / GROUP;
        for (i, (original, ch)) in input.chunks_exact(k).zip(c.iter_mut()).enumerate() {
            let row = if let Some(dtype) = dtype {
                self.row.copy_from_slice(original);
                rotate_row(&mut self.row, dtype, &mut self.rotation);
                &self.row[..]
            } else {
                original
            };
            *ch = quantize_row_with_scratch(
                row,
                table,
                bits,
                &mut q[i * row_bytes..(i + 1) * row_bytes],
                &mut s[i * groups..(i + 1) * groups],
                refine,
                &mut self.quant,
            );
        }
    }
}
#[derive(Default)]
struct WorkerOutput {
    q: Vec<u8>,
    s: Vec<u8>,
    c: Vec<f32>,
}
struct Work {
    input: Arc<Vec<f32>>,
    start: usize,
    count: usize,
    output: WorkerOutput,
}
struct Worker {
    tx: Option<mpsc::SyncSender<Work>>,
    rx: mpsc::Receiver<WorkerOutput>,
    output: Option<WorkerOutput>,
    thread: Option<std::thread::JoinHandle<()>>,
}
impl Drop for Worker {
    fn drop(&mut self) {
        self.tx.take(); // disconnect even if an earlier worker failed
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
/// One pool per tensor. Each worker retains its scratch and output capacity
/// between batches; the caller owns the only decoded batch. The single-worker
/// path executes inline, with no thread or message overhead.
pub(super) struct BatchWorkers {
    k: usize,
    bits: Bits,
    table: Arc<[f32]>,
    dtype: Option<RotDtype>,
    refine: bool,
    local: Option<WorkerScratch>,
    workers: Vec<Worker>,
}
impl BatchWorkers {
    pub(super) fn new(
        k: usize,
        bits: Bits,
        threads: usize,
        table: &[f32],
        dtype: Option<RotDtype>,
        refine: bool,
        capacity: usize,
    ) -> std::io::Result<Self> {
        let count = threads.max(1).min(capacity);
        let table: Arc<[f32]> = Arc::from(table);
        let mut workers = Vec::with_capacity(if count > 1 { count } else { 0 });
        for _ in 0..if count > 1 { count } else { 0 } {
            let (tx, rx) = mpsc::sync_channel::<Work>(1);
            let (done, out) = mpsc::sync_channel::<WorkerOutput>(1);
            let lut = Arc::clone(&table);
            let thread = std::thread::Builder::new().spawn(move || {
                let mut scratch = WorkerScratch::new(k, lut.len());
                while let Ok(Work {
                    input,
                    start,
                    count,
                    mut output,
                }) = rx.recv()
                {
                    output.q.resize(count * k * bits.count() / 8, 0);
                    output.s.resize(count * k / GROUP, 0);
                    output.c.resize(count, 0.);
                    scratch.run(
                        &input[start * k..(start + count) * k],
                        RowKernel {
                            k,
                            bits,
                            table: &lut,
                            dtype,
                            refine,
                        },
                        OutputSlices {
                            q: &mut output.q,
                            s: &mut output.s,
                            c: &mut output.c,
                        },
                    );
                    drop(input); // release before notifying the producer
                    if done.send(output).is_err() {
                        break;
                    }
                }
            })?;
            workers.push(Worker {
                tx: Some(tx),
                rx: out,
                output: Some(WorkerOutput::default()),
                thread: Some(thread),
            });
        }
        Ok(Self {
            k,
            bits,
            table: Arc::clone(&table),
            dtype,
            refine,
            local: (count <= 1).then(|| WorkerScratch::new(k, table.len())),
            workers,
        })
    }
    pub(super) fn run(
        &mut self,
        input: &Arc<Vec<f32>>,
        count: usize,
        q: &mut [u8],
        s: &mut [u8],
        c: &mut [f32],
    ) -> std::io::Result<()> {
        if let Some(local) = self.local.as_mut() {
            local.run(
                &input[..count * self.k],
                RowKernel {
                    k: self.k,
                    bits: self.bits,
                    table: &self.table,
                    dtype: self.dtype,
                    refine: self.refine,
                },
                OutputSlices { q, s, c },
            );
            return Ok(());
        }
        let per = count.div_ceil(self.workers.len());
        let active = count.div_ceil(per);
        let failed = || std::io::Error::other("quantization worker disconnected");
        for (i, w) in self.workers[..active].iter_mut().enumerate() {
            let start = i * per;
            w.tx.as_ref()
                .ok_or_else(failed)?
                .send(Work {
                    input: Arc::clone(input),
                    start,
                    count: per.min(count - start),
                    output: w.output.take().ok_or_else(failed)?,
                })
                .map_err(|_| failed())?;
        }
        let rb = self.k * self.bits.count() / 8;
        let groups = self.k / GROUP;
        for (i, w) in self.workers[..active].iter_mut().enumerate() {
            let output = w.rx.recv().map_err(|_| failed())?;
            let start = i * per;
            let end = start + output.c.len();
            q[start * rb..end * rb].copy_from_slice(&output.q);
            s[start * groups..end * groups].copy_from_slice(&output.s);
            c[start..end].copy_from_slice(&output.c);
            w.output = Some(output);
        }
        Ok(())
    }
}

#[cfg(test)]
mod worker_tests {
    use super::*;
    #[test]
    fn persistent_workers_match_scoped_batches() {
        let k = 256;
        let cap = 19;
        let input: Arc<Vec<f32>> = Arc::new(
            (0..cap * k)
                .map(|i| ((i * 37 % 997) as f32 - 499.) / 499.)
                .collect(),
        );
        for bits in [Bits::Four, Bits::Six] {
            let table = if bits == Bits::Four {
                super::super::levels::FIXED_LUT.to_vec()
            } else {
                uniform6()
            };
            for dtype in [None, Some(RotDtype::F32)] {
                for threads in [1, 3] {
                    let mut pool =
                        BatchWorkers::new(k, bits, threads, &table, dtype, true, cap).unwrap();
                    for n in [19, 7, 1, 19] {
                        let mut q = vec![0; n * k * bits.count() / 8];
                        let mut s = vec![0; n * k / GROUP];
                        let mut c = vec![0.; n];
                        let mut oq = q.clone();
                        let mut os = s.clone();
                        let mut oc = c.clone();
                        quantize_rows_into(
                            n,
                            RowKernel {
                                k,
                                bits,
                                table: &table,
                                dtype,
                                refine: true,
                            },
                            threads,
                            OutputSlices {
                                q: &mut oq,
                                s: &mut os,
                                c: &mut oc,
                            },
                            |r, row| row.copy_from_slice(&input[r * k..(r + 1) * k]),
                        );
                        pool.run(&input, n, &mut q, &mut s, &mut c).unwrap();
                        assert_eq!((q, s, c), (oq, os, oc));
                        assert_eq!(Arc::strong_count(&input), 1);
                    }
                }
            }
        }
    }
}
