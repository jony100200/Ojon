//! Bounded encoding of one contiguous range of Q5_0 PLE rows into a raw PQ25
//! payload file. Shared by the `ojon_ple_encode` command and the desktop app,
//! so both publish exactly the same bytes under the same checks.
use super::{invalid, PleEncoder, PleGpuBackend, PleGpuVerification, HEADS, ROW_BYTES, MAX_GPU_BATCH_ROWS};
use crate::gguf::{inspect_gguf, inspect_gguf_tensors};
use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::Instant,
};

/// Bytes of one Q5_0 source row (four 22-byte blocks of 32 values).
pub const PLE_SOURCE_ROW_BYTES: u64 = 88;
/// Largest row count one request may encode.
pub const MAX_ENCODE_ROWS: usize = 8 * MAX_GPU_BATCH_ROWS;
const BASE_BOOK_BYTES: usize = 197_128;
const RESIDUAL_BOOK_BYTES: usize = 65_552;
const GRAM_BYTES: usize = HEADS * 128 * 128 * 4;
const PLE_NAME: &str = "per_layer_token_embd.weight";

/// Where the Q5_0 per-layer embedding table sits inside a GGUF.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleSourceTable {
    pub architecture: Option<String>,
    /// Absolute byte offset of the first row in the file.
    pub offset: u64,
    /// Number of 128-value rows in the table.
    pub rows: u64,
}

/// Locate the Q5_0 PLE table of a GGUF without reading any weights.
pub fn locate_ple_q5_table(source: &Path) -> io::Result<PleSourceTable> {
    let summary = inspect_gguf(source)?;
    let tensors = inspect_gguf_tensors(source)?;
    let table = tensors
        .iter()
        .find(|t| t.name == PLE_NAME)
        .ok_or_else(|| invalid("this GGUF has no per_layer_token_embd (PLE) table"))?;
    if table.storage_type != 6 || table.shape.first() != Some(&128) {
        return Err(invalid(
            "the PLE table must be stored as Q5_0 rows of 128 values (recompress it to Q5_0 first)",
        ));
    }
    let offset = summary
        .data_offset
        .checked_add(table.relative_offset)
        .ok_or_else(|| invalid("PLE offset overflow"))?;
    let rows = table.elements / 128;
    let end = rows
        .checked_mul(PLE_SOURCE_ROW_BYTES)
        .and_then(|n| n.checked_add(offset))
        .ok_or_else(|| invalid("PLE size overflow"))?;
    if end > summary.file_bytes {
        return Err(invalid("PLE table is truncated in this file"));
    }
    Ok(PleSourceTable { architecture: summary.architecture, offset, rows })
}

fn read_exact_size(path: &Path, size: usize, what: &str) -> io::Result<Vec<u8>> {
    let file = File::open(path)?;
    let mut bytes = Vec::with_capacity(size);
    file.take((size + 1) as u64).read_to_end(&mut bytes)?;
    if bytes.len() != size {
        return Err(invalid(&format!("{what} size mismatch (expected {size} bytes)")));
    }
    Ok(bytes)
}

/// Build the encoder from the three dictionary files; validates every header.
pub fn load_ple_encoder(base_book: &Path, residual_book: &Path, gram: &Path) -> io::Result<PleEncoder> {
    let base = read_exact_size(base_book, BASE_BOOK_BYTES, "base book")?;
    let residual = read_exact_size(residual_book, RESIDUAL_BOOK_BYTES, "residual book")?;
    let gram_bytes = read_exact_size(gram, GRAM_BYTES, "projection Gram")?;
    let gram: Vec<f32> = gram_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect();
    PleEncoder::from_books(&base, &residual, &gram)
}

/// One bounded encoding request.
#[derive(Clone, Debug, PartialEq)]
pub struct PleEncodeJob {
    /// None encodes on the CPU reference; Some names a GPU backend and its worker program.
    pub gpu: Option<(PleGpuBackend, PathBuf)>,
    pub verification: PleGpuVerification,
    pub source: PathBuf,
    /// Absolute byte offset of the first source row.
    pub offset: u64,
    pub head: usize,
    pub rows: usize,
    pub output: PathBuf,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PleEncodeReport {
    pub bytes: u64,
    pub checked_rows: usize,
    pub seconds: f64,
}

impl PleEncodeJob {
    /// Checks that need no dictionaries: range, head, output.
    pub fn validate(&self) -> io::Result<()> {
        if self.head >= HEADS || self.rows == 0 || self.rows > MAX_ENCODE_ROWS {
            return Err(invalid("invalid head or batch row count (1..262144)"));
        }
        if self.output.exists() {
            return Err(invalid("output already exists"));
        }
        let bytes = (self.rows as u64) * PLE_SOURCE_ROW_BYTES;
        let len = fs::metadata(&self.source)?.len();
        if self.offset.checked_add(bytes).ok_or_else(|| invalid("offset overflow"))? > len {
            return Err(invalid("source range out of bounds"));
        }
        if let Some((_, worker)) = &self.gpu {
            if !worker.is_file() {
                return Err(invalid("GPU worker program not found"));
            }
        } else if self.verification != PleGpuVerification::Exact {
            return Err(invalid("sampling is an explicit GPU-only experimental option"));
        }
        Ok(())
    }
}

/// Encode the range, then publish it atomically (no overwrite, readback checked).
/// `cancelled` is polled between bounded batches; nothing is published on cancel.
pub fn encode_ple_range(
    encoder: &PleEncoder,
    job: &PleEncodeJob,
    mut log: impl FnMut(&str),
    cancelled: impl Fn() -> bool,
) -> io::Result<PleEncodeReport> {
    let start = Instant::now();
    job.validate()?;
    let mut file = File::open(&job.source)?;
    file.seek(SeekFrom::Start(job.offset))?;
    let mut payload = Vec::with_capacity(job.rows * ROW_BYTES);
    let mut total_checked = 0;
    let (mut gpu_seconds, mut verification_seconds) = (0.0, 0.0);
    let tick = Instant::now();
    let mut remaining = job.rows;
    while remaining > 0 {
        if cancelled() {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "PQ25 encoding cancelled; nothing was written"));
        }
        let count = remaining.min(MAX_GPU_BATCH_ROWS);
        let mut raw = vec![0u8; count * PLE_SOURCE_ROW_BYTES as usize];
        file.read_exact(&mut raw)?;
        if let Some((gpu, worker)) = &job.gpu {
            let audit = encoder.encode_gpu_q5_rows(*gpu, worker, job.head, &raw, job.verification)?;
            log(&format!("GPU_AUDIT backend={} head={} rows={} checked_rows={} mismatched_rows={} gpu_wall_s={:.6} verification_s={:.6}",
                backend_name(Some(*gpu)), job.head, audit.rows, audit.checked_rows, audit.mismatched_rows, audit.gpu_seconds, audit.cpu_seconds));
            total_checked += audit.checked_rows;
            gpu_seconds += audit.gpu_seconds;
            verification_seconds += audit.cpu_seconds;
            payload.extend(audit.accepted_bytes.ok_or_else(|| invalid("GPU parity failed; no output published"))?);
        } else {
            encoder.encode_q5_rows(job.head, count as u64, &mut &raw[..], &mut payload)?;
        }
        remaining -= count;
        log(&format!("PQ25 rows encoded: {} of {}", job.rows - remaining, job.rows));
    }
    let backend = backend_name(job.gpu.as_ref().map(|g| g.0));
    if job.gpu.is_some() {
        log(&format!("GPU_BATCH_SUMMARY rows={} checked_rows={total_checked} gpu_wall_s={gpu_seconds:.6} verification_s={verification_seconds:.6}", job.rows));
    } else {
        log(&format!("CPU_ENCODE head={} rows={} seconds={:.6}", job.head, job.rows, tick.elapsed().as_secs_f64()));
    }
    if payload.len() != job.rows * ROW_BYTES {
        return Err(invalid("unexpected packed payload length"));
    }
    if cancelled() {
        return Err(io::Error::new(io::ErrorKind::Interrupted, "PQ25 encoding cancelled; nothing was written"));
    }
    publish(&job.output, &payload)?;
    if job.verification == PleGpuVerification::Exact {
        log(&format!("ENCODE_VERIFIED backend={backend} bytes={}", payload.len()));
    } else {
        log(&format!("ENCODE_EXPERIMENTAL_SAMPLED backend={backend} bytes={}", payload.len()));
    }
    let seconds = start.elapsed().as_secs_f64();
    log(&format!("ENCODE_WALL rows={} seconds={seconds:.6}", job.rows));
    Ok(PleEncodeReport { bytes: payload.len() as u64, checked_rows: if job.gpu.is_some() { total_checked } else { job.rows }, seconds })
}

pub fn backend_name(gpu: Option<PleGpuBackend>) -> &'static str {
    match gpu {
        None => "cpu",
        Some(PleGpuBackend::Cuda) => "cuda",
        Some(PleGpuBackend::Intel) => "intel",
    }
}

/// Atomic no-clobber publication via same-directory hard link.
fn publish(output: &Path, payload: &[u8]) -> io::Result<()> {
    let mut tmp = output.as_os_str().to_os_string();
    tmp.push(".partial");
    let tmp = Path::new(&tmp);
    let mut file = OpenOptions::new().create_new(true).write(true).open(tmp)?;
    let write_result = (|| -> io::Result<()> {
        file.write_all(payload)?;
        file.sync_all()
    })();
    drop(file);
    if let Err(e) = write_result {
        let _ = fs::remove_file(tmp);
        return Err(e);
    }
    match fs::read(tmp) {
        Ok(readback) if readback == payload => {}
        Ok(_) => {
            let _ = fs::remove_file(tmp);
            return Err(invalid("packed readback mismatch"));
        }
        Err(e) => {
            let _ = fs::remove_file(tmp);
            return Err(e);
        }
    }
    if let Err(e) = fs::hard_link(tmp, output) {
        let _ = fs::remove_file(tmp);
        return Err(e);
    }
    fs::remove_file(tmp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_encode_matches_streaming_encoder_and_never_overwrites() {
        let (base, residual) = crate::quant::ple::tests::books();
        let mut gram = vec![0.0f32; HEADS * 128 * 128];
        for h in 0..HEADS {
            for j in 0..128 {
                gram[(h * 128 + j) * 128 + j] = 1.0;
            }
        }
        let dir = std::env::temp_dir().join(format!("ojon_ple_range_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let (bp, rp, gp) = (dir.join("base.bin"), dir.join("residual.bin"), dir.join("gram.bin"));
        fs::write(&bp, &base).unwrap();
        fs::write(&rp, &residual).unwrap();
        fs::write(&gp, gram.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        let encoder = load_ple_encoder(&bp, &rp, &gp).unwrap();
        let mut source = vec![7u8; 16];
        for _ in 0..3 {
            let mut row = [0u8; 88];
            for block in row.as_chunks_mut::<22>().0 {
                block[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
                block[2..6].fill(0xff);
            }
            source.extend(row);
        }
        let src = dir.join("source.bin");
        fs::write(&src, &source).unwrap();
        let job = PleEncodeJob { gpu: None, verification: PleGpuVerification::Exact, source: src.clone(),
            offset: 16, head: 0, rows: 3, output: dir.join("out.raw") };
        let mut lines = Vec::new();
        let report = encode_ple_range(&encoder, &job, |l| lines.push(l.to_owned()), || false).unwrap();
        assert_eq!(report.bytes, 75);
        let mut expected = Vec::new();
        encoder.encode_q5_rows(0, 3, &mut &source[16..], &mut expected).unwrap();
        assert_eq!(fs::read(&job.output).unwrap(), expected);
        assert!(lines.iter().any(|l| l.starts_with("ENCODE_VERIFIED backend=cpu")));
        assert!(encode_ple_range(&encoder, &job, |_| {}, || false).is_err(), "never overwrites");
        let cancelled = PleEncodeJob { output: dir.join("cancel.raw"), ..job.clone() };
        assert!(encode_ple_range(&encoder, &cancelled, |_| {}, || true).is_err());
        assert!(!cancelled.output.exists());
        let past_end = PleEncodeJob { output: dir.join("x.raw"), rows: 4, ..job };
        assert!(past_end.validate().is_err());
        assert!(load_ple_encoder(&rp, &bp, &gp).is_err());
        let _ = fs::remove_dir_all(&dir);
    }
}
