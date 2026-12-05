//! Opt-in native GPU worker protocol. The CPU codec is the parity oracle.
//! GPU batches are bounded and never silently fall back to CPU.
use super::{
    decode_q5, invalid, scale_bits, PleEncoder, HEADS, ROW_BYTES, ROW_DIM, SOURCE_ROW_BYTES,
};
use std::{
    io::{self, Read, Write},
    path::Path,
    process::{Command, Stdio},
    time::Instant,
};

pub const MAX_GPU_BATCH_ROWS: usize = 32_768;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleGpuBackend {
    Cuda,
    Intel,
}

impl PleGpuBackend {
    fn tag(self) -> u32 {
        match self {
            Self::Cuda => 1,
            Self::Intel => 2,
        }
    }
}

/// Exact is the default. Sampling is explicitly experimental: unchecked
/// rows have not been proven equal to the frozen CPU encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleGpuVerification {
    Exact,
    Sampled { stride: usize },
}
impl PleGpuVerification {
    fn stride(self) -> io::Result<usize> {
        match self {
            Self::Exact => Ok(1),
            Self::Sampled { stride } if (2..=256).contains(&stride) => Ok(stride),
            _ => Err(invalid("GPU sampling stride must be 2..256")),
        }
    }
}

#[derive(Debug)]
pub struct PleGpuAudit {
    pub rows: usize,
    pub checked_rows: usize,
    pub mismatched_rows: usize,
    pub gpu_seconds: f64,
    pub cpu_seconds: f64,
    /// Output only when every selected reference comparison passes.
    /// Sampled results are experimental, not bitwise-certified.
    pub accepted_bytes: Option<Vec<u8>>,
}

fn append_floats(buf: &mut Vec<u8>, values: impl IntoIterator<Item = f32>) {
    for value in values {
        buf.extend(value.to_le_bytes());
    }
}

impl PleEncoder {
    /// Run a named GPU backend on one head of Q5_0 rows and compare every
    /// result with the frozen CPU encoder. This is a qualification path,
    /// not a production throughput claim.
    pub fn audit_gpu_q5_rows(
        &self,
        backend: PleGpuBackend,
        worker: &Path,
        head: usize,
        raw: &[u8],
    ) -> io::Result<PleGpuAudit> {
        self.encode_gpu_q5_rows(backend, worker, head, raw, PleGpuVerification::Exact)
    }

    pub fn encode_gpu_q5_rows(
        &self,
        backend: PleGpuBackend,
        worker: &Path,
        head: usize,
        raw: &[u8],
        verification: PleGpuVerification,
    ) -> io::Result<PleGpuAudit> {
        let stride = verification.stride()?;
        if head >= HEADS
            || raw.is_empty()
            || raw.len() % SOURCE_ROW_BYTES != 0
            || raw.len() / SOURCE_ROW_BYTES > MAX_GPU_BATCH_ROWS
            || !worker.is_file()
        {
            return Err(invalid("invalid GPU batch, head or worker"));
        }
        let rows = raw.len() / SOURCE_ROW_BYTES;
        // Versioned LE wire format: request + one fixed head's book/Gram +
        // decoded source rows with the exact CPU-initialized half scale.
        let mut input = Vec::with_capacity(16 + 109_184 + rows * 516);
        input.extend(b"KSPQGPU1");
        input.extend((rows as u32).to_le_bytes());
        input.extend(backend.tag().to_le_bytes());
        let groups = &self.decoder.groups[head * 32..(head + 1) * 32];
        for group in groups {
            input.extend((group.bits as u32).to_le_bytes());
        }
        for group in groups {
            for id in 0..64 {
                append_floats(
                    &mut input,
                    group.centers.get(id).copied().unwrap_or([0.0; 4]),
                );
            }
        }
        for metric in &self.metrics[head * 32..(head + 1) * 32] {
            append_floats(&mut input, metric.iter().copied());
        }
        append_floats(&mut input, self.head_gram(head).iter().copied());
        for j in 0..4 {
            for id in 0..16 {
                append_floats(
                    &mut input,
                    self.residual_center(head, j, id).iter().copied(),
                );
            }
        }
        for value in &self.residual_norms[head * 64..(head + 1) * 64] {
            input.extend(value.to_le_bytes());
        }
        debug_assert_eq!(input.len(), 16 + 109_184);
        for row in raw.chunks_exact(SOURCE_ROW_BYTES) {
            let x = decode_q5(row.try_into().expect("exact row length"));
            if x.iter().any(|v| !v.is_finite() || v.abs() > 1_048_064.0) {
                return Err(invalid("invalid GPU source row"));
            }
            let scale = scale_bits(
                (x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / ROW_DIM as f64).sqrt()
                    as f32,
            );
            append_floats(&mut input, x);
            input.extend(u32::from(scale).to_le_bytes());
        }
        let tick = Instant::now();
        let mut child = Command::new(worker)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()?;
        let result = (|| -> io::Result<Vec<u8>> {
            let mut stdin = child.stdin.take().ok_or_else(|| invalid("worker stdin"))?;
            // The native worker reads its entire request before writing a response.
            stdin.write_all(&input)?;
            drop(stdin);
            let stdout = child
                .stdout
                .take()
                .ok_or_else(|| invalid("worker stdout"))?;
            let expected = rows * ROW_BYTES;
            let mut output = Vec::with_capacity(expected);
            stdout
                .take((expected + 1) as u64)
                .read_to_end(&mut output)?;
            if output.len() != expected {
                return Err(invalid("GPU worker output length mismatch"));
            }
            if !child.wait()?.success() {
                return Err(invalid("GPU worker failed"));
            }
            Ok(output)
        })();
        if result.is_err() {
            let _ = child.kill();
            let _ = child.wait();
        }
        let gpu = result?;
        let gpu_seconds = tick.elapsed().as_secs_f64();
        let tick = Instant::now();
        let mut mismatched_rows = 0;
        let mut checked_rows = 0;
        for (i, (source, candidate)) in raw
            .chunks_exact(SOURCE_ROW_BYTES)
            .zip(gpu.chunks_exact(ROW_BYTES))
            .enumerate()
        {
            let mut decoded = [0.0; ROW_DIM];
            self.decoder.decode(head, candidate, &mut decoded)?;
            if i % stride == 0 || i + 1 == rows {
                let x = decode_q5(source.try_into().expect("exact row length"));
                let reference = self.encode(head, &x)?;
                checked_rows += 1;
                mismatched_rows += usize::from(candidate != reference);
            }
        }
        Ok(PleGpuAudit {
            rows,
            checked_rows,
            mismatched_rows,
            gpu_seconds,
            cpu_seconds: tick.elapsed().as_secs_f64(),
            accepted_bytes: (mismatched_rows == 0).then_some(gpu),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sampling_is_bounded_and_explicit() {
        assert_eq!(PleGpuVerification::Exact.stride().unwrap(), 1);
        for n in [0, 1, 257, usize::MAX] {
            assert!(PleGpuVerification::Sampled { stride: n }.stride().is_err());
        }
        assert_eq!(
            PleGpuVerification::Sampled { stride: 128 }
                .stride()
                .unwrap(),
            128
        );
        assert_ne!(PleGpuBackend::Cuda.tag(), PleGpuBackend::Intel.tag());
    }
}
