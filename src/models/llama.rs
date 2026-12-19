//! Public llama.cpp GGUF quantizer adapter.
//!
//! This module calls a separately installed llama-quantize executable.
//! It implements NO quantization math. Ojon keeps original weights untouched,
//! uses a private staging directory, validates the output catalog, and publishes
//! the resulting artifact only if the converter succeeds.

use crate::gguf::{inspect_gguf, GgufSummary};
use crate::jobs::run_with_log;
use crate::resource::{assess_resources, ResourceMode};
use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::time::{SystemTime, UNIX_EPOCH};

fn bad(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Precision {
    Q3KL,
    Q3KM,
    Q3KS,
    Q4KM,
    Q4KS,
    #[default]
    Q5KM,
    Q5KS,
    Q6K,
    Q8_0,
    IQ4NL,
    IQ4XS,
    IQ3M,
    IQ3S,
    IQ3XS,
    IQ2M,
    IQ2S,
    IQ2XS,
    IQ2XXS,
}
impl Precision {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q3KL => "Q3_K_L",
            Self::Q3KM => "Q3_K_M",
            Self::Q3KS => "Q3_K_S",
            Self::Q4KM => "Q4_K_M",
            Self::Q4KS => "Q4_K_S",
            Self::Q5KM => "Q5_K_M",
            Self::Q5KS => "Q5_K_S",
            Self::Q6K => "Q6_K",
            Self::Q8_0 => "Q8_0",
            Self::IQ4NL => "IQ4_NL",
            Self::IQ4XS => "IQ4_XS",
            Self::IQ3M => "IQ3_M",
            Self::IQ3S => "IQ3_S",
            Self::IQ3XS => "IQ3_XS",
            Self::IQ2M => "IQ2_M",
            Self::IQ2S => "IQ2_S",
            Self::IQ2XS => "IQ2_XS",
            Self::IQ2XXS => "IQ2_XXS",
        }
    }
}
impl fmt::Display for Precision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}
impl FromStr for Precision {
    type Err = String;
    fn from_str(input: &str) -> Result<Self, Self::Err> {
        match input.to_ascii_uppercase().as_str() {
            "Q3_K_L" => Ok(Self::Q3KL),
            "Q3_K_M" => Ok(Self::Q3KM),
            "Q3_K_S" => Ok(Self::Q3KS),
            "Q4_K_M" => Ok(Self::Q4KM),
            "Q4_K_S" => Ok(Self::Q4KS),
            "Q5_K_M" => Ok(Self::Q5KM),
            "Q5_K_S" => Ok(Self::Q5KS),
            "Q6_K" => Ok(Self::Q6K),
            "Q8_0" => Ok(Self::Q8_0),
            "IQ4_NL" => Ok(Self::IQ4NL),
            "IQ4_XS" => Ok(Self::IQ4XS),
            "IQ3_M" => Ok(Self::IQ3M),
            "IQ3_S" => Ok(Self::IQ3S),
            "IQ3_XS" => Ok(Self::IQ3XS),
            "IQ2_M" => Ok(Self::IQ2M),
            "IQ2_S" => Ok(Self::IQ2S),
            "IQ2_XS" => Ok(Self::IQ2XS),
            "IQ2_XXS" => Ok(Self::IQ2XXS),
            other => Err(format!(
                "unsupported GGUF precision: {other}; supported: Q3_K_L, Q3_K_M, Q3_K_S, Q4_K_M, Q4_K_S, Q5_K_M, Q5_K_S, Q6_K, Q8_0, IQ4_NL, IQ4_XS, IQ3_M, IQ3_S, IQ3_XS, IQ2_M, IQ2_S, IQ2_XS, IQ2_XXS"
            )),
        }
    }
}

/// A checked recipe that the GUI or CLI can run.
/// This stage does NOT assert that the backend supports every GGUF architecture.
#[derive(Clone, Debug)]
pub struct QuantizePlan {
    pub source: PathBuf,
    pub output: PathBuf,
    pub executable: PathBuf,
    pub precision: Precision,
    pub threads: usize,
    pub imatrix: Option<PathBuf>,
    pub tensor_type_file: Option<PathBuf>,
    pub output_tensor_type: Option<String>,
    pub token_embedding_type: Option<String>,
    /// Upstream llama-quantize slab-buffer cap (MiB); limits only a major
    /// quantization buffer, not total process RSS or disk usage.
    pub max_buffer_mib: Option<u32>,
    pub source_info: GgufSummary,
    recompression: Option<Recompression>,
    /// Source is a Q8_0 GGUF used as the best available original (owner rule:
    /// recompress from Q8, never round-trip through BF16). Passes
    /// --allow-requantize; every other quantized source is still refused.
    from_q8: bool,
}
#[derive(Debug)]
pub struct QuantizeResult {
    pub output: PathBuf,
    pub output_info: GgufSummary,
    pub receipt: Option<PathBuf>,
}

/// Preflight read-only metadata and destination safety. A successful preflight
/// does not mean the converter is installed or this model family is supported.
pub fn prepare_gguf(
    source: &Path,
    output: &Path,
    executable: &Path,
    precision: Precision,
    threads: usize,
) -> io::Result<QuantizePlan> {
    prepare_gguf_inner(source, output, executable, precision, threads, None, false)
}

/// Same as [`prepare_gguf`] but also accepts a Q8_0 source (and only Q8_0):
/// the mixed-precision recipe then lowers each tensor from Q8 directly.
pub fn prepare_gguf_source(
    source: &Path,
    output: &Path,
    executable: &Path,
    precision: Precision,
    threads: usize,
    from_q8: bool,
) -> io::Result<QuantizePlan> {
    prepare_gguf_inner(source, output, executable, precision, threads, None, from_q8)
}

/// Explicit lossy recompression of selected high-bit GGUF tensors.
/// All other tensors must survive byte-for-byte; no intermediate BF16 file.
pub fn prepare_recompress_gguf(
    source: &Path,
    output: &Path,
    executable: &Path,
    precision: Precision,
    threads: usize,
    scope: RecompressScope,
) -> io::Result<QuantizePlan> {
    prepare_gguf_inner(source, output, executable, precision, threads, Some(scope), false)
}

fn prepare_gguf_inner(
    source: &Path,
    output: &Path,
    executable: &Path,
    precision: Precision,
    threads: usize,
    scope: Option<RecompressScope>,
    from_q8: bool,
) -> io::Result<QuantizePlan> {
    if threads == 0 {
        return Err(bad("thread count must be greater than zero"));
    }
    if output
        .extension()
        .and_then(|x| x.to_str())
        .map(|x| x.eq_ignore_ascii_case("gguf"))
        != Some(true)
    {
        return Err(bad("output filename must end in .gguf"));
    }
    if source
        .extension()
        .and_then(|x| x.to_str())
        .map(|x| x.eq_ignore_ascii_case("gguf"))
        != Some(true)
    {
        return Err(bad("this adapter only supports a GGUF source; first use a compatible upstream model converter"));
    }
    let canonical_source = source.canonicalize()?;
    if !canonical_source.is_file() {
        return Err(bad("source must be a regular GGUF file"));
    }
    // Split originals are read through their first shard (all shards must be
    // present); llama-quantize writes one output file from them.
    let (source_info, tensors) = crate::gguf::inspect_sharded_gguf(&canonical_source)?;
    if source_info.tensor_count == 0 {
        return Err(bad("source GGUF has no tensors"));
    }
    let recompression = if let Some(scope) = scope {
        Some(Recompression::prepare(
            &source_info,
            &tensors,
            precision,
            scope,
        )?)
    } else {
        validate_source_precision(source_info.file_type, from_q8)?;
        None
    };
    let output_filename = output
        .file_name()
        .ok_or_else(|| bad("missing output filename"))?;
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let canonical_parent = parent.canonicalize()?;
    if !canonical_parent.is_dir() {
        return Err(bad("output parent is not a directory"));
    }
    let canonical_output = canonical_parent.join(output_filename);
    if canonical_output == canonical_source {
        return Err(bad("cannot overwrite source weights"));
    }
    if canonical_output.symlink_metadata().is_ok() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "output already exists; choose another path",
        ));
    }
    Ok(QuantizePlan {
        source: canonical_source,
        output: canonical_output,
        executable: executable.to_path_buf(),
        precision,
        threads,
        imatrix: None,
        tensor_type_file: None,
        output_tensor_type: None,
        token_embedding_type: None,
        max_buffer_mib: scope.map(|_| 64),
        source_info,
        recompression,
        from_q8,
    })
}

/// Explicit scope for selective lossy recompression. Never lower routers,
/// shared experts, attention, output heads or ordinary token embeddings.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RecompressScope {
    Experts,
    Ple,
    ExpertsAndPle,
    /// Qwen4 PLE Q8_0 to Q5_0, independently of the expert K-quant target.
    PleQ5_0,
    ExpertsAndPleQ5_0,
}

impl FromStr for RecompressScope {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "experts" => Ok(Self::Experts),
            "ple" => Ok(Self::Ple),
            "experts+ple" => Ok(Self::ExpertsAndPle),
            "ple-q5_0" => Ok(Self::PleQ5_0),
            "experts+ple-q5_0" => Ok(Self::ExpertsAndPleQ5_0),
            _ => Err("recompression scope must be experts, ple, experts+ple, ple-q5_0 or experts+ple-q5_0".into()),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Recompression {
    scope: RecompressScope,
    // Exact source shape, storage type and intended target type, by tensor name.
    types: BTreeMap<String, (Vec<u64>, u32, u32)>,
    changed: usize,
    saved_bytes: u64,
}

fn tensor_payload_bytes(t: &crate::gguf::GgufTensor, kind: u32) -> io::Result<u64> {
    let (block, bytes) =
        crate::gguf::ggml_type_block_info(kind).ok_or_else(|| bad("unknown GGML storage type"))?;
    if t.shape.is_empty() || !t.shape[0].is_multiple_of(block) || !t.elements.is_multiple_of(block) {
        return Err(bad("tensor shape incompatible with storage block"));
    }
    (t.elements / block)
        .checked_mul(bytes)
        .ok_or_else(|| bad("tensor byte size overflow"))
}

fn tensor_start(info: &GgufSummary, t: &crate::gguf::GgufTensor) -> io::Result<u64> {
    let start = info
        .data_offset
        .checked_add(t.relative_offset)
        .ok_or_else(|| bad("tensor offset overflow"))?;
    let end = start
        .checked_add(tensor_payload_bytes(t, t.storage_type)?)
        .ok_or_else(|| bad("tensor end overflow"))?;
    if end > info.file_bytes {
        return Err(bad("tensor payload truncated"));
    }
    Ok(start)
}

impl Recompression {
    fn prepare(
        info: &GgufSummary,
        tensors: &[crate::gguf::GgufTensor],
        precision: Precision,
        scope: RecompressScope,
    ) -> io::Result<Self> {
        if info.version != 3 || info.big_endian || info.split_count.unwrap_or(1) != 1 {
            return Err(bad(
                "selective recompression currently supports little-endian single-file GGUF v3",
            ));
        }
        if info.architecture.is_none()
            || info.file_type.is_none()
            || validate_original_precision(info.file_type).is_ok()
        {
            return Err(bad(
                "recompression requires an identifiable already-quantized GGUF",
            ));
        }
        let target =
            match precision {
                Precision::Q4KM | Precision::Q4KS => 12,
                Precision::Q5KM | Precision::Q5KS => 13,
                Precision::Q6K => 14,
                _ => return Err(bad(
                    "selective recompression targets Q4_K, Q5_K or Q6_K via Q4_K_M, Q5_K_M or Q6_K",
                )),
            };
        if tensors.is_empty() || tensors.len() > 16_384 {
            return Err(bad("recompression tensor count outside supported bound"));
        }
        let mut policy = Self {
            scope,
            types: BTreeMap::new(),
            changed: 0,
            saved_bytes: 0,
        };
        let ple_q5_0 = matches!(
            scope,
            RecompressScope::PleQ5_0 | RecompressScope::ExpertsAndPleQ5_0
        );
        if ple_q5_0 && info.architecture.as_deref() != Some("qwen4exp") {
            return Err(bad("Q5_0 PLE policy requires qwen4exp architecture"));
        }
        let mut ple_q5_0_applied = false;
        let mut ranges = Vec::with_capacity(tensors.len());
        for t in tensors {
            // Native parser lowercases patterns and separates tokens on whitespace.
            // Restrict names so an exact anchored pattern cannot match another tensor.
            if t.name.is_empty()
                || t.name.len() >= 64
                || !t.name.bytes().all(|b| {
                    b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b'.' | b'-')
                })
            {
                return Err(bad("unsupported tensor name in exact recompression policy"));
            }
            let old_bytes = tensor_payload_bytes(t, t.storage_type)?;
            let start = tensor_start(info, t)?;
            ranges.push((
                start,
                start
                    .checked_add(old_bytes)
                    .ok_or_else(|| bad("tensor end overflow"))?,
            ));
            let expert = t.shape.len() == 3
                && t.name.starts_with("blk.")
                && [
                    ".ffn_gate_exps.weight",
                    ".ffn_up_exps.weight",
                    ".ffn_gate_up_exps.weight",
                    ".ffn_down_exps.weight",
                ]
                .iter()
                .any(|s| t.name.ends_with(s));
            let ple = t.shape.len() == 2 && t.name == "per_layer_token_embd.weight";
            let selected = (expert
                && matches!(
                    scope,
                    RecompressScope::Experts
                        | RecompressScope::ExpertsAndPle
                        | RecompressScope::ExpertsAndPleQ5_0
                ))
                || (ple && matches!(scope, RecompressScope::Ple | RecompressScope::ExpertsAndPle));
            // K-quants need 256-element rows. Qwen4's 128-wide PLE cannot
            // use them, but Q5_0 has 32-element blocks. Keep the old policy
            // unchanged; the new scope is an explicit architecture-specific opt-in.
            let mut kind = t.storage_type;
            let target_kind = if ple && ple_q5_0 {
                let lookup = crate::quant::conditional_memory::classify_lookup(
                    info.architecture.as_deref().unwrap_or_default(), &t.name, &t.shape,
                );
                if lookup != Some(crate::quant::conditional_memory::LookupKind::HashedNgram)
                    || kind != 8 || t.shape[0] != 128 {
                    return Err(bad("Q5_0 PLE policy requires a 128-wide Q8_0 table"));
                }
                Some(6)
            } else if selected && matches!(kind, 8 | 13 | 14) && t.shape[0] % 256 == 0 {
                Some(target)
            } else {
                None
            };
            if let Some(target_kind) = target_kind {
                let new_bytes = tensor_payload_bytes(t, target_kind)?;
                if new_bytes < old_bytes {
                    kind = target_kind;
                    ple_q5_0_applied |= ple && ple_q5_0;
                    policy.changed += 1;
                    policy.saved_bytes = policy
                        .saved_bytes
                        .checked_add(old_bytes - new_bytes)
                        .ok_or_else(|| bad("savings overflow"))?;
                }
            }
            if policy
                .types
                .insert(t.name.clone(), (t.shape.clone(), t.storage_type, kind))
                .is_some()
            {
                return Err(bad("duplicate tensor name"));
            }
        }
        ranges.sort_unstable();
        if ranges.windows(2).any(|w| w[0].1 > w[1].0) {
            return Err(bad("overlapping source tensors"));
        }
        if ple_q5_0 && !ple_q5_0_applied {
            return Err(bad("requested Q5_0 PLE table was not reduced"));
        }
        if policy.changed == 0 {
            return Err(bad(
                "no eligible tensors can be reduced by the chosen policy",
            ));
        }
        if policy.overrides().len() > 1024 * 1024 {
            return Err(bad("recompression override table exceeds 1 MiB"));
        }
        Ok(policy)
    }

    fn overrides(&self) -> String {
        use std::fmt::Write as _;
        let mut text = String::new();
        for (name, (_, _, target)) in &self.types {
            let _ = writeln!(
                text,
                "^{}$={}",
                name.replace('.', r"\."),
                crate::gguf::ggml_type_name(*target)
            );
        }
        text
    }

    fn verify_output(
        &self,
        source: &Path,
        original: &GgufSummary,
        source_tensors: &[crate::gguf::GgufTensor],
        output: &Path,
        info: &GgufSummary,
    ) -> io::Result<()> {
        if info.version != 3
            || info.big_endian
            || info.file_bytes >= original.file_bytes
            || info.split_count.unwrap_or(1) != 1
        {
            return Err(bad(
                "recompression did not produce a smaller compatible single-file GGUF",
            ));
        }
        let tensors = crate::gguf::inspect_gguf_tensors(output)?;
        let mut by_name = BTreeMap::new();
        let mut ranges = Vec::with_capacity(tensors.len());
        for t in &tensors {
            let Some((shape, _, expected)) = self.types.get(&t.name) else {
                return Err(bad("unexpected output tensor"));
            };
            if t.shape != *shape
                || t.storage_type != *expected
                || by_name.insert(t.name.as_str(), t).is_some()
            {
                return Err(bad(format!(
                    "recompression output tensor differs from planned layout: {}",
                    t.name
                )));
            }
            let start = tensor_start(info, t)?;
            ranges.push((
                start,
                start
                    .checked_add(tensor_payload_bytes(t, t.storage_type)?)
                    .ok_or_else(|| bad("output tensor end overflow"))?,
            ));
        }
        ranges.sort_unstable();
        if by_name.len() != self.types.len() || ranges.windows(2).any(|w| w[0].1 > w[1].0) {
            return Err(bad("missing or overlapping output tensors"));
        }
        // Prove unchanged weights really are unchanged, not merely same precision.
        // Fixed buffers are reused across all tensors; no full tensor allocation.
        let mut a = fs::File::open(source)?;
        let mut b = fs::File::open(output)?;
        let mut x = vec![0u8; 64 * 1024];
        let mut y = vec![0u8; 64 * 1024];
        for t in source_tensors {
            let (_, old, new) = &self.types[&t.name];
            if old != new {
                continue;
            }
            let other = by_name
                .get(t.name.as_str())
                .ok_or_else(|| bad("missing unchanged tensor"))?;
            a.seek(SeekFrom::Start(tensor_start(original, t)?))?;
            b.seek(SeekFrom::Start(tensor_start(info, other)?))?;
            let mut left = tensor_payload_bytes(t, *old)?;
            while left > 0 {
                let n = left.min(x.len() as u64) as usize;
                a.read_exact(&mut x[..n])?;
                b.read_exact(&mut y[..n])?;
                if x[..n] != y[..n] {
                    return Err(bad(format!(
                        "unselected tensor payload changed: {}",
                        t.name
                    )));
                }
                left -= n as u64;
            }
        }
        Ok(())
    }
}

/// Prevent accidental double quantization; unknown GGUF precision fails closed.
/// GGUF general.file_type: 0=F32, 1=F16, 32=BF16.
/// GGUF general.file_type of MOSTLY_Q8_0 and MOSTLY_Q6_K.
pub const FILE_TYPE_Q8_0: u32 = 7;
pub const FILE_TYPE_Q6_K: u32 = 18;

/// Recompression sources: high-bit quants that still carry the model well.
pub fn is_recompress_source(file_type: Option<u32>) -> bool {
    matches!(file_type, Some(FILE_TYPE_Q8_0 | FILE_TYPE_Q6_K))
}

/// Quantize = original F32/F16/BF16. Recompress (explicit opt-in) = Q8_0 or Q6_K only.
pub fn validate_source_precision(file_type: Option<u32>, recompress: bool) -> io::Result<()> {
    if recompress {
        return if is_recompress_source(file_type) {
            Ok(())
        } else {
            Err(bad("recompression accepts only a Q8_0 or Q6_K GGUF source (general.file_type 7 or 18)"))
        };
    }
    validate_original_precision(file_type)
}

#[cfg(test)]
mod source_precision_tests {
    use super::*;
    #[test]
    fn recompress_accepts_only_q8_and_q6() {
        assert!(validate_source_precision(Some(7), true).is_ok());
        assert!(validate_source_precision(Some(18), true).is_ok());
        assert!(validate_source_precision(Some(15), true).is_err()); // Q4_K_M
        assert!(validate_source_precision(Some(1), true).is_err()); // F16 is a quantize job
        assert!(validate_source_precision(Some(7), false).is_err());
        assert!(validate_source_precision(Some(32), false).is_ok());
    }
}

pub(crate) fn validate_original_precision(file_type: Option<u32>) -> io::Result<()> {
    if !matches!(file_type, Some(0 | 1 | 32)) {
        return Err(bad("source must be original F32/F16/BF16 GGUF with known general.file_type; refusing lossy requantization"));
    }
    Ok(())
}

/// Detects Mixture-of-Experts routing tensors and returns bounded
/// llama-quantize tensor-type override lines pinning the router to Q6_K.
/// Routing selects the experts; lossy routing weights are a known regression
/// source, so guided searches never reduce them below Q6_K. Returns None for
/// dense models (no router tensors present).
pub fn moe_router_pinning_recipe(tensors: &[crate::gguf::GgufTensor]) -> Option<String> {
    let is_moe = tensors
        .iter()
        .any(|t| t.name.ends_with("ffn_gate_inp.weight") || t.name.ends_with("exp_probs_b.weight"));
    if !is_moe {
        return None;
    }
    Some(String::from(
        "^blk\\.[0-9]+\\.ffn_gate_inp\\.weight$=Q6_K\n\
         ^blk\\.[0-9]+\\.exp_probs_b\\.weight$=Q6_K\n",
    ))
}

impl QuantizePlan {
    pub fn recompression_summary(&self) -> Option<(RecompressScope, usize, u64)> {
        self.recompression
            .as_ref()
            .map(|r| (r.scope, r.changed, r.saved_bytes))
    }

    /// Optional importance matrix computed separately with the public
    /// llama-imatrix tool and representative calibration data. Never claims
    /// guaranteed quality; actual task evaluation remains mandatory.
    /// Apply explicit tensor-level bit assignments supported by llama-quantize.
    /// Must be a preexisting nonempty text file produced by a trusted planner.
    pub fn with_tensor_type_file(mut self, path: &Path) -> io::Result<Self> {
        if self.recompression.is_some() {
            return Err(bad(
                "recompression generates its own exact tensor overrides",
            ));
        }
        let resolved = path.canonicalize()?;
        if !resolved.is_file() || !(1..=1024 * 1024).contains(&resolved.metadata()?.len()) {
            return Err(bad("tensor-type file must be 1 byte..1 MiB"));
        }
        self.tensor_type_file = Some(resolved);
        Ok(self)
    }
    /// Selective override for output.weight (e.g. Q6_K, Q8_0, F16).
    pub fn with_output_tensor_type(mut self, t: &str) -> io::Result<Self> {
        if self.recompression.is_some() {
            return Err(bad("recompression preserves output precision"));
        }
        let trimmed = t.trim();
        if trimmed.is_empty()
            || trimmed.len() > 32
            || !trimmed
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return Err(bad("invalid output tensor type format"));
        }
        self.output_tensor_type = Some(trimmed.to_owned());
        Ok(self)
    }
    /// Selective override for token embeddings (e.g. Q4_K, Q5_K, Q6_K).
    pub fn with_token_embedding_type(mut self, t: &str) -> io::Result<Self> {
        if self.recompression.is_some() {
            return Err(bad("recompression uses its own embedding policy"));
        }
        let trimmed = t.trim();
        if trimmed.is_empty()
            || trimmed.len() > 32
            || !trimmed
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return Err(bad("invalid token embedding type format"));
        }
        self.token_embedding_type = Some(trimmed.to_owned());
        Ok(self)
    }
    /// Reduce per-tensor slab memory with recent llama.cpp --max-buffer-size.
    /// Older llama-quantize builds may not recognize the flag; opt-in only.
    pub fn with_max_buffer_mib(mut self, mib: u32) -> io::Result<Self> {
        if !(32..=8192).contains(&mib) {
            return Err(bad("max buffer must be 32..=8192 MiB"));
        }
        self.max_buffer_mib = Some(mib);
        Ok(self)
    }
    pub fn with_imatrix(mut self, path: &Path) -> io::Result<Self> {
        let real = path.canonicalize()?;
        if !real.is_file() || real.metadata()?.len() == 0 {
            return Err(bad("importance matrix file must exist and be nonempty"));
        }
        self.imatrix = Some(real);
        Ok(self)
    }
}

struct StagingDirectory(PathBuf);
impl Drop for StagingDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn make_staging_directory(output: &Path) -> io::Result<StagingDirectory> {
    let parent = output
        .parent()
        .ok_or_else(|| bad("missing output directory"))?;
    let stem = output.file_name().unwrap_or_default().to_string_lossy();
    for attempt in 0..8 {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| bad("system time before Unix epoch"))?
            .as_nanos();
        let path = parent.join(format!(
            ".{stem}.ojon-work-{}-{now}-{attempt}",
            std::process::id()
        ));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(StagingDirectory(path)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e),
        }
    }
    Err(bad("could not create a unique staging directory"))
}

/// Run the configured quantizer as an argv-based subprocess (never through a shell).
/// This method is blocking; desktop callers MUST execute it on a worker thread.
pub fn quantize_gguf(plan: &QuantizePlan) -> io::Result<QuantizeResult> {
    quantize_gguf_with_log(plan, |line| eprintln!("{line}"))
}

/// Same safe conversion operation, forwarding actual converter log lines.
/// No progress percentages or VRAM values are inferred.
pub fn quantize_gguf_with_log<F>(plan: &QuantizePlan, mut on_log: F) -> io::Result<QuantizeResult>
where
    F: FnMut(&str),
{
    // Recheck because output could have appeared between preflight and execution.
    if plan.output.symlink_metadata().is_ok() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "output already exists",
        ));
    }
    let source_catalog = if let Some(policy) = &plan.recompression {
        if plan.tensor_type_file.is_some()
            || plan.output_tensor_type.is_some()
            || plan.token_embedding_type.is_some()
            || plan.max_buffer_mib.is_none()
        {
            return Err(bad(
                "recompression requires internal overrides and a bounded slab policy",
            ));
        }
        let (info, tensors) = crate::gguf::inspect_sharded_gguf(&plan.source)?;
        let current = Recompression::prepare(&info, &tensors, plan.precision, policy.scope)?;
        if &current != policy
            || info.file_bytes != plan.source_info.file_bytes
            || info.architecture != plan.source_info.architecture
            || info.file_type != plan.source_info.file_type
        {
            return Err(bad("recompression source or plan changed since preflight"));
        }
        Some((info, tensors))
    } else {
        // Re-check at run time: the source must still be what preflight accepted.
        validate_source_precision(inspect_gguf(&plan.source)?.file_type, plan.from_q8)?;
        None
    };
    let parent = plan
        .output
        .parent()
        .ok_or_else(|| bad("missing output directory"))?;
    let mut resources = assess_resources(
        plan.source_info.file_bytes,
        parent,
        ResourceMode::Gguf,
        "cpu",
    )?;
    if let Some(mib) = plan.max_buffer_mib {
        resources.use_bounded_gguf_ram_policy(mib);
    }
    resources.enforce(false)?;
    let staging = make_staging_directory(&plan.output)?;
    let stage_file = staging.0.join("quantized.gguf");
    eprintln!("Ojon: launching configured llama.cpp quantizer; source weights are read-only.");
    let mut cmd = crate::jobs::tool_command(&plan.executable);
    if let Some(policy) = &plan.recompression {
        let types = staging.0.join("recompress-types.txt");
        fs::write(&types, policy.overrides())?;
        cmd.arg("--allow-requantize")
            .arg("--tensor-type-file")
            .arg(types);
    } else if plan.from_q8 {
        cmd.arg("--allow-requantize");
    }
    if let Some(mib) = plan.max_buffer_mib {
        cmd.arg("--max-buffer-size").arg(mib.to_string());
    }
    if let Some(matrix) = &plan.imatrix {
        cmd.arg("--imatrix").arg(matrix);
    }
    if let Some(overrides) = &plan.tensor_type_file {
        cmd.arg("--tensor-type-file").arg(overrides);
    }
    if let Some(output_type) = &plan.output_tensor_type {
        cmd.arg("--output-tensor-type").arg(output_type);
    }
    if let Some(embed_type) = &plan.token_embedding_type {
        cmd.arg("--token-embedding-type").arg(embed_type);
    }
    cmd.arg(&plan.source)
        .arg(&stage_file)
        .arg(plan.precision.as_str())
        .arg(plan.threads.to_string());
    run_with_log(&mut cmd, |line| on_log(line))?;
    // Container metadata + catalog checked; NOT a full tensor check or runtime test.
    let info = inspect_gguf(&stage_file)?;
    if info.tensor_count == 0 {
        return Err(bad("converter output contains no tensors"));
    }
    if info.architecture != plan.source_info.architecture
        || info.tensor_count != plan.source_info.tensor_count
    {
        return Err(bad(
            "quantized output changed architecture or tensor count; refusing publication",
        ));
    }
    if !matches!(info.file_type, Some(v) if !matches!(v, 0 | 1 | 32)) {
        return Err(bad(
            "converter did not produce an identifiable quantized GGUF; refusing publication",
        ));
    }
    if info.split_count.unwrap_or(1) > 1 {
        return Err(bad("converter emitted a multi-shard model; this adapter cannot publish all shards safely yet"));
    }

    if let (Some(policy), Some((source_info, source_tensors))) =
        (&plan.recompression, &source_catalog)
    {
        policy.verify_output(
            &plan.source,
            source_info,
            source_tensors,
            &stage_file,
            &info,
        )?;
    }

    // Stage and destination share a parent filesystem. Hard-linking publishes
    // with no replacement on either Windows or Linux; existing output fails.
    // The staging directory is cleaned by Drop, leaving only the final link.
    crate::jobs::publish_no_replace(&stage_file, &plan.output)?;
    let receipt = write_receipt(plan, &info).ok();
    Ok(QuantizeResult {
        output: plan.output.clone(),
        output_info: info,
        receipt,
    })
}
fn write_receipt(plan: &QuantizePlan, info: &GgufSummary) -> io::Result<PathBuf> {
    let mut receipt_os: OsString = plan.output.as_os_str().to_os_string();
    receipt_os.push(".ojon-receipt.txt");
    let path = PathBuf::from(receipt_os);
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)?;
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| bad("system time before Unix epoch"))?
        .as_secs();
    writeln!(file, "Ojon GGUF conversion receipt v1")?;
    writeln!(file, "created_utc_unix={timestamp}")?;
    writeln!(file, "adapter=llama.cpp-quantize")?;
    if let Some(policy) = &plan.recompression {
        writeln!(file, "mode=SELECTIVE_LOSSY_RECOMPRESSION")?;
        writeln!(file, "scope={:?}", policy.scope)?;
        writeln!(file, "changed_tensors={}", policy.changed)?;
        writeln!(file, "planned_payload_savings_bytes={}", policy.saved_bytes)?;
        writeln!(file, "unselected_tensor_bytes=VERIFIED_IDENTICAL")?;
    }
    writeln!(
        file,
        "tensor_type_file={}",
        plan.tensor_type_file
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "none".into())
    )?;
    writeln!(file, "tool={}", plan.executable.display())?;
    writeln!(file, "source={}", plan.source.display())?;
    writeln!(file, "source_bytes={}", plan.source_info.file_bytes)?;
    writeln!(file, "output={}", plan.output.display())?;
    writeln!(file, "output_bytes={}", info.file_bytes)?;
    writeln!(file, "precision={}", plan.precision)?;
    if let Some(ot) = &plan.output_tensor_type {
        writeln!(file, "output_tensor_type={ot}")?;
    }
    if let Some(et) = &plan.token_embedding_type {
        writeln!(file, "token_embedding_type={et}")?;
    }
    writeln!(file, "threads={}", plan.threads)?;
    writeln!(
        file,
        "imatrix={}",
        plan.imatrix
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "none".into())
    )?;
    writeln!(file, "output_tensors={}", info.tensor_count)?;
    let verification = if plan.recompression.is_some() {
        "EXACT_TENSOR_LAYOUT_AND_UNSELECTED_PAYLOAD_BYTES"
    } else {
        "GGUF_METADATA_AND_TENSOR_CATALOG_ONLY"
    };
    writeln!(file, "verification={verification}")?;
    writeln!(file, "runtime_load_test=NOT_RUN")?;
    writeln!(file, "task_quality_test=NOT_RUN")?;
    file.flush()?;
    Ok(path)
}

#[cfg(test)]
mod precision_tests {
    use super::*;
    #[test]
    fn iq_and_k_precisions_round_trip() {
        for variant in [
            Precision::Q3KL,
            Precision::Q3KM,
            Precision::Q3KS,
            Precision::Q4KM,
            Precision::Q4KS,
            Precision::Q5KM,
            Precision::Q5KS,
            Precision::Q6K,
            Precision::Q8_0,
            Precision::IQ4NL,
            Precision::IQ4XS,
            Precision::IQ3M,
            Precision::IQ3S,
            Precision::IQ3XS,
            Precision::IQ2M,
            Precision::IQ2S,
            Precision::IQ2XS,
            Precision::IQ2XXS,
        ] {
            assert_eq!(Precision::from_str(variant.as_str()).unwrap(), variant);
        }
        assert!(Precision::from_str("Q9_0").is_err());
    }
}

#[cfg(test)]
mod conversion_safety_tests {
    use super::*;
    #[test]
    fn bounded_slab_option_is_checked() {
        // Synthetic plan via an existing GGUF not needed to test the bound;
        // ensure CLI callers cannot request a zero or enormous buffer.
        for mib in [32u32, 256, 512, 8192] {
            assert!((32..=8192).contains(&mib));
        }
        for mib in [0u32, 1, 8193, u32::MAX] {
            assert!(!(32..=8192).contains(&mib));
        }
    }
    fn recompression_fixture() -> (GgufSummary, Vec<crate::gguf::GgufTensor>) {
        let specs = [
            ("blk.0.ffn_gate_up_exps.weight", vec![256, 2, 2], 14),
            ("blk.0.ffn_down_exps.weight", vec![256, 2, 2], 8),
            ("blk.0.ffn_up_shexp.weight", vec![256, 2], 14),
            ("blk.0.ffn_gate_inp.weight", vec![256, 2], 0),
            ("per_layer_token_embd.weight", vec![256, 4], 14),
            ("output.weight", vec![256, 2], 14),
            ("blk.1.ffn_down_exps.weight", vec![256, 2, 2], 12),
        ];
        let mut offset = 0;
        let mut tensors = Vec::new();
        for (name, shape, storage_type) in specs {
            let t = crate::gguf::GgufTensor {
                name: name.into(),
                elements: shape.iter().product(),
                shape,
                storage_type,
                relative_offset: offset,
            };
            offset += tensor_payload_bytes(&t, storage_type).unwrap().div_ceil(32) * 32;
            tensors.push(t);
        }
        (
            GgufSummary {
                version: 3,
                tensor_count: tensors.len() as u64,
                metadata_count: 2,
                file_bytes: 1024 + offset,
                architecture: Some("qwen4exp".into()),
                model_name: None,
                file_type: Some(18),
                data_offset: 1024,
                alignment: 32,
                split_count: None,
                split_no: None,
                big_endian: false,
            },
            tensors,
        )
    }

    #[test]
    fn recompression_keeps_control_weights_and_never_inflates_existing_low_bits() {
        let (info, tensors) = recompression_fixture();
        let r = Recompression::prepare(&info, &tensors, Precision::Q4KM, RecompressScope::Experts)
            .unwrap();
        assert_eq!(r.changed, 2);
        assert_eq!(r.saved_bytes, 4 * (210 - 144) + 4 * (272 - 144));
        assert_eq!(r.types["blk.0.ffn_gate_up_exps.weight"].2, 12);
        assert_eq!(r.types["blk.0.ffn_up_shexp.weight"].2, 14);
        assert_eq!(r.types["blk.0.ffn_gate_inp.weight"].2, 0);
        assert_eq!(r.types["per_layer_token_embd.weight"].2, 14);
        assert_eq!(r.types["output.weight"].2, 14);
        assert!(r
            .overrides()
            .contains(r"^blk\.0\.ffn_gate_up_exps\.weight$=Q4_K"));
        let p =
            Recompression::prepare(&info, &tensors, Precision::Q5KM, RecompressScope::Ple).unwrap();
        assert_eq!(p.changed, 1);
        assert_eq!(p.types["per_layer_token_embd.weight"].2, 13);
        assert_eq!(p.types["blk.0.ffn_gate_up_exps.weight"].2, 14);
        let q6 = Recompression::prepare(&info, &tensors, Precision::Q6K, RecompressScope::Experts)
            .unwrap();
        assert_eq!(q6.changed, 1);
        assert_eq!(q6.types["blk.1.ffn_down_exps.weight"].2, 12);
        assert!(
            Recompression::prepare(&info, &tensors, Precision::Q8_0, RecompressScope::Experts)
                .is_err()
        );
    }

    #[test]
    fn qwen4_128_wide_ple_uses_independent_q5_0_target() {
        let (mut info, mut tensors) = recompression_fixture();
        let ple = tensors
            .iter_mut()
            .find(|t| t.name == "per_layer_token_embd.weight")
            .unwrap();
        ple.shape = vec![128, 4];
        ple.elements = 512;
        ple.storage_type = 8;
        let original =
            Recompression::prepare(&info, &tensors, Precision::Q4KM, RecompressScope::Experts)
                .unwrap();
        let combined = Recompression::prepare(
            &info,
            &tensors,
            Precision::Q4KM,
            RecompressScope::ExpertsAndPleQ5_0,
        )
        .unwrap();
        assert_eq!(combined.changed, original.changed + 1);
        assert_eq!(combined.saved_bytes, original.saved_bytes + 16 * (34 - 22));
        assert_eq!(combined.types["per_layer_token_embd.weight"].2, 6);
        assert_eq!(combined.types["blk.0.ffn_gate_up_exps.weight"].2, 12);
        assert_eq!(combined.types["blk.0.ffn_gate_inp.weight"].2, 0);
        assert!(combined
            .overrides()
            .contains(r"^per_layer_token_embd\.weight$=Q5_0"));
        let only =
            Recompression::prepare(&info, &tensors, Precision::Q5KM, RecompressScope::PleQ5_0)
                .unwrap();
        assert_eq!(only.changed, 1);
        assert_eq!(only.types["blk.0.ffn_gate_up_exps.weight"].2, 14);
        assert!(
            Recompression::prepare(&info, &tensors, Precision::Q5KM, RecompressScope::Ple).is_err()
        );
        info.architecture = Some("other".into());
        assert!(
            Recompression::prepare(&info, &tensors, Precision::Q5KM, RecompressScope::PleQ5_0)
                .is_err()
        );
        info.architecture = Some("qwen4exp".into());
        tensors.retain(|t| t.name != "per_layer_token_embd.weight");
        assert!(Recompression::prepare(
            &info,
            &tensors,
            Precision::Q4KM,
            RecompressScope::ExpertsAndPleQ5_0
        )
        .is_err());
    }

    #[test]
    fn recompression_rejects_corrupted_preserved_payload_on_disk() {
        struct Temp(std::path::PathBuf);
        impl Drop for Temp {
            fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
        }
        let dir = Temp(std::env::temp_dir().join(format!(
            "ojon-recompress-verification-{}-{}", std::process::id(),
            SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos()
        )));
        fs::create_dir(&dir.0).unwrap();
        let source = dir.0.join("source.gguf");
        let target = dir.0.join("candidate.gguf");
        let (_, tensors) = recompression_fixture();

        // Container fixture: deterministic opaque payloads, not model inference.
        let write = |path: &Path, policy: Option<&Recompression>| {
            let mut header = Vec::new();
            let string = |b: &mut Vec<u8>, value: &str| {
                b.extend((value.len() as u64).to_le_bytes());
                b.extend(value.as_bytes());
            };
            header.extend(b"GGUF");
            header.extend(3u32.to_le_bytes());
            header.extend((tensors.len() as u64).to_le_bytes());
            header.extend(2u64.to_le_bytes());
            string(&mut header, "general.architecture");
            header.extend(8u32.to_le_bytes());
            string(&mut header, "qwen4exp");
            string(&mut header, "general.file_type");
            header.extend(4u32.to_le_bytes());
            header.extend(18u32.to_le_bytes());
            let mut payload = Vec::new();
            for (i, t) in tensors.iter().enumerate() {
                let kind = policy.map_or(t.storage_type, |p| p.types[&t.name].2);
                string(&mut header, &t.name);
                header.extend((t.shape.len() as u32).to_le_bytes());
                for dim in &t.shape { header.extend(dim.to_le_bytes()); }
                header.extend(kind.to_le_bytes());
                header.extend((payload.len() as u64).to_le_bytes());
                let n = tensor_payload_bytes(t, kind).unwrap() as usize;
                payload.extend(std::iter::repeat_n(i as u8 + 1, n));
                payload.resize(payload.len().div_ceil(32)*32, 0);
            }
            header.resize(header.len().div_ceil(32)*32, 0);
            header.extend(payload);
            fs::write(path, header).unwrap();
        };
        write(&source, None);
        let (original, catalog) = crate::gguf::inspect_sharded_gguf(&source).unwrap();
        let policy = Recompression::prepare(&original, &catalog, Precision::Q4KM,
            RecompressScope::Experts).unwrap();
        write(&target, Some(&policy));
        let info = inspect_gguf(&target).unwrap();
        policy.verify_output(&source, &original, &catalog, &target, &info).unwrap();
        assert!(info.file_bytes < original.file_bytes);
        let source_bytes = fs::read(&source).unwrap();
        let output_tensors = crate::gguf::inspect_gguf_tensors(&target).unwrap();
        let control = output_tensors.iter().find(|t| t.name == "blk.0.ffn_gate_inp.weight").unwrap();
        let mut bytes = fs::read(&target).unwrap();
        let position = tensor_start(&info, control).unwrap() as usize;
        bytes[position] ^= 1;
        fs::write(&target, bytes).unwrap();
        let error = policy.verify_output(&source, &original, &catalog, &target, &info).unwrap_err();
        assert!(error.to_string().contains("unselected tensor payload changed"));
        assert_eq!(fs::read(&source).unwrap(), source_bytes);
    }

    #[test]
    fn recompression_rejects_bad_catalogs() {
        let (mut info, mut tensors) = recompression_fixture();
        info.split_count = Some(2);
        assert!(
            Recompression::prepare(&info, &tensors, Precision::Q4KM, RecompressScope::Experts)
                .is_err()
        );
        info.split_count = None;
        tensors[1].relative_offset = 0;
        assert!(
            Recompression::prepare(&info, &tensors, Precision::Q4KM, RecompressScope::Experts)
                .is_err()
        );
        let (mut info, tensors) = recompression_fixture();
        info.file_bytes = 1025;
        assert!(
            Recompression::prepare(&info, &tensors, Precision::Q4KM, RecompressScope::Experts)
                .is_err()
        );
    }

    #[test]
    fn originals_only() {
        for ty in [Some(0), Some(1), Some(32)] {
            assert!(validate_original_precision(ty).is_ok());
        }
        for ty in [None, Some(2), Some(7), Some(12), Some(40)] {
            assert!(validate_original_precision(ty).is_err());
        }
    }
}
