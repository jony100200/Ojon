//! Model-level converter: stream floating or native INT8 ConvRot safetensors into W4A8/W6A8
//! layout (loads in ComfyUI, Rupokar and Probaho). Selected 2-D linear weights become
//! weight (I8 packed) + weight_s_rel (F8_E4M3) + weight_s_channel (F32) [+ weight_codebook] +
//! comfy_quant (JSON); every other tensor and the file metadata are copied unchanged.

use super::int8_source::Int8Source;
use super::matrix::check_shape;
use super::quantize::{Bits, GROUP};
use super::st_writer::{header, Entry};
use super::stream::{self, ErrorStats};
use crate::models::weight_patch::{read_safetensors_header, TensorLoc};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

// Historical threshold, retained as a plan diagnostic; no longer a conversion limit.
const MAX_QUANT_TENSOR_BYTES: u64 = 512 * 1024 * 1024;

struct PartialOutput(PathBuf);
impl Drop for PartialOutput {
    fn drop(&mut self) {
        // This path is created exclusively with create_new below; never remove a
        // pre-existing user's partial file.
        if !self.0.as_os_str().is_empty() {
            let _ = fs::remove_file(&self.0);
        }
    }
}

// The temporary checkpoint is in the destination directory. Publish without
// replacing a destination created by another process. Windows supports this
// rename on exFAT as well as NTFS; hard links require filesystem support.
#[cfg(windows)]
fn publish_no_replace(part: &Path, output: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn MoveFileExW(old: *const u16, new: *const u16, flags: u32) -> i32;
    }
    let wide = |path: &Path| {
        path.as_os_str()
            .encode_wide()
            .chain(Some(0))
            .collect::<Vec<_>>()
    };
    let a = wide(part);
    let b = wide(output);
    // WRITE_THROUGH only: neither REPLACE_EXISTING nor COPY_ALLOWED.
    if unsafe { MoveFileExW(a.as_ptr(), b.as_ptr(), 0x8) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(windows))]
fn publish_no_replace(part: &Path, output: &Path) -> io::Result<()> {
    fs::hard_link(part, output)?;
    // The final file is already published; a cleanup failure is not a failed conversion.
    let _ = fs::remove_file(part);
    Ok(())
}

fn publish_validated(part: &Path, output: &Path, guard: &mut PartialOutput) -> io::Result<()> {
    // Never discard a completely written, validated checkpoint if publishing fails.
    guard.0.clear();
    publish_no_replace(part, output).map_err(|e| {
        io::Error::new(
            e.kind(),
            format!(
                "Final publishing failed: {e}. Validated checkpoint retained at {}",
                part.display()
            ),
        )
    })
}

pub struct Request {
    pub source: PathBuf,
    pub output: PathBuf,
    pub bits: Bits,
    /// Dot-separated globs; `*` matches one name segment. A layer is quantized when
    /// `<pattern>.weight` matches the tensor name.
    pub layers: Vec<String>,
    pub threads: usize,
}

/// Default for MiniMax H3 / H3-Image, matching Comfy-Org's published W4A8 file.
pub fn h3_default_layers() -> Vec<String> {
    [
        "blocks.*.attn.qkv_proj",
        "blocks.*.attn.out_proj",
        "blocks.*.mlp.fc1",
        "blocks.*.mlp.fc2",
    ]
    .map(String::from)
    .to_vec()
}

/// Wan-family baseline transformer linears shared by the Wan 1.3B and Echo Flash
/// checkpoints. Echo adds separate audio cross-attention projections; these are
/// deliberately excluded pending calibrated audio/video quality measurements.
/// Rank, dtype and ConvRot alignment checks still apply to every candidate.
pub fn wan_default_layers() -> Vec<String> {
    let modules = [
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.o",
        "cross_attn.q",
        "cross_attn.k",
        "cross_attn.v",
        "cross_attn.o",
        "cross_attn.k_img",
        "cross_attn.v_img",
        "ffn.*",
    ];
    ["blocks.*", "transformer_blocks.*"]
        .into_iter()
        .flat_map(|prefix| {
            modules
                .iter()
                .map(move |module| format!("{prefix}.{module}"))
        })
        .collect()
}

pub(super) fn glob(pattern: &str, name: &str) -> bool {
    let (p, n): (Vec<&str>, Vec<&str>) = (pattern.split('.').collect(), name.split('.').collect());
    p.len() == n.len() && p.iter().zip(&n).all(|(a, b)| *a == "*" || a == b)
}

fn layer_family(name: &str) -> String {
    name.split('.')
        .map(|segment| {
            if !segment.is_empty() && segment.bytes().all(|c| c.is_ascii_digit()) {
                "*"
            } else {
                segment
            }
        })
        .collect::<Vec<_>>()
        .join(".")
}

fn format_name(bits: Bits) -> &'static str {
    match bits {
        Bits::Four => "asym_w4a8_int8",
        Bits::Six => "w6a8_int8",
    }
}

fn selected(req: &Request, name: &str, t: &TensorLoc) -> bool {
    t.shape.len() == 2
        && matches!(t.dtype.as_str(), "F16" | "BF16" | "F32")
        && name
            .strip_suffix(".weight")
            .is_some_and(|p| req.layers.iter().any(|g| glob(g, p)))
        && check_shape(t.shape[0], t.shape[1], req.bits).is_ok()
}

pub(crate) fn read_metadata(path: &Path) -> io::Result<Map<String, Value>> {
    let mut f = File::open(path)?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len)?;
    let size = u64::from_le_bytes(len);
    if size == 0 || size > 64 * 1024 * 1024 || size > f.metadata()?.len().saturating_sub(8) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid metadata header size",
        ));
    }
    let mut h = vec![0u8; size as usize];
    f.read_exact(&mut h)?;
    let v: Value = serde_json::from_slice(&h)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;
    Ok(v.get("__metadata__")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default())
}

pub(super) fn quant_entries(prefix: &str, n: usize, k: usize, bits: Bits) -> Vec<Entry> {
    let conf = json!({"format": format_name(bits)}).to_string();
    let mut v = vec![
        Entry {
            name: format!("{prefix}.comfy_quant"),
            dtype: "U8",
            shape: vec![conf.len()],
            bytes: conf.len() as u64,
        },
        Entry {
            name: format!("{prefix}.weight"),
            dtype: "I8",
            shape: vec![n, k * bits.count() / 8],
            bytes: (n * k * bits.count() / 8) as u64,
        },
        Entry {
            name: format!("{prefix}.weight_s_channel"),
            dtype: "F32",
            shape: vec![n],
            bytes: (n * 4) as u64,
        },
        Entry {
            name: format!("{prefix}.weight_s_rel"),
            dtype: "F8_E4M3",
            shape: vec![n, k / GROUP],
            bytes: (n * k / GROUP) as u64,
        },
    ];
    if bits == Bits::Four {
        v.push(Entry {
            name: format!("{prefix}.weight_codebook"),
            dtype: "F32",
            shape: vec![16],
            bytes: 64,
        });
    }
    v
}

const DTYPES: [&str; 12] = [
    "BF16", "F16", "F32", "F64", "I8", "U8", "I16", "I32", "I64", "BOOL", "F8_E4M3", "F8_E5M2",
];

fn static_dtype(d: &str) -> io::Result<&'static str> {
    DTYPES
        .iter()
        .copied()
        .find(|&s| s == d)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("unsupported dtype {d}")))
}

struct Prepared {
    tensors: BTreeMap<String, TensorLoc>,
    metadata: Map<String, Value>,
    entries: Vec<Entry>,
    actions: Vec<(String, Option<Bits>)>,
    int8: BTreeMap<String, Int8Source>,
}

/// Shared, read-only tensor catalogue for both planning and conversion.
/// Exact source tensor names override the default layer selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Precision {
    W4a8,
    W6a8,
    Bf16,
    Source,
}
pub type PrecisionMap = BTreeMap<String, Precision>;

fn prepare(req: &Request, policy: &PrecisionMap) -> io::Result<Prepared> {
    let tensors = read_safetensors_header(&req.source)?;
    let metadata = read_metadata(&req.source)?;
    let mut entries = Vec::new();
    let mut actions = Vec::new();
    for name in policy.keys() {
        if !tensors.contains_key(name) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unknown precision override {name}"),
            ));
        }
    }
    let mut int8 = BTreeMap::new();
    let mut replaced_aux = BTreeSet::new();
    let mut src = File::open(&req.source)?;
    // Only replace auxiliary tensors for explicitly selected native INT8 matrices.
    // Unselected INT8 matrices, scales and metadata are copied as a unit.
    for (name, t) in &tensors {
        if t.dtype != "I8" || t.shape.len() != 2 {
            continue;
        }
        let Some(stem) = name.strip_suffix(".weight") else {
            continue;
        };
        let choose = match policy.get(name) {
            Some(Precision::W4a8 | Precision::W6a8) => true,
            Some(_) => false,
            None => req.layers.iter().any(|g| glob(g, stem)),
        };
        if !choose {
            continue;
        }
        let spec = Int8Source::inspect(&mut src, name, t, &tensors)?;
        for aux in spec.aux_keys(stem) {
            if policy.contains_key(&aux) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "precision override on replaced INT8 auxiliary tensor",
                ));
            }
            replaced_aux.insert(aux);
        }
        int8.insert(name.clone(), spec);
    }
    for (name, t) in &tensors {
        if replaced_aux.contains(name) {
            continue;
        }
        let precision = policy.get(name);
        let bits = match precision {
            Some(Precision::W4a8) => Some(Bits::Four),
            Some(Precision::W6a8) => Some(Bits::Six),
            Some(Precision::Bf16) if t.dtype != "BF16" => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("{name}: BF16 preservation requires BF16 source"),
                ))
            }
            Some(Precision::Bf16 | Precision::Source) => None,
            None => (int8.contains_key(name) || selected(req, name, t)).then_some(req.bits),
        };
        if let Some(bits) = bits {
            let logical_k = int8.get(name).map_or(t.shape[1], Int8Source::logical_cols);
            if t.shape.len() != 2
                || !(int8.contains_key(name) || matches!(t.dtype.as_str(), "F16" | "BF16" | "F32"))
                || !name.ends_with(".weight")
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("{name}: expected floating linear weight"),
                ));
            }
            check_shape(t.shape[0], logical_k, bits)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
            if !int8.contains_key(name) {
                stream::row_bytes(t)?;
            }
            entries.extend(quant_entries(
                name.trim_end_matches(".weight"),
                t.shape[0],
                logical_k,
                bits,
            ));
            actions.push((name.clone(), Some(bits)));
        } else {
            entries.push(Entry {
                name: name.clone(),
                dtype: static_dtype(&t.dtype)?,
                shape: t.shape.clone(),
                bytes: t.bytes,
            });
            actions.push((name.clone(), None));
        }
    }
    if !actions.iter().any(|p| p.1.is_some()) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "no tensor matched the layer patterns",
        ));
    }
    let mut output_names = BTreeSet::new();
    for entry in &entries {
        if !output_names.insert(&entry.name) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                "quantized output would duplicate tensor name {}; choose original floating weights",
                entry.name
            ),
            ));
        }
    }
    Ok(Prepared {
        tensors,
        metadata,
        entries,
        actions,
        int8,
    })
}

/// Inspect the real source tensor catalogue without allocating weights or writing output.
/// Output bytes are exact for this format; peak RAM is a conservative estimate.
pub fn describe_plan(req: &Request) -> io::Result<Value> {
    describe_plan_with_policy(req, &PrecisionMap::new())
}
pub fn describe_plan_with_policy(req: &Request, policy: &PrecisionMap) -> io::Result<Value> {
    describe_plan_with_refinement(req, policy, false)
}
pub fn describe_plan_with_refinement(
    req: &Request,
    policy: &PrecisionMap,
    refine: bool,
) -> io::Result<Value> {
    let p = prepare(req, policy)?;
    let selected: Vec<_> = p.actions.iter().filter(|(_, q)| q.is_some()).collect();
    let mut precision_counts = BTreeMap::<String, usize>::new();
    for (name, bits) in &p.actions {
        let label = bits
            .map(format_name)
            .unwrap_or(p.tensors[name].dtype.as_str());
        *precision_counts.entry(label.to_owned()).or_default() += 1;
    }
    let mut selected_layer_families = BTreeMap::<String, usize>::new();
    for (name, _) in &selected {
        *selected_layer_families
            .entry(layer_family(name))
            .or_default() += 1;
    }
    let largest = selected
        .iter()
        .map(|(name, _)| p.tensors[name].bytes)
        .max()
        .unwrap_or(0);
    let input_quant_bytes: u64 = selected.iter().map(|(name, _)| p.tensors[name].bytes).sum();
    let output_bytes = header(&p.entries, &p.metadata).len() as u64
        + p.entries.iter().map(|e| e.bytes).sum::<u64>();
    let part = req.output.with_extension("safetensors.part");
    let output_exists = req.output.exists();
    let partial_exists = part.exists();
    let needs_streaming = largest > MAX_QUANT_TENSOR_BYTES;
    let parent = req
        .output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let parent_exists = parent.is_dir();
    Ok(json!({
        "schema": "ojon.w4a8_plan.v1", "source": req.source, "output": req.output,
        "format": format_name(req.bits), "bits": req.bits.count(), "threads": req.threads,
        "layers": req.layers, "tensors_quantized": selected.len(),
        "int8_source_tensors": p.int8.len(), "compatible_rotation_reused":p.int8.values().filter(|s|s.compatible_rotation()).count(),"full_precision_intermediate":false,
        "selected_layer_families": selected_layer_families,
        "tensors_copied": p.actions.len() - selected.len(),
        "source_bytes": fs::metadata(&req.source)?.len(), "quantized_input_bytes": input_quant_bytes,
        "estimated_output_bytes": output_bytes,
        "largest_selected_tensor_bytes": largest,
        "estimated_peak_ram_bytes": 256u64 * 1024 * 1024 + stream::MAX_ROW_BYTES as u64 * 16 * req.threads.clamp(1,stream::MAX_THREADS) as u64,
        "historical_whole_tensor_limit_bytes": MAX_QUANT_TENSOR_BYTES,
        "row_streaming": true, "batch_source_bytes": stream::BATCH_BYTES, "grid_refinement":refine,
        "max_row_bytes": stream::MAX_ROW_BYTES, "effective_threads": req.threads.clamp(1,stream::MAX_THREADS),
        "precision_counts":precision_counts, "precision_override_count":policy.len(),
        "requires_row_streaming": needs_streaming,
        "output_exists": output_exists, "partial_exists": partial_exists,
        "output_parent_exists": parent_exists,
        "run_ready": !output_exists && !partial_exists && parent_exists,
        "disk_space_verified": false, "runtime_verified": false,
        "status": "PLAN_ONLY",
        "run": "w4a8-run <source.safetensors> <output.safetensors> [--bits 4|6] [--profile h3|wan] [--layers glob,glob] [--precision-map FILE.json] --confirm"
    }))
}

/// Seekable counting sink: discard packed payloads during a full numerical audit.
#[derive(Default)]
pub(super) struct AuditSink {
    pos: u64,
}
impl Write for AuditSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.pos = self
            .pos
            .checked_add(buf.len() as u64)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "audit offset overflow"))?;
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}
impl Seek for AuditSink {
    fn seek(&mut self, p: SeekFrom) -> io::Result<u64> {
        self.pos = match p {
            SeekFrom::Start(n) => n,
            SeekFrom::Current(n) => self.pos.checked_add_signed(n).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "audit seek overflow")
            })?,
            SeekFrom::End(_) => {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    "audit has no end",
                ))
            }
        };
        Ok(self.pos)
    }
}

/// Exact candidate names from the shared quantization planner.
pub(super) fn selected_names(req: &Request) -> io::Result<BTreeSet<String>> {
    Ok(prepare(req, &PrecisionMap::new())?
        .actions
        .into_iter()
        .filter_map(|(name, bits)| bits.map(|_| name))
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn write_source_matrix<W: Write + Seek>(
    src: &mut File,
    out: &mut W,
    t: &TensorLoc,
    packed: Option<&Int8Source>,
    bits: Bits,
    threads: usize,
    refine: bool,
    calib: Option<stream::LdlqCalibration<'_>>,
) -> io::Result<(bool, ErrorStats)> {
    let opts = super::matrix::Options { bits, threads, refine };
    if let Some(spec) = packed {
        stream::write_int8_matrix_calibrated(src, out, t, spec, opts, calib, None)
    } else if let Some(cal) = calib {
        stream::write_calibrated_float_matrix(src, out, t, opts, cal)
    } else {
        stream::write_matrix_mode(src, out, t, bits, threads, refine)
    }
}

pub struct Calibration<'a> {
    pub trace: &'a super::output_calibration::Trace,
    pub clean_trace: Option<&'a super::output_calibration::Trace>,
    pub damp: f64,
    pub gptaq_alpha: f64,
    pub gptaq_max_rel_shift: Option<f64>,
    pub strict_hash: bool,
}

/// Data-free, exact weight reconstruction audit for the selected layers.
/// It is NOT activation-aware precision allocation or a quality certification.
pub fn audit_precision(
    req: &Request,
    max_l2: f64,
    refine: bool,
    progress: impl FnMut(&str),
) -> io::Result<Value> {
    audit_precision_mode(req, max_l2, refine, false, progress)
}

/// Selection only can skip the more expensive precision once the smallest
/// candidate meets the exact reconstruction gate. The public full audit
/// continues to report both formats for comparison.
fn audit_precision_mode(
    req: &Request,
    max_l2: f64,
    refine: bool,
    selection_only: bool,
    mut progress: impl FnMut(&str),
) -> io::Result<Value> {
    if !max_l2.is_finite() || !(0. ..=1.).contains(&max_l2) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "max-l2 must be in [0,1]",
        ));
    }
    let p = prepare(req, &PrecisionMap::new())?;
    let mut src = File::open(&req.source)?;
    let mut reports = BTreeMap::new();
    let mut recommended = BTreeMap::new();
    let mut counts = BTreeMap::<String, usize>::new();
    let mut skipped_w6 = 0usize;
    for (name, action) in &p.actions {
        if action.is_none() {
            continue;
        }
        let t = &p.tensors[name];
        let (_, a) = write_source_matrix(
            &mut src,
            &mut AuditSink::default(),
            t,
            p.int8.get(name),
            Bits::Four,
            req.threads,
            refine,
            None,
        )?;
        let ja = a.json();
        let w4_passes = ja["relative_l2"].as_f64().is_some_and(|v| v <= max_l2);
        let jb = if selection_only && w4_passes {
            skipped_w6 += 1;
            Value::Null
        } else {
            let (_, b) = write_source_matrix(
                &mut src,
                &mut AuditSink::default(),
                t,
                p.int8.get(name),
                Bits::Six,
                req.threads,
                refine,
                None,
            )?;
            b.json()
        };
        let chosen = if w4_passes {
            "w4a8"
        } else if jb["relative_l2"].as_f64().is_some_and(|v| v <= max_l2) {
            "w6a8"
        } else {
            "source"
        };
        recommended.insert(name.clone(), chosen);
        *counts.entry(chosen.to_owned()).or_default() += 1;
        reports.insert(
            name.clone(),
            json!({"w4a8":ja,"w6a8":jb,"chosen":chosen,"source_dtype":t.dtype}),
        );
        progress(&format!("{name}: {chosen}"));
    }
    Ok(
        json!({"schema":"ojon.w4a8_precision_audit.v1","source":req.source,"max_weight_relative_l2":max_l2,
        "grid_refinement":refine,"recommended_precision_map":recommended,"precision_counts":counts,"tensor_reports":reports,
        "selection_only":selection_only,"w6_trials_skipped":skipped_w6,
        "scope":"full selected weight reconstruction, not activation sensitivity or video quality",
        "runtime_verified":false,"video_quality_verified":false,"status":"AUDIT_ONLY"}),
    )
}

/// Choose the smallest existing native precision that meets the caller's
/// explicit reconstruction budget, then reuse the normal checkpoint writer.
/// No implicit quality claim: this is error against the decoded source, not
/// end-to-end activation or video quality.
pub fn adaptive(
    req: &Request,
    max_l2: f64,
    refine: bool,
    confirm: bool,
    mut progress: impl FnMut(&str),
) -> io::Result<Value> {
    use crate::models::weight_patch::sha256_file;
    if !max_l2.is_finite() || !(0. ..=1.).contains(&max_l2) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "max-l2 must be in [0,1]",
        ));
    }
    if confirm && req.output.exists() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "adaptive output already exists",
        ));
    }
    let source_hash = sha256_file(&req.source)?;
    let audit = audit_precision_mode(req, max_l2, refine, true, &mut progress)?;
    if sha256_file(&req.source)? != source_hash {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "source changed during adaptive audit",
        ));
    }
    let policy: PrecisionMap = serde_json::from_value(audit["recommended_precision_map"].clone())?;
    let converted = policy
        .values()
        .filter(|p| matches!(p, Precision::W4a8 | Precision::W6a8))
        .count();
    if converted == 0 {
        return Ok(
            json!({"schema":"ojon.adaptive_int8.v1","status":"SOURCE_RETAINED","source":req.source,
            "source_sha256":source_hash,"max_weight_relative_l2":max_l2,"audit":audit,
            "reason":"No selected lower precision passed; no duplicate checkpoint written.",
            "output_written":false,"runtime_verified":false,"video_quality_verified":false}),
        );
    }
    let plan = describe_plan_with_refinement(req, &policy, refine)?;
    if plan["estimated_output_bytes"].as_u64().unwrap_or(u64::MAX)
        >= plan["source_bytes"].as_u64().unwrap_or(0)
    {
        return Ok(
            json!({"schema":"ojon.adaptive_int8.v1","status":"SOURCE_RETAINED","source_sha256":source_hash,
            "audit":audit,"plan":plan,"reason":"No net storage saving; source retained.","output_written":false,
            "runtime_verified":false,"video_quality_verified":false}),
        );
    }
    let receipt = if confirm {
        Some(run_guarded(
            req,
            &policy,
            refine,
            false,
            None,
            &mut progress,
            || false,
            Some((&source_hash, max_l2)),
        )?)
    } else {
        None
    };
    Ok(
        json!({"schema":"ojon.adaptive_int8.v1","status":if receipt.is_some(){"WRITTEN_WEIGHT_GATE_PASSED"}else{"PLAN_ONLY"},
        "source_sha256":source_hash,"max_weight_relative_l2":max_l2,"audit":audit,"plan":plan,
        "output_written":receipt.is_some(),"receipt":receipt,"runtime_verified":false,"video_quality_verified":false}),
    )
}

#[derive(serde::Serialize, serde::Deserialize)]
struct ResumeSpec {
    #[serde(default)]
    int8_algorithm: u8,
    source_bytes: u64,
    expected_bytes: u64,
    bits: usize,
    refine: bool,
    layers: Vec<String>,
    policy: PrecisionMap,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct ResumeEntry {
    was_fitted: bool,
    stats: Option<ErrorStats>,
    report: Option<Value>,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct ResumeState {
    spec: ResumeSpec,
    completed: BTreeMap<String, ResumeEntry>,
}

fn save_resume_state(path: &Path, state: &ResumeState) -> io::Result<()> {
    let tmp = path.with_extension("json.tmp");
    let bytes = serde_json::to_vec(state)?;
    fs::write(&tmp, &bytes)?;
    fs::rename(&tmp, path)
}

/// Plan, then stream. Returns a JSON receipt. Never overwrites `output`.
pub fn run(req: &Request, progress: impl FnMut(&str)) -> io::Result<Value> {
    run_with_policy(req, &PrecisionMap::new(), progress)
}
pub fn run_with_policy(
    req: &Request,
    policy: &PrecisionMap,
    progress: impl FnMut(&str),
) -> io::Result<Value> {
    run_with_refinement(req, policy, false, progress)
}
pub fn run_with_refinement(
    req: &Request,
    policy: &PrecisionMap,
    refine: bool,
    progress: impl FnMut(&str),
) -> io::Result<Value> {
    run_with_refinement_cancellable(req, policy, refine, progress, || false)
}
pub fn run_with_refinement_cancellable(
    req: &Request,
    policy: &PrecisionMap,
    refine: bool,
    progress: impl FnMut(&str),
    cancelled: impl Fn() -> bool,
) -> io::Result<Value> {
    run_with_options_cancellable(req, policy, refine, false, progress, cancelled)
}
pub fn run_with_options_cancellable(
    req: &Request,
    policy: &PrecisionMap,
    refine: bool,
    resume: bool,
    progress: impl FnMut(&str),
    cancelled: impl Fn() -> bool,
) -> io::Result<Value> {
    run_guarded(req, policy, refine, resume, None, progress, cancelled, None)
}
pub fn run_with_calibration_cancellable(
    req: &Request,
    policy: &PrecisionMap,
    refine: bool,
    resume: bool,
    calibration: &Calibration<'_>,
    progress: impl FnMut(&str),
    cancelled: impl Fn() -> bool,
) -> io::Result<Value> {
    run_guarded(
        req,
        policy,
        refine,
        resume,
        Some(calibration),
        progress,
        cancelled,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_guarded(
    req: &Request,
    policy: &PrecisionMap,
    refine: bool,
    resume: bool,
    calibration: Option<&Calibration<'_>>,
    mut progress: impl FnMut(&str),
    cancelled: impl Fn() -> bool,
    gate: Option<(&str, f64)>,
) -> io::Result<Value> {
    let check_cancel = || {
        if cancelled() {
            Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "Quantization cancelled",
            ))
        } else {
            Ok(())
        }
    };
    check_cancel()?;
    let trace_hash_matched = if let Some(cal) = calibration {
        let (_, matched) = super::ldlq::validate_trace_source(&req.source, cal.trace, cal.strict_hash)?;
        Some(matched)
    } else {
        None
    };
    if req.output.exists() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("{} exists", req.output.display()),
        ));
    }
    let Prepared {
        tensors,
        metadata,
        entries,
        actions: plan,
        int8,
    } = prepare(req, policy)?;
    let quantized = plan.iter().filter(|p| p.1.is_some()).count();
    let part = req.output.with_extension("safetensors.part");
    let resume_path = req.output.with_extension("safetensors.part.resume.json");
    let started = Instant::now();
    let source_bytes = fs::metadata(&req.source)?.len();
    let mut src = File::open(&req.source)?;
    let head = header(&entries, &metadata);
    let expected_bytes = head.len() as u64 + entries.iter().map(|e| e.bytes).sum::<u64>();
    let mut action_offsets = Vec::with_capacity(plan.len());
    let mut cursor = head.len() as u64;
    for (name, quant) in &plan {
        action_offsets.push(cursor);
        let t = &tensors[name];
        cursor += match quant {
            None => t.bytes,
            Some(bits) => quant_entries(
                name.trim_end_matches(".weight"),
                t.shape[0],
                int8.get(name).map_or(t.shape[1], Int8Source::logical_cols),
                *bits,
            )
            .iter()
            .map(|e| e.bytes)
            .sum::<u64>(),
        };
    }
    let mut exec_order: Vec<usize> = (0..plan.len()).collect();
    exec_order.sort_by_key(|&idx| tensors[&plan[idx].0].offset);

    let spec = ResumeSpec {
        int8_algorithm: if int8.is_empty() { 0 } else { 2 },
        source_bytes,
        expected_bytes,
        bits: req.bits.count(),
        refine,
        layers: req.layers.clone(),
        policy: policy.clone(),
    };

    let (temp, mut guard, mut state) = if resume && part.exists() && resume_path.exists() {
        if fs::metadata(&part)?.len() != expected_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "existing partial checkpoint size does not match planned output",
            ));
        }
        let saved: ResumeState = serde_json::from_slice(&fs::read(&resume_path)?)?;
        if serde_json::to_vec(&saved.spec)? != serde_json::to_vec(&spec)? {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "existing resume state does not match current source/options",
            ));
        }
        let f = File::options().read(true).write(true).open(&part)?;
        progress(&format!(
            "Resuming from existing partial checkpoint ({}/{} tensors completed)",
            saved.completed.len(),
            plan.len()
        ));
        (f, PartialOutput(PathBuf::new()), saved)
    } else {
        let f = File::options().write(true).create_new(true).open(&part)?;
        f.set_len(expected_bytes)?;
        let guard = if resume {
            PartialOutput(PathBuf::new())
        } else {
            PartialOutput(part.clone())
        };
        let state = ResumeState {
            spec,
            completed: BTreeMap::new(),
        };
        (f, guard, state)
    };

    let mut out = BufWriter::with_capacity(16 << 20, temp);
    if state.completed.is_empty() {
        out.seek(SeekFrom::Start(0))?;
        out.write_all(&head)?;
        out.flush()?;
        if resume {
            save_resume_state(&resume_path, &state)?;
        }
    }

    let mut fitted = Vec::new();
    let mut errors = BTreeMap::<String, Value>::new();
    let mut total = ErrorStats::default();
    for (name, _) in &plan {
        if let Some(done) = state.completed.get(name) {
            if done.was_fitted {
                fitted.push(name.clone());
            }
            if let (Some(st), Some(rep)) = (&done.stats, &done.report) {
                errors.insert(name.clone(), rep.clone());
                total.combine(st);
            }
        }
    }

    let mut pending_copy_saves = 0usize;
    let (mut ldlq_count, mut gptaq_count, mut als_count) = (0usize, 0usize, 0usize);
    for (step, &idx) in exec_order.iter().enumerate() {
        let (name, quant) = &plan[idx];
        if state.completed.contains_key(name) {
            continue;
        }
        check_cancel()?;
        let t = &tensors[name];
        src.seek(SeekFrom::Start(t.offset))?;
        out.seek(SeekFrom::Start(action_offsets[idx]))?;
        let Some(bits) = *quant else {
            let copied = io::copy(&mut (&mut src).take(t.bytes), &mut out)?;
            if copied != t.bytes {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("short copy of {name}"),
                ));
            }
            if resume {
                state.completed.insert(
                    name.clone(),
                    ResumeEntry {
                        was_fitted: false,
                        stats: None,
                        report: None,
                    },
                );
                pending_copy_saves += 1;
                if pending_copy_saves >= 32 {
                    out.flush()?;
                    save_resume_state(&resume_path, &state)?;
                    pending_copy_saves = 0;
                }
            }
            continue;
        };
        let (n, k) = (
            t.shape[0],
            int8.get(name).map_or(t.shape[1], Int8Source::logical_cols),
        );
        let prepared_cal = if let Some(cal) = calibration {
            if let Some(ql) = cal.trace.layers.get(name) {
                let quant_refs: Vec<&[f32]> = ql.samples.iter().map(|s| s.input.as_slice()).collect();
                let clean_refs: Option<Vec<&[f32]>> = cal
                    .clean_trace
                    .and_then(|ct| ct.layers.get(name))
                    .map(|l| l.samples.iter().map(|s| s.input.as_slice()).collect());
                let gptaq = super::ldlq::prepare_gptaq_blocks(
                    clean_refs.as_deref(),
                    &quant_refs,
                    k,
                    cal.damp,
                    if clean_refs.is_some() { cal.gptaq_alpha } else { 0.0 },
                )
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
                Some((gptaq, cal.gptaq_max_rel_shift))
            } else {
                None
            }
        } else {
            None
        };
        let quantizer_tag = match &prepared_cal {
            Some((g, _)) if !g.shifts.is_empty() => {
                gptaq_count += 1;
                "fitq_gptaq"
            }
            Some(_) => {
                ldlq_count += 1;
                "fitq_ldlq"
            }
            None => {
                als_count += 1;
                "ojon_als"
            }
        };
        out.write_all(json!({"format":format_name(bits)}).to_string().as_bytes())?;
        let (was_fitted, stats) = write_source_matrix(
            &mut src,
            &mut out,
            t,
            int8.get(name),
            bits,
            req.threads,
            refine,
            prepared_cal.as_ref().map(|(g, cap)| stream::LdlqCalibration {
                gptaq: g,
                max_rel_shift: *cap,
            }),
        )?;
        if was_fitted {
            fitted.push(name.clone());
        }
        let mut report = stats.json();
        report["format"] = json!(format_name(bits));
        report["quantizer"] = json!(quantizer_tag);
        errors.insert(name.clone(), report.clone());
        total.combine(&stats);
        if resume {
            state.completed.insert(
                name.clone(),
                ResumeEntry {
                    was_fitted,
                    stats: Some(stats),
                    report: Some(report),
                },
            );
            out.flush()?;
            save_resume_state(&resume_path, &state)?;
            pending_copy_saves = 0;
        }
        progress(&format!(
            "[{}/{}] {name} {n}x{k} -> {}",
            step + 1,
            plan.len(),
            format_name(bits)
        ));
    }
    progress("Finalizing: flushing and validating the checkpoint");
    out.flush()
        .map_err(|e| io::Error::new(e.kind(), format!("Final checkpoint flush: {e}")))?;
    out.get_ref()
        .sync_all()
        .map_err(|e| io::Error::new(e.kind(), format!("Final checkpoint sync: {e}")))?;
    drop(out);
    if fs::metadata(&part)?.len() != expected_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "W4A8 output length differs from the planned header",
        ));
    }
    let checked = read_safetensors_header(&part)?;
    if checked.len() != entries.len()
        || entries.iter().any(|e| {
            checked
                .get(&e.name)
                .is_none_or(|t| t.dtype != e.dtype || t.shape != e.shape || t.bytes != e.bytes)
        })
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "W4A8 output tensor catalog differs from the planned header",
        ));
    }
    check_cancel()?;
    if let Some((hash, limit)) = gate {
        // Recheck every actual converted tensor before publication, not merely
        // the planned choice. Check the source's content identity after writing.
        if errors.len() != quantized
            || errors
                .values()
                .any(|r| !r["relative_l2"].as_f64().is_some_and(|v| v <= limit))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "adaptive reconstruction budget exceeded",
            ));
        }
        if crate::models::weight_patch::sha256_file(&req.source)? != hash {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "source changed during adaptive conversion",
            ));
        }
    }
    progress("Publishing validated checkpoint (no overwrite)");
    publish_validated(&part, &req.output, &mut guard)?;
    let _ = fs::remove_file(&resume_path);
    let mut source_formats = BTreeSet::<&'static str>::new();
    for s in int8.values() {
        source_formats.insert(s.source_label());
    }
    Ok(json!({
        "schema": "ojon.w4a8_convert.v1",
        "source": req.source, "output": req.output, "format": format_name(req.bits),
        "tensors_quantized": quantized, "tensors_copied": plan.len() - quantized,
        "int8_source_tensors":int8.len(),"compatible_rotation_reused":int8.values().filter(|s|s.compatible_rotation()).count(),"full_precision_intermediate":false,
        "source_formats": source_formats,
        "calibrated_ldlq_layers": ldlq_count,
        "calibrated_gptaq_layers": gptaq_count,
        "als_fallback_layers": als_count,
        "trace_source_hash_matched": trace_hash_matched,
        "reconstruction_reference":"decoded source weights (not original BF16 for INT8/W6A8 input)",
        "source_bytes": source_bytes, "output_bytes": fs::metadata(&req.output)?.len(),
        "fitted_codebooks": fitted, "row_streaming": true, "grid_refinement":refine, "resumable": resume, "precision_override_count":policy.len(),
        "reconstruction":total.json(), "tensor_reconstruction":errors, "video_quality_verified":false,
        "seconds": started.elapsed().as_secs_f64().round(),
        "layout": "comfy-kitchen grouped INT8 (ConvRot 256, group 16, fp8 e4m3 s_rel, f32 s_channel)",
        "runtime_verified": false, "adaptive_weight_gate_passed":gate.is_some()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn native_int8_requantization_matches_decoded_float_and_preserves_unselected() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("ojon-int8-{stamp}"));
        fs::create_dir(&dir).unwrap();
        struct Clean(PathBuf);
        impl Drop for Clean {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _clean = Clean(dir.clone());
        let source = dir.join("int8.safetensors");
        let dense = dir.join("dense.safetensors");
        let (n, k) = (3usize, 256usize);
        let name = "blocks.0.self_attn.q.weight";
        let other = "blocks.0.self_attn.k";
        let raw: Vec<u8> = (0..n * k)
            .map(|i| ((i * 37 % 255) as i16 - 127) as i8 as u8)
            .collect();
        let scales = [0.015625f32, 0.03125, 0.0078125];
        let scale_bytes: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
        let conf =
            br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#.to_vec();
        let mut entries = Vec::new();
        let mut payload = Vec::new();
        let mut add = |name: String, dtype: &'static str, shape: Vec<usize>, bytes: &[u8]| {
            entries.push(Entry {
                name,
                dtype,
                shape,
                bytes: bytes.len() as u64,
            });
            payload.extend_from_slice(bytes);
        };
        for stem in ["blocks.0.self_attn.q", other] {
            add(format!("{stem}.weight"), "I8", vec![n, k], &raw);
            add(
                format!("{stem}.weight_scale"),
                "F32",
                vec![n, 1],
                &scale_bytes,
            );
            add(format!("{stem}.comfy_quant"), "U8", vec![conf.len()], &conf);
        }
        let mut bytes = header(&entries, &Default::default());
        bytes.extend(payload);
        fs::write(&source, &bytes).unwrap();
        let mut floats = Vec::new();
        for (r, s) in raw.chunks_exact(k).zip(scales) {
            let rotated: Vec<f32> = r.iter().map(|&x| x as i8 as f32 * s).collect();
            // Independent dense Kronecker Hadamard reference.
            for i in 0..k {
                let mut sum = 0f32;
                for (j, &v) in rotated.iter().enumerate() {
                    let (mut a, mut b, mut sign) = (i, j, 1f32);
                    for _ in 0..4 {
                        if (a % 4 + b % 4) == 3 {
                            sign = -sign;
                        }
                        a /= 4;
                        b /= 4;
                    }
                    sum += sign * v;
                }
                floats.push(sum / 16.);
            }
        }
        let float_bytes: Vec<u8> = floats.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut b = header(
            &[Entry {
                name: name.into(),
                dtype: "F32",
                shape: vec![n, k],
                bytes: float_bytes.len() as u64,
            }],
            &Default::default(),
        );
        b.extend(float_bytes);
        fs::write(&dense, b).unwrap();
        // Compare reconstructed source with independent dense reference first.
        let cat = read_safetensors_header(&source).unwrap();
        let mut input = File::open(&source).unwrap();
        let spec = Int8Source::inspect(&mut input, name, &cat[name], &cat).unwrap();
        let (mut view, logical) = spec.open(&mut input, &cat[name]).unwrap();
        let mut decoded = Vec::new();
        view.read_to_end(&mut decoded).unwrap();
        assert_eq!(decoded.len() as u64, logical.bytes);
        for (x, y) in decoded.as_chunks::<4>().0.iter().zip(&floats) {
            assert!((f32::from_le_bytes(*x) - y).abs() < 1e-4);
        }
        // Small unaligned reads and seeking are part of the virtual reader contract.
        view.seek(SeekFrom::Start(1021)).unwrap();
        let mut odd = [0u8; 11];
        view.read_exact(&mut odd).unwrap();
        assert_eq!(&odd, &decoded[1021..1032]);
        // Compare the entire quantized payload to the exact decoded virtual source.
        let mut b = header(
            &[Entry {
                name: name.into(),
                dtype: "F32",
                shape: vec![n, k],
                bytes: decoded.len() as u64,
            }],
            &Default::default(),
        );
        b.extend(&decoded);
        fs::write(&dense, b).unwrap();
        let tensor_bytes = |p: &Path, k: &str| {
            let t = read_safetensors_header(p).unwrap().remove(k).unwrap();
            let mut f = File::open(p).unwrap();
            f.seek(SeekFrom::Start(t.offset)).unwrap();
            let mut b = vec![0; t.bytes as usize];
            f.read_exact(&mut b).unwrap();
            b
        };
        for bits in [Bits::Four, Bits::Six] {
            let out = dir.join(format!("packed-{}.safetensors", bits.count()));
            let reference = dir.join(format!("reference-{}.safetensors", bits.count()));
            let req = Request {
                source: source.clone(),
                output: out.clone(),
                bits,
                layers: vec!["blocks.*.self_attn.q".into()],
                threads: 2,
            };
            let plan = describe_plan(&req).unwrap();
            assert_eq!(plan["int8_source_tensors"], 1);
            assert_eq!(plan["compatible_rotation_reused"], 1);
            let receipt = run(&req, |_| {}).unwrap();
            assert_eq!(receipt["int8_source_tensors"], 1);
            assert_eq!(receipt["output_bytes"], plan["estimated_output_bytes"]);
            let ref_req = Request {
                source: dense.clone(),
                output: reference.clone(),
                ..req
            };
            run(&ref_req, |_| {}).unwrap();
            let c = read_safetensors_header(&out).unwrap();
            assert!(!c.contains_key("blocks.0.self_attn.q.weight_scale"));
            for k in read_safetensors_header(&reference).unwrap().keys() {
                assert_eq!(tensor_bytes(&out, k), tensor_bytes(&reference, k), "{k}");
            }
            for suffix in ["weight", "weight_scale", "comfy_quant"] {
                let k = format!("{other}.{suffix}");
                assert_eq!(tensor_bytes(&out, &k), tensor_bytes(&source, &k));
            }
        }
        assert_eq!(fs::read(&source).unwrap(), bytes);
        let adaptive_req = Request {
            source: source.clone(),
            output: dir.join("adaptive.safetensors"),
            bits: Bits::Four,
            layers: vec!["blocks.*.self_attn.q".into()],
            threads: 2,
        };
        let retained = adaptive(&adaptive_req, 0., false, true, |_| {}).unwrap();
        assert_eq!(retained["status"], "SOURCE_RETAINED");
        assert!(!adaptive_req.output.exists());
        let audit = adaptive(&adaptive_req, 1., false, false, |_| {}).unwrap();
        assert_eq!(audit["status"], "PLAN_ONLY");
        assert!(!adaptive_req.output.exists());
        let executed = adaptive(&adaptive_req, 1., false, true, |_| {}).unwrap();
        assert_eq!(executed["status"], "WRITTEN_WEIGHT_GATE_PASSED");
        assert_eq!(executed["receipt"]["adaptive_weight_gate_passed"], true);
        assert_eq!(
            executed["receipt"]["output_bytes"],
            audit["plan"]["estimated_output_bytes"]
        );
        assert_eq!(fs::read(&source).unwrap(), bytes);
        assert!(adaptive(&adaptive_req, 1., false, true, |_| {}).is_err());
        // Explicitly reject unsupported packed metadata; never publish a corrupt output.
        let bad = dir.join("bad.safetensors");
        let mut corrupt = bytes.clone();
        let t = &cat["blocks.0.self_attn.q.comfy_quant"];
        corrupt[t.offset as usize] = b'!';
        fs::write(&bad, corrupt).unwrap();
        let req = Request {
            source: bad,
            output: dir.join("rejected.safetensors"),
            bits: Bits::Four,
            layers: vec!["blocks.*.self_attn.q".into()],
            threads: 1,
        };
        assert!(run(&req, |_| {}).is_err());
        assert!(!req.output.exists());
    }

    #[test]
    fn p2_int8_rotation_reuse_quality_and_batch_benchmark() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("ojon-p2-{stamp}"));
        fs::create_dir(&dir).unwrap();
        struct Clean(PathBuf);
        impl Drop for Clean {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _clean = Clean(dir.clone());
        let path = dir.join("fixture.safetensors");
        let name = "blocks.0.self_attn.q.weight";
        let (n, k) = (64usize, 1024usize);
        let mut seed = 239u64;
        let raw: Vec<u8> = (0..n * k)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((seed >> 32) % 255) as i16 as u8 ^ 128
            })
            .collect();
        let scale: Vec<u8> = (0..n)
            .flat_map(|i| ((i + 1) as f32 * 0.00027317).to_le_bytes())
            .collect();
        for group in [0, 64, 256] {
            let conf =
                json!({"format":"int8_tensorwise","convrot":group!=0,"convrot_groupsize":group})
                    .to_string()
                    .into_bytes();
            let entries = [
                Entry {
                    name: name.into(),
                    dtype: "I8",
                    shape: vec![n, k],
                    bytes: raw.len() as u64,
                },
                Entry {
                    name: "blocks.0.self_attn.q.weight_scale".into(),
                    dtype: "F32",
                    shape: vec![n, 1],
                    bytes: scale.len() as u64,
                },
                Entry {
                    name: "blocks.0.self_attn.q.comfy_quant".into(),
                    dtype: "U8",
                    shape: vec![conf.len()],
                    bytes: conf.len() as u64,
                },
            ];
            let mut bytes = header(&entries, &Default::default());
            bytes.extend(&raw);
            bytes.extend(&scale);
            bytes.extend(conf);
            fs::write(&path, bytes).unwrap();
            let cat = read_safetensors_header(&path).unwrap();
            let t = &cat[name];
            let mut src = File::open(&path).unwrap();
            let spec = Int8Source::inspect(&mut src, name, t, &cat).unwrap();
            assert_eq!(spec.compatible_rotation(), group == 256);
            for bits in [Bits::Four, Bits::Six] {
                let mut old_times = Vec::new();
                let mut new_times = Vec::new();
                let (mut last_old, mut last_new) = (0., 0.);
                for _ in 0..3 {
                    let now = Instant::now();
                    let (mut view, logical) = spec.open(&mut src, t).unwrap();
                    let mut old = std::io::Cursor::new(Vec::new());
                    let (_, a) =
                        stream::write_matrix_mode(&mut view, &mut old, &logical, bits, 2, false)
                            .unwrap();
                    old_times.push(now.elapsed().as_secs_f64() * 1000.);
                    let now = Instant::now();
                    let mut new = std::io::Cursor::new(Vec::new());
                    let (_, b) = stream::write_int8_matrix(
                        &mut src, &mut new, t, &spec, super::super::matrix::Options { bits, threads: 2, refine: false }, None,
                    )
                    .unwrap();
                    new_times.push(now.elapsed().as_secs_f64() * 1000.);
                    last_old = (a.error_sq / a.source_sq).sqrt();
                    last_new = (b.error_sq / b.source_sq).sqrt();
                    assert_eq!(a.elements, b.elements);
                    assert!((a.source_sq - b.source_sq).abs() / a.source_sq < 1e-6);
                    assert!(
                        last_new <= last_old + 0.0002,
                        "group={group} bits={} {last_old} -> {last_new}",
                        bits.count()
                    );
                    assert!((a.max_abs - b.max_abs).abs() < 0.025);
                    if group != 256 {
                        assert_eq!(old.into_inner(), new.into_inner());
                    } else {
                        // Confirm coordinate-correct observation and independently
                        // accumulated error metrics against the no-observer path.
                        let mut observed = stream::ErrorStats::default();
                        let mut sink = AuditSink::default();
                        let (_, c) = stream::write_int8_matrix(
                            &mut src,
                            &mut sink,
                            t,
                            &spec,
                            super::super::matrix::Options { bits, threads: 2, refine: false },
                            Some(&mut |x, y| {
                                for (&x, &y) in x.iter().zip(y) {
                                    observed.add(x, y)?;
                                }
                                Ok(())
                            }),
                        )
                        .unwrap();
                        assert_eq!(observed.elements, c.elements);
                        assert!((c.error_sq - b.error_sq).abs() / b.error_sq < 1e-5);
                        assert!((c.max_abs - b.max_abs).abs() < 1e-5);
                    }
                }
                old_times.sort_by(f64::total_cmp);
                new_times.sort_by(f64::total_cmp);
                println!("P2_BENCH group={group} bits={} rows={n} cols={k} P1_ms={:.3} P2_ms={:.3} P1_L2={last_old:.8} P2_L2={last_new:.8}",bits.count(),old_times[1],new_times[1]);
            }
        }
    }

    fn optional_comfy_interop(source: &Path, output: &Path, tensor_name: &str) {
        let Some(python) = std::env::var_os("OJON_W4A8_INTEROP_PYTHON") else {
            return;
        };
        let script = r#"
import importlib.util, json, sys, torch, comfy_kitchen as ck
from safetensors.torch import load_file

source, quant = load_file(sys.argv[1]), load_file(sys.argv[2])
name = sys.argv[3]
prefix = name.removesuffix('.weight')
weights = source[name].to(torch.float32)
config = json.loads(bytes(quant[prefix + '.comfy_quant'].tolist()))
assert config['format'] == 'asym_w4a8_int8'
q = quant[name]
s_rel = quant[prefix + '.weight_s_rel']
s_channel = quant[prefix + '.weight_s_channel']
codebook = quant[prefix + '.weight_codebook']
assert q.dtype == torch.int8 and s_rel.dtype == torch.float8_e4m3fn
with ck.use_backend('eager'):
    back = ck.tensor.dequantize_w4a8_int8_weight(
        q, s_rel, s_channel, codebook=codebook, output_dtype=torch.float32)
    x = torch.linspace(-0.5, 0.5, weights.shape[1]).reshape(1, -1)
    y = ck.tensor.w4a8_int8_linear(
        x, q, s_rel, s_channel, codebook=codebook, out_dtype=torch.float32)
assert back.shape == weights.shape and torch.isfinite(back).all()
relative_error = (back - weights).norm().item() / weights.norm().item()
assert relative_error < 0.25, f'weight relative error: {relative_error}'
assert y.shape == (1, weights.shape[0]) and torch.isfinite(y).all()
assert torch.allclose(y, x @ back.T, atol=0.05, rtol=0.05)

# Exercise the actual optional nn.Linear replacement path on a 3-D sequence
# input, with nonzero bias. This is a CPU module-forward smoke test, not Echo.
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location('ojon_w4a8_bridge', sys.argv[4])
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)
root, node = torch.nn.Module(), None
node = root
for segment in prefix.split('.')[:-1]:
    child = torch.nn.Module()
    node.add_module(segment, child)
    node = child
leaf = prefix.split('.')[-1]
original = torch.nn.Linear(weights.shape[1], weights.shape[0], bias=True)
with torch.no_grad():
    original.weight.copy_(weights)
    original.bias.copy_(torch.linspace(-0.1, 0.1, weights.shape[0]))
node.add_module(leaf, original)
replaced = bridge.replace_w4a8_linears(root, sys.argv[2], layer_names=[prefix], backend='eager')
assert replaced == [prefix]
packed_module = root.get_submodule(prefix)
assert isinstance(packed_module, bridge.PackedW4A8Linear)
x3 = torch.linspace(-0.5, 0.5, 6 * weights.shape[1]).reshape(2, 3, weights.shape[1])
actual = packed_module(x3)
expected = torch.nn.functional.linear(x3, back, original.bias)
assert actual.shape == expected.shape
assert torch.allclose(actual, expected, atol=0.05, rtol=0.05)
bf16_input = x3.to(torch.bfloat16)
bf16_actual = packed_module(bf16_input)
bf16_expected = torch.nn.functional.linear(bf16_input.float(), back, original.bias)
assert bf16_actual.dtype == torch.bfloat16 and bf16_actual.shape == expected.shape
assert torch.allclose(bf16_actual.float(), bf16_expected, atol=0.15, rtol=0.10)
print(f'Ojon W4A8 nn.Linear replacement PASS; tensor={name}; sequence shape={tuple(actual.shape)}')

# The low-memory loader must materialise only packed weights plus remaining
# base tensors. Test on an actual meta model and a tiny base fallback archive.
import tempfile
from pathlib import Path
from accelerate import init_empty_weights
from safetensors.torch import save_file
with tempfile.TemporaryDirectory() as tempdir:
    extra_weight = torch.full((weights.shape[0], weights.shape[1]), 0.125)
    extra_bias = torch.linspace(-0.2, 0.2, weights.shape[0])
    fallback = str(Path(tempdir) / 'base.safetensors')
    save_file({'extra.weight': extra_weight, 'extra.bias': extra_bias}, fallback)
    with init_empty_weights():
        streaming = torch.nn.Module()
        node = streaming
        for segment in prefix.split('.')[:-1]:
            child = torch.nn.Module()
            node.add_module(segment, child)
            node = child
        node.add_module(prefix.split('.')[-1], torch.nn.Linear(weights.shape[1], weights.shape[0], bias=False))
        streaming.add_module('extra', torch.nn.Linear(weights.shape[1], weights.shape[0], bias=True))
    assert all(p.is_meta for p in streaming.parameters())
    try:
        bridge.load_w4a8_meta_model(streaming, sys.argv[2], dtype=torch.float32, backend='eager')
        raise AssertionError('missing fallback should fail before mutation')
    except ValueError as exc:
        assert 'extra.' in str(exc)
    assert all(p.is_meta for p in streaming.parameters())
    selected_names = bridge.load_w4a8_meta_model(
        streaming, sys.argv[2], fallback_path=fallback, dtype=torch.float32, backend='eager')
    assert selected_names == [prefix]
    assert all(not p.is_meta for p in streaming.parameters())
    assert isinstance(streaming.get_submodule(prefix), bridge.PackedW4A8Linear)
    assert torch.equal(streaming.extra.weight, extra_weight)
    assert torch.equal(streaming.extra.bias, extra_bias)
    packed_forward = streaming.get_submodule(prefix)(x3)
    assert torch.allclose(packed_forward, torch.nn.functional.linear(x3, back), atol=0.05, rtol=0.05)
    assert torch.allclose(streaming.extra(x3), torch.nn.functional.linear(x3, extra_weight, extra_bias))
print(f'Ojon W4A8 meta/streaming loader PASS; tensor={name}; dense packed weight never allocated')
print(f'Comfy-Kitchen eager W4A8 interop PASS; tensor={name}; relative weight error={relative_error:.4f}')
"#;
        let result = std::process::Command::new(python)
            .arg("-c")
            .arg(script)
            .arg(source)
            .arg(output)
            .arg(tensor_name)
            .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/quant/w4a8/torch_bridge.py"))
            .output()
            .expect("launch W4A8 interop interpreter");
        assert!(
            result.status.success(),
            "interop failure: {} {}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        println!("{}", String::from_utf8_lossy(&result.stdout));
    }

    #[test]
    fn layer_globs_match_one_segment_per_star() {
        assert!(glob("blocks.*.mlp.fc1", "blocks.12.mlp.fc1"));
        assert!(!glob("blocks.*.mlp.fc1", "token_refiner.blocks.0.mlp.fc1"));
        assert!(!glob("blocks.*.mlp.fc1", "blocks.1.mlp.fc2"));
        assert_eq!(
            layer_family("blocks.12.self_attn.q.weight"),
            "blocks.*.self_attn.q.weight"
        );
    }

    #[test]
    fn selected_requires_a_float_matrix() {
        let req = Request {
            source: PathBuf::new(),
            output: PathBuf::new(),
            bits: Bits::Four,
            layers: h3_default_layers(),
            threads: 1,
        };
        let mut t = TensorLoc {
            file: PathBuf::new(),
            offset: 0,
            dtype: "F32".into(),
            shape: vec![2, 256],
            bytes: 2048,
        };
        assert!(selected(&req, "blocks.0.mlp.fc1.weight", &t));
        t.dtype = "I8".into();
        assert!(!selected(&req, "blocks.0.mlp.fc1.weight", &t));
    }

    #[test]
    fn wan_profile_matches_transformer_matrices_but_not_norms_or_other_models() {
        let req = Request {
            source: PathBuf::new(),
            output: PathBuf::new(),
            bits: Bits::Four,
            layers: wan_default_layers(),
            threads: 1,
        };
        let mut t = TensorLoc {
            file: PathBuf::new(),
            offset: 0,
            dtype: "BF16".into(),
            shape: vec![64, 256],
            bytes: 32768,
        };
        assert!(selected(&req, "blocks.0.self_attn.q.weight", &t));
        assert!(selected(
            &req,
            "transformer_blocks.12.self_attn.q.weight",
            &t
        ));
        assert!(selected(&req, "blocks.0.cross_attn.k_img.weight", &t));
        assert!(!selected(&req, "blocks.0.cross_attn.k_audio.weight", &t));
        assert!(!selected(&req, "blocks.0.cross_attn.q_audio.weight", &t));
        assert!(!selected(&req, "blocks.0.cross_attn.v_audio.weight", &t));
        assert!(!selected(&req, "blocks.0.norm1.weight", &t));
        assert!(!selected(&req, "text_embedding.weight", &t));
        t.shape = vec![64, 255];
        assert!(!selected(&req, "blocks.0.self_attn.q.weight", &t));
    }

    #[test]
    fn publish_failure_retains_validated_checkpoint_and_never_overwrites() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("ojon-publish-{}-{stamp}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let part = dir.join("model.safetensors.part");
        let output = dir.join("model.safetensors");
        fs::write(&part, b"completed checkpoint").unwrap();
        fs::write(&output, b"existing destination").unwrap();
        {
            let mut guard = PartialOutput(part.clone());
            let err = publish_validated(&part, &output, &mut guard).unwrap_err();
            assert!(err.to_string().contains("Validated checkpoint retained"));
        }
        assert_eq!(fs::read(&part).unwrap(), b"completed checkpoint");
        assert_eq!(fs::read(&output).unwrap(), b"existing destination");
        fs::remove_file(&output).unwrap();
        let mut guard = PartialOutput(part.clone());
        publish_validated(&part, &output, &mut guard).unwrap();
        assert_eq!(fs::read(&output).unwrap(), b"completed checkpoint");
        assert!(!part.exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn converts_and_verifies_header_while_preserving_other_payloads() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base =
            std::env::temp_dir().join(format!("ojon-w4a8-test-{}-{stamp}", std::process::id()));
        fs::create_dir(&base).unwrap();
        let source = base.join("original.safetensors");
        let output = base.join("converted.safetensors");
        let mut weights = Vec::new();
        for i in 0..512 {
            weights.extend_from_slice(&((i as f32 - 256.0) / 512.0).to_le_bytes());
        }
        let unchanged = vec![0xA5u8; 2 << 20];
        let entries = vec![
            Entry {
                name: "blocks.0.mlp.fc1.weight".into(),
                dtype: "F32",
                shape: vec![2, 256],
                bytes: weights.len() as u64,
            },
            Entry {
                name: "untouched.blob".into(),
                dtype: "U8",
                shape: vec![unchanged.len()],
                bytes: unchanged.len() as u64,
            },
        ];
        {
            let mut f = File::create(&source).unwrap();
            f.write_all(&header(&entries, &Map::new())).unwrap();
            f.write_all(&weights).unwrap();
            f.write_all(&unchanged).unwrap();
        }
        let req = Request {
            source: source.clone(),
            output: output.clone(),
            bits: Bits::Four,
            layers: h3_default_layers(),
            threads: 1,
        };
        let planned = describe_plan(&req).unwrap();
        assert_eq!(planned["schema"], "ojon.w4a8_plan.v1");
        assert_eq!(planned["run_ready"], true);
        assert_eq!(planned["tensors_quantized"], 1);
        assert_eq!(planned["tensors_copied"], 1);
        assert_eq!(planned["requires_row_streaming"], false);
        let receipt = run(&req, |_| {}).unwrap();
        assert_eq!(receipt["tensors_quantized"], 1);
        assert_eq!(receipt["tensors_copied"], 1);
        assert_eq!(planned["estimated_output_bytes"], receipt["output_bytes"]);
        let catalog = read_safetensors_header(&output).unwrap();
        assert_eq!(catalog["blocks.0.mlp.fc1.weight"].dtype, "I8");
        assert!(catalog.contains_key("blocks.0.mlp.fc1.weight_s_rel"));
        let loc = &catalog["untouched.blob"];
        let mut f = File::open(&output).unwrap();
        f.seek(SeekFrom::Start(loc.offset)).unwrap();
        let mut copied = vec![0u8; unchanged.len()];
        f.read_exact(&mut copied).unwrap();
        assert_eq!(copied, unchanged);
        assert!(!output.with_extension("safetensors.part").exists());

        optional_comfy_interop(&source, &output, "blocks.0.mlp.fc1.weight");

        // Simulate a destination collision after the expensive conversion has finished.
        let race = Request {
            source: source.clone(),
            output: base.join("race.safetensors"),
            bits: Bits::Four,
            layers: h3_default_layers(),
            threads: 1,
        };
        let race_part = race.output.with_extension("safetensors.part");
        let error = run(&race, |stage| {
            if stage.starts_with("Publishing validated checkpoint") {
                fs::write(&race.output, b"concurrent destination").unwrap();
            }
        })
        .unwrap_err();
        assert!(error.to_string().contains("Validated checkpoint retained"));
        assert_eq!(fs::read(&race.output).unwrap(), b"concurrent destination");
        assert_eq!(fs::read(&race_part).unwrap(), fs::read(&output).unwrap());
        assert_eq!(
            read_safetensors_header(&race_part).unwrap().len(),
            catalog.len()
        );

        // An existing partial output is not a scratch file we may truncate.
        let output2 = base.join("second.safetensors");
        let part2 = output2.with_extension("safetensors.part");
        fs::write(&part2, b"keep my checkpoint").unwrap();
        let req2 = Request {
            output: output2,
            ..req
        };
        let blocked = describe_plan(&req2).unwrap();
        assert_eq!(blocked["partial_exists"], true);
        assert_eq!(blocked["run_ready"], false);
        assert_eq!(
            run(&req2, |_| {}).unwrap_err().kind(),
            io::ErrorKind::AlreadyExists
        );
        assert_eq!(fs::read(&part2).unwrap(), b"keep my checkpoint");

        // Never silently overwrite a pre-existing tensor in the output header.
        let colliding = base.join("colliding.safetensors");
        let collision_entries = vec![
            Entry {
                name: "blocks.0.mlp.fc1.comfy_quant".into(),
                dtype: "U8",
                shape: vec![1],
                bytes: 1,
            },
            Entry {
                name: "blocks.0.mlp.fc1.weight".into(),
                dtype: "F32",
                shape: vec![2, 256],
                bytes: weights.len() as u64,
            },
        ];
        {
            let mut f = File::create(&colliding).unwrap();
            f.write_all(&header(&collision_entries, &Map::new()))
                .unwrap();
            f.write_all(&[0]).unwrap();
            f.write_all(&weights).unwrap();
        }
        let conflict = Request {
            source: colliding,
            output: base.join("conflict.safetensors"),
            bits: Bits::Four,
            layers: h3_default_layers(),
            threads: 1,
        };
        assert!(describe_plan(&conflict)
            .unwrap_err()
            .to_string()
            .contains("duplicate tensor name"));
        assert!(!conflict.output.exists());
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn mixed_policy_preserves_bf16_and_reports_actual_error() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("ojon-o1-o5-{}-{stamp}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());
        let src = dir.join("src.safetensors");
        let dst = dir.join("dst.safetensors");
        let names = [
            "blocks.0.mlp.fc1.weight",
            "blocks.1.mlp.fc1.weight",
            "blocks.2.mlp.fc1.weight",
        ];
        let data: Vec<u8> = (0..512)
            .flat_map(|i| (((i as f32 - 256.) / 256.).to_bits() >> 16).to_le_bytes()[..2].to_vec())
            .collect();
        let entries: Vec<_> = names
            .iter()
            .map(|name| Entry {
                name: (*name).into(),
                dtype: "BF16",
                shape: vec![2, 256],
                bytes: data.len() as u64,
            })
            .collect();
        let mut f = File::create(&src).unwrap();
        f.write_all(&header(&entries, &Map::new())).unwrap();
        for _ in &names {
            f.write_all(&data).unwrap();
        }
        drop(f);
        let req = Request {
            source: src,
            output: dst.clone(),
            bits: Bits::Four,
            layers: h3_default_layers(),
            threads: 2,
        };
        let policy = PrecisionMap::from([
            (names[1].into(), Precision::W6a8),
            (names[2].into(), Precision::Bf16),
        ]);
        let plan = describe_plan_with_policy(&req, &policy).unwrap();
        assert_eq!(plan["precision_counts"]["asym_w4a8_int8"], 1);
        assert_eq!(plan["precision_counts"]["w6a8_int8"], 1);
        assert_eq!(plan["precision_counts"]["BF16"], 1);
        let r = run_with_policy(&req, &policy, |_| {}).unwrap();
        assert_eq!(r["reconstruction"]["elements"], 1024);
        assert_eq!(r["video_quality_verified"], false);
        let cat = read_safetensors_header(&dst).unwrap();
        assert_eq!(cat[names[0]].shape, vec![2, 128]);
        assert_eq!(cat[names[1]].shape, vec![2, 192]);
        assert_eq!(cat[names[2]].dtype, "BF16");
        let mut f = File::open(&dst).unwrap();
        f.seek(SeekFrom::Start(cat[names[2]].offset)).unwrap();
        let mut copied = vec![0; data.len()];
        f.read_exact(&mut copied).unwrap();
        assert_eq!(copied, data);
        assert!(describe_plan_with_policy(
            &req,
            &PrecisionMap::from([("unknown".into(), Precision::W6a8)])
        )
        .is_err());
    }

    #[test]
    fn weight_audit_selects_source_or_smallest_passing_precision() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("ojon-o9-{}-{stamp}", std::process::id()));
        fs::create_dir(&base).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(base.clone());
        let source = base.join("src.safetensors");
        let name = "blocks.0.mlp.fc1.weight";
        let data: Vec<u8> = (0..512)
            .flat_map(|i| (((i * 73 % 997) as f32 - 498.) / 498.).to_le_bytes())
            .collect();
        let mut f = File::create(&source).unwrap();
        f.write_all(&header(
            &[Entry {
                name: name.into(),
                dtype: "F32",
                shape: vec![2, 256],
                bytes: data.len() as u64,
            }],
            &Map::new(),
        ))
        .unwrap();
        f.write_all(&data).unwrap();
        drop(f);
        let req = Request {
            source,
            output: base.join("out.safetensors"),
            bits: Bits::Four,
            layers: h3_default_layers(),
            threads: 2,
        };
        let strict = audit_precision(&req, 0., true, |_| {}).unwrap();
        assert_eq!(strict["recommended_precision_map"][name], "source");
        let loose = audit_precision(&req, 1., true, |_| {}).unwrap();
        assert_eq!(loose["recommended_precision_map"][name], "w4a8");
        for limit in [0., 0.02, 0.05, 1.] {
            let full = audit_precision(&req, limit, true, |_| {}).unwrap();
            let fast = audit_precision_mode(&req, limit, true, true, |_| {}).unwrap();
            assert_eq!(
                full["recommended_precision_map"],
                fast["recommended_precision_map"]
            );
            if full["recommended_precision_map"][name] == "w4a8" {
                assert_eq!(fast["w6_trials_skipped"], 1);
                assert!(fast["tensor_reports"][name]["w6a8"].is_null());
            } else {
                assert_eq!(fast["w6_trials_skipped"], 0);
                assert_eq!(
                    fast["tensor_reports"][name]["w6a8"],
                    full["tensor_reports"][name]["w6a8"]
                );
            }
        }
        assert!(!req.output.exists());
        let baseline = audit_precision(&req, 1., false, |_| {}).unwrap();
        assert!(
            loose["tensor_reports"][name]["w4a8"]["relative_l2"]
                .as_f64()
                .unwrap()
                <= baseline["tensor_reports"][name]["w4a8"]["relative_l2"]
                    .as_f64()
                    .unwrap()
                    + 1e-7
        );
        assert!(audit_precision(&req, 1.1, true, |_| {}).is_err());
    }
    #[test]
    fn oversized_matrix_header_preflight_and_failure_cleanup() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!(
            "ojon-large-preflight-{}-{stamp}",
            std::process::id()
        ));
        fs::create_dir(&base).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(base.clone());
        let source = base.join("large.safetensors");
        let output = base.join("converted.safetensors");
        let name = "blocks.0.mlp.fc1.weight";
        let n = 1_048_577usize;
        let k = 256usize;
        let bytes = (n * k * 2) as u64;
        let h = header(
            &[Entry {
                name: name.into(),
                dtype: "BF16",
                shape: vec![n, k],
                bytes,
            }],
            &Map::new(),
        );
        let mut f = File::create(&source).unwrap();
        f.write_all(&h).unwrap();
        f.set_len(h.len() as u64 + bytes).unwrap();
        // Deliberately fail on the first W6 batch, proving the large matrix
        // enters the streaming converter and leaves no published/partial file.
        f.seek(SeekFrom::Start(h.len() as u64)).unwrap();
        f.write_all(&0x7FC0u16.to_le_bytes()).unwrap();
        drop(f);
        let req = Request {
            source: source.clone(),
            output: output.clone(),
            bits: Bits::Six,
            layers: h3_default_layers(),
            threads: 2,
        };
        let plan = describe_plan(&req).unwrap();
        assert_eq!(plan["requires_row_streaming"], true);
        assert_eq!(plan["run_ready"], true);
        assert_eq!(plan["largest_selected_tensor_bytes"], bytes);
        assert!(!output.exists());
        assert!(run(&req, |_| {})
            .unwrap_err()
            .to_string()
            .contains("non-finite source weight"));
        assert!(!output.exists());
        assert!(!output.with_extension("safetensors.part").exists());
        assert_eq!(fs::metadata(source).unwrap().len(), h.len() as u64 + bytes);
    }

    #[test]
    fn optional_real_checkpoint_one_layer_comfy_interop() {
        let Some(real_path) = std::env::var_os("OJON_W4A8_REAL_SAFETENSORS") else {
            return;
        };
        assert!(
            std::env::var_os("OJON_W4A8_INTEROP_PYTHON").is_some(),
            "set OJON_W4A8_INTEROP_PYTHON for the real checkpoint interop test"
        );
        let real_path = PathBuf::from(real_path);
        let name = std::env::var("OJON_W4A8_REAL_TENSOR")
            .unwrap_or_else(|_| "blocks.0.self_attn.q.weight".to_owned());
        let tensors = read_safetensors_header(&real_path).unwrap();
        let loc = tensors.get(&name).expect("selected real tensor exists");
        let layer = name
            .strip_suffix(".weight")
            .expect("linear weight name")
            .to_owned();
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base =
            std::env::temp_dir().join(format!("ojon-real-w4a8-{}-{stamp}", std::process::id()));
        fs::create_dir(&base).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(base.clone());
        let source = base.join("one_original.safetensors");
        let output = base.join("one_quantized.safetensors");
        let req = Request {
            source: source.clone(),
            output: output.clone(),
            bits: Bits::Four,
            layers: vec![layer],
            threads: 1,
        };
        assert!(
            selected(&req, &name, loc),
            "real tensor must be ConvRot-compatible"
        );
        stream::row_bytes(loc).unwrap();
        {
            let entry = Entry {
                name: name.clone(),
                dtype: static_dtype(&loc.dtype).unwrap(),
                shape: loc.shape.clone(),
                bytes: loc.bytes,
            };
            let mut src = File::open(&real_path).unwrap();
            src.seek(SeekFrom::Start(loc.offset)).unwrap();
            let mut tiny = File::create(&source).unwrap();
            tiny.write_all(&header(&[entry], &Map::new())).unwrap();
            assert_eq!(
                io::copy(&mut src.take(loc.bytes), &mut tiny).unwrap(),
                loc.bytes
            );
        }
        let plan = describe_plan(&req).unwrap();
        assert_eq!(plan["tensors_quantized"], 1);
        let receipt = run(&req, |_| {}).unwrap();
        assert_eq!(receipt["tensors_quantized"], 1);
        optional_comfy_interop(&source, &output, &name);
    }

    #[test]
    fn resumable_conversion_recovers_after_cancel_and_matches_byte_for_byte() {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("ojon-resume-{}-{stamp}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        struct Cleanup(PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());
        let src = dir.join("src.safetensors");
        let fresh = dir.join("fresh.safetensors");
        let resumed = dir.join("resumed.safetensors");
        let names = [
            "blocks.0.mlp.fc1.weight",
            "blocks.1.mlp.fc1.weight",
            "blocks.2.mlp.fc1.weight",
        ];
        let data: Vec<u8> = (0..512)
            .flat_map(|i| (((i * 73 % 997) as f32 - 498.) / 498.).to_le_bytes())
            .collect();
        let extra = vec![0x5Au8; 1024];
        let mut entries: Vec<_> = names
            .iter()
            .map(|name| Entry {
                name: (*name).into(),
                dtype: "F32",
                shape: vec![2, 256],
                bytes: data.len() as u64,
            })
            .collect();
        entries.push(Entry {
            name: "untouched.blob".into(),
            dtype: "U8",
            shape: vec![extra.len()],
            bytes: extra.len() as u64,
        });
        let mut f = File::create(&src).unwrap();
        f.write_all(&header(&entries, &Map::new())).unwrap();
        for _ in &names {
            f.write_all(&data).unwrap();
        }
        f.write_all(&extra).unwrap();
        drop(f);

        let policy = PrecisionMap::from([(names[1].into(), Precision::W6a8)]);
        let req_fresh = Request {
            source: src.clone(),
            output: fresh.clone(),
            bits: Bits::Four,
            layers: h3_default_layers(),
            threads: 2,
        };
        let r_fresh =
            run_with_options_cancellable(&req_fresh, &policy, true, false, |_| {}, || false)
                .unwrap();

        let req_resumed = Request {
            output: resumed.clone(),
            ..req_fresh
        };
        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let err = run_with_options_cancellable(
            &req_resumed,
            &policy,
            true,
            true,
            |_| cancelled.store(true, std::sync::atomic::Ordering::SeqCst),
            || cancelled.load(std::sync::atomic::Ordering::SeqCst),
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Interrupted);
        assert!(resumed.with_extension("safetensors.part").exists());
        assert!(resumed
            .with_extension("safetensors.part.resume.json")
            .exists());

        let r_resumed =
            run_with_options_cancellable(&req_resumed, &policy, true, true, |_| {}, || false)
                .unwrap();
        assert_eq!(r_resumed["resumable"], true);
        assert_eq!(
            r_fresh["reconstruction"]["error_l2_squared"],
            r_resumed["reconstruction"]["error_l2_squared"]
        );
        assert_eq!(fs::read(&fresh).unwrap(), fs::read(&resumed).unwrap());
        assert!(!resumed.with_extension("safetensors.part").exists());
        assert!(!resumed
            .with_extension("safetensors.part.resume.json")
            .exists());
    }
}
