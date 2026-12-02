//! Native bounded-memory floating safetensors checkpoint merging.
//! Structural compatibility is necessary, not evidence of model lineage or generation quality.
use super::merge_math::{self, Rank, SphericalStats, Trim};
use super::spectral_merge::{self, Factors};
use crate::models::weight_patch::{read_safetensors_header, TensorLoc};
use crate::quant::packed::{decode_float, f32_f16};
use crate::quant::w4a8::st_writer::{header, Entry};
use serde::{Deserialize, Serialize};
#[path = "merge_search.rs"]
pub mod search;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const CHUNK: usize = 2 * 1024 * 1024;
const MAX_DONORS: usize = 8;
const MAX_RECIPE: u64 = 4 * 1024 * 1024;
fn invalid(s: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, s.into())
}
fn bad(s: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s.into())
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Method {
    Linear,
    Delta,
    Slerp,
    Ties,
    Spectral,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Donor {
    pub path: PathBuf,
    pub weight: f64,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub method: Method,
    pub anchor: PathBuf,
    #[serde(default)]
    pub base: Option<PathBuf>,
    pub donors: Vec<Donor>,
    /// Exact tensor names -> one coefficient per donor, in recipe order.
    #[serde(default)]
    pub tensor_weights: BTreeMap<String, Vec<f64>>,
    #[serde(default)]
    pub density: Option<f64>,
    #[serde(default)]
    pub scale: Option<f64>,
    #[serde(default)]
    pub rank: Option<usize>,
    #[serde(default)]
    pub oversample: Option<usize>,
    #[serde(default)]
    pub residual_scale: Option<f64>,
    #[serde(default)]
    pub seed: Option<u64>,
}
pub fn read_recipe(path: &Path) -> io::Result<Recipe> {
    let mut f = File::open(path)?;
    if f.metadata()?.len() > MAX_RECIPE {
        return Err(invalid("merge recipe exceeds 4 MiB"));
    }
    let mut raw = Vec::new();
    (&mut f).take(MAX_RECIPE + 1).read_to_end(&mut raw)?;
    if raw.len() as u64 > MAX_RECIPE {
        return Err(invalid("merge recipe exceeds 4 MiB"));
    }
    let mut r: Recipe = serde_json::from_slice(&raw)?;
    let dir = path
        .canonicalize()?
        .parent()
        .ok_or_else(|| invalid("recipe parent missing"))?
        .to_path_buf();
    r.anchor = dir.join(&r.anchor);
    if let Some(base) = &mut r.base {
        *base = dir.join(&*base);
    }
    for d in &mut r.donors {
        d.path = dir.join(&d.path);
    }
    Ok(r)
}
fn check_weights(method: Method, weights: &[f64], n: usize) -> io::Result<()> {
    if weights.len() != n || weights.iter().any(|w| !w.is_finite() || w.abs() > 4.) {
        return Err(invalid(
            "one finite coefficient in [-4,4] required per donor",
        ));
    }
    if matches!(method, Method::Linear | Method::Slerp)
        && (weights.iter().any(|w| *w < 0.) || weights.iter().sum::<f64>() > 1.)
    {
        return Err(invalid(
            "linear donor weights must be nonnegative and sum to at most one",
        ));
    }
    if method == Method::Ties && weights.iter().any(|w| *w < 0.) {
        return Err(invalid("TIES requires nonnegative donor weights"));
    }
    Ok(())
}
fn dtype(s: &str) -> io::Result<(&'static str, usize)> {
    match s {
        "BF16" => Ok(("BF16", 2)),
        "F16" => Ok(("F16", 2)),
        "F32" => Ok(("F32", 4)),
        _ => Err(invalid(format!(
            "merge requires original floating weights; unsupported {s}"
        ))),
    }
}
fn metadata(path: &Path) -> io::Result<Map<String, Value>> {
    // Same bounded header reader as the native quantizer.
    crate::quant::w4a8::convert::read_metadata(path)
}
struct Source {
    path: PathBuf,
    tensors: BTreeMap<String, TensorLoc>,
    meta: Map<String, Value>,
    bytes: u64,
    modified: Option<std::time::SystemTime>,
}
fn open_source(path: &Path) -> io::Result<Source> {
    let path = path.canonicalize()?;
    let info = fs::metadata(&path)?;
    if !info.is_file() {
        return Err(invalid("merge input must be a single safetensors file"));
    }
    let tensors = read_safetensors_header(&path)?;
    if tensors.is_empty() {
        return Err(invalid("empty checkpoint"));
    }
    for (name, t) in &tensors {
        if name.ends_with(".comfy_quant")
            || name.ends_with(".weight_s_rel")
            || name.ends_with(".weight_codebook")
        {
            return Err(invalid(format!("packed input tensor {name}")));
        }
        let (_, w) = dtype(&t.dtype)?;
        let expected = t
            .shape
            .iter()
            .try_fold(w as u64, |a, &b| a.checked_mul(b as u64))
            .ok_or_else(|| bad("shape overflow"))?;
        if expected != t.bytes {
            return Err(bad(format!("{name}: tensor size mismatch")));
        }
    }
    let meta = metadata(&path)?;
    if meta.contains_key("ojon.format") {
        return Err(invalid("packed Ojon format cannot be merged"));
    }
    Ok(Source {
        path,
        tensors,
        meta,
        bytes: info.len(),
        modified: info.modified().ok(),
    })
}
struct Prepared {
    sources: Vec<Source>,
    entries: Vec<Entry>,
    head: Vec<u8>,
    output: PathBuf,
    part: PathBuf,
    bytes: u64,
    weights: Vec<f64>,
    donor_start: usize,
    spectral_workspace_bytes: usize,
}
fn prepare(r: &Recipe, output: &Path) -> io::Result<Prepared> {
    prepare_internal(r, Some(output))
}
fn prepare_internal(r: &Recipe, destination: Option<&Path>) -> io::Result<Prepared> {
    if r.donors.is_empty() || r.donors.len() > MAX_DONORS {
        return Err(invalid("merge needs 1–8 donors"));
    }
    if matches!(r.method, Method::Delta | Method::Ties | Method::Spectral) != r.base.is_some() {
        return Err(invalid(
            "delta/TIES/spectral require base; linear/SLERP must not specify base",
        ));
    }
    if r.method == Method::Slerp && r.donors.len() != 1 {
        return Err(invalid("SLERP requires exactly one donor"));
    }
    if r.method != Method::Ties && (r.density.is_some() || r.scale.is_some()) {
        return Err(invalid("density and scale only apply to TIES"));
    }
    if r.method != Method::Spectral
        && (r.rank.is_some()
            || r.oversample.is_some()
            || r.residual_scale.is_some()
            || r.seed.is_some())
    {
        return Err(invalid(
            "rank, oversample, residual_scale and seed only apply to spectral",
        ));
    }
    let rank = r.rank.unwrap_or(8);
    let oversample = r.oversample.unwrap_or(8);
    let residual = r.residual_scale.unwrap_or(0.5);
    if rank == 0
        || rank > spectral_merge::MAX_RANK
        || oversample > spectral_merge::MAX_OVERSAMPLE
        || !residual.is_finite()
        || !(0. ..=1.).contains(&residual)
    {
        return Err(invalid(
            "spectral rank 1–64, oversample 0–16, residual_scale 0–1 required",
        ));
    }
    let density = r.density.unwrap_or(1.);
    let scale = r.scale.unwrap_or(1.);
    if !density.is_finite()
        || !(0. ..=1.).contains(&density)
        || !scale.is_finite()
        || !(0. ..=4.).contains(&scale)
    {
        return Err(invalid("TIES density must be in [0,1] and scale in [0,4]"));
    }
    let weights = r.donors.iter().map(|d| d.weight).collect::<Vec<_>>();
    check_weights(r.method, &weights, r.donors.len())?;
    let mut sources = vec![open_source(&r.anchor)?];
    if let Some(base) = &r.base {
        sources.push(open_source(base)?);
    }
    let donor_start = sources.len();
    let mut donor_paths = BTreeSet::new();
    for d in &r.donors {
        let s = open_source(&d.path)?;
        if !donor_paths.insert(s.path.clone()) {
            return Err(invalid("duplicate donor checkpoint"));
        }
        sources.push(s);
    }
    let anchor = &sources[0];
    for (name, w) in &r.tensor_weights {
        if !anchor.tensors.contains_key(name) {
            return Err(invalid(format!("unknown tensor override {name}")));
        }
        check_weights(r.method, w, r.donors.len())?;
    }
    for source in &sources[1..] {
        if source.tensors.len() != anchor.tensors.len() {
            return Err(invalid(format!(
                "tensor count mismatch: {}",
                source.path.display()
            )));
        }
        for (name, a) in &anchor.tensors {
            let b = source.tensors.get(name).ok_or_else(|| {
                invalid(format!(
                    "missing tensor {name} in {}",
                    source.path.display()
                ))
            })?;
            if a.shape != b.shape || a.dtype != b.dtype || a.bytes != b.bytes {
                return Err(invalid(format!(
                    "shape/dtype mismatch for {name} in {}",
                    source.path.display()
                )));
            }
        }
    }
    let (output, part) = if let Some(output) = destination {
        let parent = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."))
            .canonicalize()?;
        let name = output
            .file_name()
            .ok_or_else(|| invalid("missing output name"))?;
        let output = parent.join(name);
        if output.extension().and_then(|v| v.to_str()) != Some("safetensors") {
            return Err(invalid("output must end in .safetensors"));
        }
        let part = output.with_extension("safetensors.part");
        if fs::symlink_metadata(&output).is_ok() || fs::symlink_metadata(&part).is_ok() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "output or partial already exists",
            ));
        }
        (output, part)
    } else {
        (PathBuf::new(), PathBuf::new())
    };
    let entries = anchor
        .tensors
        .iter()
        .map(|(name, t)| {
            Ok(Entry {
                name: name.clone(),
                dtype: dtype(&t.dtype)?.0,
                shape: t.shape.clone(),
                bytes: t.bytes,
            })
        })
        .collect::<io::Result<Vec<_>>>()?;
    let mut spectral_workspace_bytes = 0;
    if r.method == Method::Spectral && residual != 1. {
        for e in &entries {
            if let [rows, cols] = e.shape.as_slice() {
                let active = r
                    .tensor_weights
                    .get(&e.name)
                    .unwrap_or(&weights)
                    .iter()
                    .filter(|w| **w != 0.)
                    .count();
                if active > 0 {
                    spectral_workspace_bytes = spectral_workspace_bytes.max(
                        spectral_merge::workspace(*rows, *cols, rank, oversample, active)?,
                    );
                }
            }
        }
    }
    let payload = entries
        .iter()
        .try_fold(0u64, |n, e| n.checked_add(e.bytes))
        .ok_or_else(|| bad("output size overflow"))?;
    let head = header(&entries, &anchor.meta);
    let bytes = payload
        .checked_add(head.len() as u64)
        .ok_or_else(|| bad("output size overflow"))?;
    Ok(Prepared {
        sources,
        entries,
        head,
        output,
        part,
        bytes,
        weights,
        donor_start,
        spectral_workspace_bytes,
    })
}
fn method_name(m: Method) -> &'static str {
    match m {
        Method::Linear => "linear",
        Method::Delta => "delta",
        Method::Slerp => "slerp",
        Method::Ties => "ties",
        Method::Spectral => "spectral",
    }
}
fn plan_json(r: &Recipe, p: &Prepared) -> Value {
    json!({"schema":"ojon.checkpoint_merge_plan.v1","method":method_name(r.method),
        "anchor":p.sources[0].path,"base":if p.donor_start==2{Some(&p.sources[1].path)}else{None},
        "donors":p.sources[p.donor_start..].iter().zip(&p.weights).map(|(s,w)|json!({"path":s.path,"weight":w,"bytes":s.bytes})).collect::<Vec<_>>(),
        "tensor_weights":r.tensor_weights,"density":r.density,"scale":r.scale,
        "spectral_rank":if r.method==Method::Spectral{Some(r.rank.unwrap_or(8))}else{None},
        "spectral_oversample":if r.method==Method::Spectral{Some(r.oversample.unwrap_or(8))}else{None},
        "spectral_residual_scale":if r.method==Method::Spectral{Some(r.residual_scale.unwrap_or(0.5))}else{None},
        "spectral_seed":if r.method==Method::Spectral{Some(r.seed.unwrap_or(42))}else{None},
        "spectral_workspace_bytes":p.spectral_workspace_bytes,
        "method_scope":match r.method {Method::Slerp=>"whole-tensor SLERP, linear fallback for degenerate directions", Method::Ties=>"TIES-inspired exact per-tensor trimming and weighted disjoint mean",Method::Spectral=>"per-donor randomized SVD of base-relative 2D deltas; ordinary delta on nonmatrices",_=>"elementwise"},
        "additional_payload_passes":match r.method{Method::Slerp=>1,Method::Ties if r.density.unwrap_or(1.)>0. && r.density.unwrap_or(1.)<1.=>4,Method::Spectral if r.residual_scale.unwrap_or(0.5)!=1.=>2*r.donors.len(),_=>0},
        "extra_radix_histogram_bytes":if r.method==Method::Ties && r.density.unwrap_or(1.)>0. && r.density.unwrap_or(1.)<1. {r.donors.len()*merge_math::RADIX*8}else{0},
        "tensor_count":p.entries.len(),"output":p.output,"estimated_output_bytes":p.bytes,
        "source_chunk_bytes":CHUNK,"estimated_payload_buffer_bytes":CHUNK*(p.sources.len()+2),
        "metadata_policy":"preserve anchor metadata; differing source metadata is not reconciled",
        "metadata_differs":p.sources[1..].iter().any(|s|s.meta!=p.sources[0].meta),
        "structural_compatibility_verified":true,"semantic_compatibility_verified":false,
        "disk_space_verified":false,"quality_verified":false,"status":"PLAN_ONLY"})
}
pub fn plan(r: &Recipe, output: &Path) -> io::Result<Value> {
    let p = prepare(r, output)?;
    Ok(plan_json(r, &p))
}
struct Partial(PathBuf);
impl Drop for Partial {
    fn drop(&mut self) {
        if !self.0.as_os_str().is_empty() {
            let _ = fs::remove_file(&self.0);
        }
    }
}
fn hex(hash: impl AsRef<[u8]>) -> String {
    hash.as_ref().iter().map(|b| format!("{b:02x}")).collect()
}
fn encode(v: f64, d: &str, out: &mut [u8]) -> io::Result<()> {
    let f = v as f32;
    if !v.is_finite() || !f.is_finite() {
        return Err(bad("merged value overflow or nonfinite"));
    }
    match d {
        "F32" => out.copy_from_slice(&f.to_le_bytes()),
        "BF16" => {
            let bits = f.to_bits();
            let h = (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
            if h & 0x7f80 == 0x7f80 {
                return Err(bad("BF16 merge overflow"));
            }
            out.copy_from_slice(&h.to_le_bytes());
        }
        "F16" => {
            let h = f32_f16(f);
            if h & 0x7c00 == 0x7c00 {
                return Err(bad("F16 merge overflow"));
            }
            out.copy_from_slice(&h.to_le_bytes());
        }
        _ => return Err(bad("unexpected output dtype")),
    }
    Ok(())
}
/// Read the entire tensor in bounded chunks before a merge; no chunk-local
/// normalization or thresholding. Rewind is handled by the caller.
fn scan_tensor(
    p: &Prepared,
    e: &Entry,
    inputs: &mut [File],
    buffers: &mut [Vec<u8>],
    mut visit: impl FnMut(&[Vec<u8>], usize, usize) -> io::Result<()>,
) -> io::Result<()> {
    let width = dtype(e.dtype)?.1;
    for (j, f) in inputs.iter_mut().enumerate() {
        f.seek(SeekFrom::Start(p.sources[j].tensors[&e.name].offset))?;
    }
    let mut remaining = e.bytes;
    while remaining > 0 {
        let n = remaining.min(CHUNK as u64) as usize;
        for (j, f) in inputs.iter_mut().enumerate() {
            f.read_exact(&mut buffers[j][..n])?;
        }
        visit(buffers, n, width)?;
        remaining -= n as u64;
    }
    Ok(())
}
fn spherical(
    p: &Prepared,
    e: &Entry,
    inputs: &mut [File],
    buffers: &mut [Vec<u8>],
    t: f64,
) -> io::Result<(f64, f64, bool)> {
    if t == 0. || t == 1. {
        return Ok((1. - t, t, false));
    }
    let mut stats = SphericalStats::default();
    scan_tensor(p, e, inputs, buffers, |buf, n, w| {
        for pos in (0..n).step_by(w) {
            let a = f64::from(decode_float(&buf[0][pos..pos + w], e.dtype)?);
            let b = f64::from(decode_float(&buf[1][pos..pos + w], e.dtype)?);
            stats.add(a, b);
        }
        Ok(())
    })?;
    Ok(stats.coefficients(t))
}
fn trim_ranks(
    p: &Prepared,
    e: &Entry,
    inputs: &mut [File],
    buffers: &mut [Vec<u8>],
    density: f64,
    weights: &[f64],
) -> io::Result<Vec<Option<Trim>>> {
    let count = e.bytes / dtype(e.dtype)?.1 as u64;
    let keep = ((count as f64 * density).ceil() as u64).min(count);
    if keep == 0 {
        return Ok(weights
            .iter()
            .map(|_| {
                Some(Trim {
                    threshold: u64::MAX,
                    ties_left: 0,
                })
            })
            .collect());
    }
    if keep == count {
        return Ok(weights.iter().map(|_| None).collect());
    }
    let mut ranks = weights
        .iter()
        .map(|w| {
            if *w == 0. {
                None
            } else {
                Some(Rank::new(keep))
            }
        })
        .collect::<Vec<_>>();
    for shift in [48, 32, 16, 0] {
        scan_tensor(p, e, inputs, buffers, |buf, n, w| {
            for pos in (0..n).step_by(w) {
                let b = f64::from(decode_float(&buf[1][pos..pos + w], e.dtype)?);
                for (j, rank) in ranks.iter_mut().enumerate() {
                    if let Some(rank) = rank {
                        let d = f64::from(decode_float(
                            &buf[p.donor_start + j][pos..pos + w],
                            e.dtype,
                        )?) - b;
                        rank.observe(d.abs().to_bits(), shift);
                    }
                }
            }
            Ok(())
        })?;
        for rank in ranks.iter_mut().flatten() {
            if !rank.narrow(shift) {
                return Err(bad("radix rank selection failed"));
            }
        }
    }
    Ok(ranks
        .into_iter()
        .map(|r| {
            r.map(|r| Trim {
                threshold: r.prefix,
                ties_left: r.rank,
            })
        })
        .collect())
}
fn spectral_factors(
    r: &Recipe,
    p: &Prepared,
    e: &Entry,
    inputs: &mut [File],
    buffers: &mut [Vec<u8>],
    weights: &[f64],
) -> io::Result<Vec<Option<Factors>>> {
    let mut factors = (0..weights.len()).map(|_| None).collect::<Vec<_>>();
    let [rows, cols] = e.shape.as_slice() else {
        return Ok(factors);
    };
    if r.residual_scale.unwrap_or(0.5) == 1. || *rows == 0 || *cols == 0 {
        return Ok(factors);
    }
    for (j, &weight) in weights.iter().enumerate() {
        if weight == 0. {
            continue;
        }
        let seed = r.seed.unwrap_or(42).wrapping_add(j as u64);
        factors[j] = Some(spectral_merge::decompose(
            *rows,
            *cols,
            r.rank.unwrap_or(8),
            r.oversample.unwrap_or(8),
            seed,
            |visit| {
                let mut idx = 0;
                scan_tensor(p, e, inputs, buffers, |buf, n, w| {
                    for pos in (0..n).step_by(w) {
                        let base = f64::from(decode_float(&buf[1][pos..pos + w], e.dtype)?);
                        let donor = f64::from(decode_float(
                            &buf[p.donor_start + j][pos..pos + w],
                            e.dtype,
                        )?);
                        visit(idx, donor - base)?;
                        idx += 1;
                    }
                    Ok(())
                })
            },
        )?);
    }
    Ok(factors)
}
/// Single arithmetic path used by writing and read-only recipe search.
fn merge_stream(
    r: &Recipe,
    p: &Prepared,
    out: &mut impl Write,
    selected: Option<&BTreeSet<String>>,
    mut observe: impl FnMut(&Entry, &[u8]) -> io::Result<()>,
    mut progress: impl FnMut(&str),
) -> io::Result<Value> {
    let start = Instant::now();
    let mut inputs = p
        .sources
        .iter()
        .map(|s| File::open(&s.path))
        .collect::<io::Result<Vec<_>>>()?;
    let mut hashes = (0..inputs.len()).map(|_| Sha256::new()).collect::<Vec<_>>();
    let mut out_hash = Sha256::new();
    if selected.is_none() {
        out.write_all(&p.head)?;
        out_hash.update(&p.head);
    }
    let mut buffers = vec![vec![0u8; CHUNK]; inputs.len()];
    let mut result = vec![0u8; CHUNK];
    let mut elements = 0u64;
    let mut changed = 0u64;
    let mut conflicts = 0u64;
    let mut discarded = 0u64;
    let mut trimmed = 0u64;
    let mut slerp_fallbacks = Vec::new();
    let mut tensor_reports = BTreeMap::new();
    let mut deltas = [0f64; MAX_DONORS];
    for (i, e) in p.entries.iter().enumerate() {
        if selected.is_some_and(|names| !names.contains(&e.name)) {
            continue;
        }
        let (_, width) = dtype(e.dtype)?;
        let weights = r.tensor_weights.get(&e.name).unwrap_or(&p.weights);
        let sum = weights.iter().sum::<f64>();
        let (sa, sb, fallback) = if r.method == Method::Slerp {
            spherical(&p, e, &mut inputs, &mut buffers, weights[0])?
        } else {
            (0., 0., false)
        };
        if fallback {
            slerp_fallbacks.push(e.name.clone());
        }
        let mut trims = if r.method == Method::Ties {
            trim_ranks(
                &p,
                e,
                &mut inputs,
                &mut buffers,
                r.density.unwrap_or(1.),
                weights,
            )?
        } else {
            Vec::new()
        };
        let factors = if r.method == Method::Spectral {
            spectral_factors(r, &p, e, &mut inputs, &mut buffers, weights)?
        } else {
            Vec::new()
        };
        let mut tensor_element = 0usize;
        let mut local_conflicts = 0u64;
        let mut local_discarded = 0u64;
        let mut local_trimmed = 0u64;
        let identity = weights.iter().all(|w| *w == 0.)
            || (r.method == Method::Ties && r.scale.unwrap_or(1.) == 0.);
        for (j, input) in inputs.iter_mut().enumerate() {
            input.seek(SeekFrom::Start(p.sources[j].tensors[&e.name].offset))?;
            // Canonical, unambiguous payload digest, not a full file hash.
            hashes[j].update((e.name.len() as u64).to_le_bytes());
            hashes[j].update(e.name.as_bytes());
            hashes[j].update(e.bytes.to_le_bytes());
        }
        let mut remaining = e.bytes;
        while remaining > 0 {
            let n = remaining.min(CHUNK as u64) as usize;
            for (j, input) in inputs.iter_mut().enumerate() {
                input.read_exact(&mut buffers[j][..n])?;
                hashes[j].update(&buffers[j][..n]);
            }
            for pos in (0..n).step_by(width) {
                let end = pos + width;
                let a = f64::from(decode_float(&buffers[0][pos..end], e.dtype)?);
                let base = if matches!(r.method, Method::Delta | Method::Ties | Method::Spectral) {
                    f64::from(decode_float(&buffers[1][pos..end], e.dtype)?)
                } else {
                    0.
                };
                let mut v = match r.method {
                    Method::Linear => a * (1. - sum),
                    Method::Slerp => a * sa,
                    _ => a,
                };
                for (j, &w) in weights.iter().enumerate() {
                    let d = f64::from(decode_float(
                        &buffers[p.donor_start + j][pos..end],
                        e.dtype,
                    )?);
                    match r.method {
                        Method::Slerp => v += sb * d,
                        Method::Ties => {
                            let delta = d - base;
                            if w == 0. {
                                deltas[j] = 0.;
                            } else if trims[j].as_mut().is_some_and(|t| !t.keep(delta)) {
                                deltas[j] = 0.;
                                local_trimmed += 1;
                            } else {
                                deltas[j] = delta;
                            }
                        }
                        Method::Spectral => {
                            let delta = d - base;
                            let adjusted = if let Some(f) = &factors[j] {
                                let structured =
                                    f.value(tensor_element / f.cols, tensor_element % f.cols);
                                structured + r.residual_scale.unwrap_or(0.5) * (delta - structured)
                            } else {
                                delta
                            };
                            v += w * adjusted;
                        }
                        _ => v += w * (d - base),
                    }
                }
                if r.method == Method::Ties {
                    let (delta, conflict, rejected) =
                        merge_math::disjoint(&deltas[..weights.len()], weights);
                    v += r.scale.unwrap_or(1.) * delta;
                    local_conflicts += u64::from(conflict);
                    local_discarded += rejected;
                }
                // Preserve exact bytes for endpoint and no-op cases.
                if identity || (r.method == Method::Ties && v == a) {
                    result[pos..end].copy_from_slice(&buffers[0][pos..end]);
                } else if r.method == Method::Slerp && weights[0] == 1. {
                    result[pos..end].copy_from_slice(&buffers[1][pos..end]);
                } else {
                    encode(v, e.dtype, &mut result[pos..end])?;
                }
                tensor_element += 1;
                elements += 1;
                changed += u64::from(result[pos..end] != buffers[0][pos..end]);
            }
            observe(e, &result[..n])?;
            out.write_all(&result[..n])?;
            out_hash.update(&result[..n]);
            remaining -= n as u64;
        }
        conflicts += local_conflicts;
        discarded += local_discarded;
        trimmed += local_trimmed;
        if r.method == Method::Slerp {
            tensor_reports.insert(
                e.name.clone(),
                json!({"anchor_coefficient":sa,"donor_coefficient":sb,"linear_fallback":fallback}),
            );
        }
        if r.method == Method::Ties {
            tensor_reports.insert(e.name.clone(),json!({"conflicting_elements":local_conflicts,"discarded_donor_values":local_discarded,"trimmed_donor_values":local_trimmed}));
        }
        if r.method == Method::Spectral {
            tensor_reports.insert(e.name.clone(),json!({"donors":factors.iter().map(|f|f.as_ref().map(|f|json!({"rank":f.rank,"delta_energy":f.energy,"captured_energy":f.captured,"captured_fraction":if f.energy>0.{Some((f.captured/f.energy).clamp(0.,1.))}else{None}}))).collect::<Vec<_>>(),"nonmatrix_delta_fallback":e.shape.len()!=2}));
        }
        progress(&format!("[{}/{}] {}", i + 1, p.entries.len(), e.name));
    }
    for (j, input) in inputs.iter().enumerate() {
        let info = input.metadata()?;
        if info.len() != p.sources[j].bytes || info.modified().ok() != p.sources[j].modified {
            return Err(bad("input changed during merge"));
        }
    }
    let mut receipt = plan_json(r, &p);
    receipt["schema"] = json!("ojon.checkpoint_merge_receipt.v1");
    receipt["status"] = json!("MERGED_NOT_EVALUATED");
    receipt["output_bytes"] = json!(p.bytes);
    receipt["output_sha256"] = json!(hex(out_hash.finalize()));
    receipt["input_payload_sha256"] = json!(p
        .sources
        .iter()
        .zip(hashes)
        .map(|(s, h)| json!({"path":s.path,"sha256":hex(h.finalize())}))
        .collect::<Vec<_>>());
    receipt["input_digest_scope"] =
        json!("sorted tensor names, payload lengths and payload bytes; excludes file header");
    receipt["elements"] = json!(elements);
    receipt["changed_elements"] = json!(changed);
    receipt["slerp_linear_fallback_tensors"] = json!(slerp_fallbacks);
    receipt["conflicting_elements"] = json!(conflicts);
    receipt["discarded_donor_values"] = json!(discarded);
    receipt["trimmed_donor_values"] = json!(trimmed);
    receipt["tensor_merge_statistics"] = json!(tensor_reports);
    receipt["seconds"] = json!(start.elapsed().as_secs_f64());
    receipt["payload_scope"] = json!(if selected.is_some() {
        "selected tensors only"
    } else {
        "full checkpoint"
    });
    Ok(receipt)
}

pub fn run(r: &Recipe, output: &Path, progress: impl FnMut(&str)) -> io::Result<Value> {
    let p = prepare(r, output)?;
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&p.part)?;
    let mut guard = Partial(p.part.clone());
    let mut out = BufWriter::with_capacity(CHUNK, file);
    let mut receipt = merge_stream(r, &p, &mut out, None, |_, _| Ok(()), progress)?;
    out.flush()?;
    out.get_ref().sync_all()?;
    drop(out);
    if fs::metadata(&p.part)?.len() != p.bytes {
        return Err(bad("output size differs from plan"));
    }
    let actual = read_safetensors_header(&p.part)?;
    if actual.len() != p.entries.len()
        || p.entries.iter().any(|e| {
            actual
                .get(&e.name)
                .is_none_or(|t| t.dtype != e.dtype || t.shape != e.shape || t.bytes != e.bytes)
        })
    {
        return Err(bad("output catalogue mismatch"));
    }
    // No replacement even if another process creates the destination during conversion.
    fs::hard_link(&p.part, &p.output)?;
    let cleanup_ok = fs::remove_file(&p.part).is_ok();
    if cleanup_ok {
        guard.0.clear();
    }
    receipt["partial_cleanup_succeeded"] = json!(cleanup_ok);
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::weight_patch::sha256_file;
    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let p = std::env::temp_dir().join(format!("ojon-o6-{}-{stamp}", std::process::id()));
            fs::create_dir(&p).unwrap();
            Self(p)
        }
        fn path(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
        fn model(&self, name: &str, d: &'static str, shape: Vec<usize>, val: f64) -> PathBuf {
            let p = self.path(name);
            let n = shape.iter().product::<usize>();
            let w = dtype(d).unwrap().1;
            let mut one = vec![0; w];
            encode(val, d, &mut one).unwrap();
            let e = Entry {
                name: "blocks.0.weight".into(),
                dtype: d,
                shape,
                bytes: (n * w) as u64,
            };
            let mut f = BufWriter::new(File::create(&p).unwrap());
            f.write_all(&header(&[e], &Map::new())).unwrap();
            for _ in 0..n {
                f.write_all(&one).unwrap();
            }
            f.flush().unwrap();
            p
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    fn recipe(a: PathBuf, ds: Vec<(PathBuf, f64)>) -> Recipe {
        Recipe {
            method: Method::Linear,
            anchor: a,
            base: None,
            donors: ds
                .into_iter()
                .map(|(path, weight)| Donor { path, weight })
                .collect(),
            tensor_weights: BTreeMap::new(),
            density: None,
            scale: None,
            rank: None,
            oversample: None,
            residual_scale: None,
            seed: None,
        }
    }
    fn check_all(path: &Path, expected: f32) {
        let cat = read_safetensors_header(path).unwrap();
        let t = &cat["blocks.0.weight"];
        let w = dtype(&t.dtype).unwrap().1;
        let mut f = File::open(path).unwrap();
        f.seek(SeekFrom::Start(t.offset)).unwrap();
        let mut buf = vec![0; w];
        for _ in 0..t.bytes / w as u64 {
            f.read_exact(&mut buf).unwrap();
            assert_eq!(decode_float(&buf, &t.dtype).unwrap(), expected);
        }
    }
    #[test]
    fn linear_three_sources_matches_math_all_float_dtypes() {
        let f = Fixture::new();
        for d in ["BF16", "F16", "F32"] {
            let a = f.model(&format!("a-{d}"), d, vec![2, 8], 2.);
            let b = f.model(&format!("b-{d}"), d, vec![2, 8], 6.);
            let c = f.model(&format!("c-{d}"), d, vec![2, 8], 10.);
            let o = f.path(&format!("out-{d}.safetensors"));
            let r = recipe(a, vec![(b, 0.25), (c, 0.25)]);
            let p = plan(&r, &o).unwrap();
            assert!(!o.exists());
            let receipt = run(&r, &o, |_| {}).unwrap();
            check_all(&o, 5.);
            assert_eq!(receipt["output_bytes"], p["estimated_output_bytes"]);
            assert_eq!(receipt["output_sha256"], sha256_file(&o).unwrap());
            assert_eq!(receipt["elements"], 16);
            assert_eq!(receipt["changed_elements"], 16);
            assert_eq!(receipt["quality_verified"], false);
            assert!(run(&r, &o, |_| {}).is_err());
        }
    }
    #[test]
    fn delta_with_distinct_anchor_and_signed_donors() {
        let f = Fixture::new();
        let a = f.model("a", "F32", vec![4], 10.);
        let base = f.model("base", "F32", vec![4], 2.);
        let b = f.model("b", "F32", vec![4], 6.);
        let c = f.model("c", "F32", vec![4], 4.);
        let mut r = recipe(a, vec![(b, 0.5), (c, -1.)]);
        r.method = Method::Delta;
        r.base = Some(base);
        r.tensor_weights
            .insert("blocks.0.weight".into(), vec![1., -0.5]);
        let out = f.path("out.safetensors");
        run(&r, &out, |_| {}).unwrap();
        check_all(&out, 13.);
    }
    #[test]
    fn multiple_real_chunk_boundaries_and_zero_identity() {
        let f = Fixture::new();
        let n = CHUNK / 4 + 31;
        let a = f.model("a", "F32", vec![n], -0.);
        let b = f.model("b", "F32", vec![n], 8.);
        let mut r = recipe(a.clone(), vec![(b, 0.5)]);
        let o = f.path("out.safetensors");
        let report = run(&r, &o, |_| {}).unwrap();
        assert_eq!(report["elements"], n as u64);
        check_all(&o, 4.);
        r.donors[0].weight = 0.;
        let o = f.path("identity.safetensors");
        let report = run(&r, &o, |_| {}).unwrap();
        assert_eq!(report["changed_elements"], 0);
        assert_eq!(sha256_file(&a).unwrap(), sha256_file(&o).unwrap());
    }
    #[test]
    fn rejects_mismatch_unknown_override_invalid_weights_and_partial() {
        let f = Fixture::new();
        let a = f.model("a", "BF16", vec![4], 1.);
        let b = f.model("b", "BF16", vec![2, 2], 2.);
        let c = f.model("c", "BF16", vec![4], 2.);
        let o = f.path("out.safetensors");
        let mut r = recipe(a, vec![(b, 0.5)]);
        assert!(plan(&r, &o).is_err());
        r.donors[0].path = c;
        r.donors[0].weight = 1.5;
        assert!(plan(&r, &o).is_err());
        r.donors[0].weight = 0.5;
        r.tensor_weights.insert("unknown".into(), vec![0.5]);
        assert!(plan(&r, &o).is_err());
        r.tensor_weights.clear();
        let part = o.with_extension("safetensors.part");
        fs::write(&part, b"existing").unwrap();
        assert!(run(&r, &o, |_| {}).is_err());
        assert_eq!(fs::read(&part).unwrap(), b"existing");
        assert!(!o.exists());
    }
    fn vector(f: &Fixture, name: &str, values: &[f32]) -> PathBuf {
        let path = f.path(name);
        let mut out = File::create(&path).unwrap();
        out.write_all(&header(
            &[Entry {
                name: "blocks.0.weight".into(),
                dtype: "F32",
                shape: vec![values.len()],
                bytes: (values.len() * 4) as u64,
            }],
            &Map::new(),
        ))
        .unwrap();
        for v in values {
            out.write_all(&v.to_le_bytes()).unwrap();
        }
        path
    }
    fn values(path: &Path) -> Vec<f32> {
        let t = read_safetensors_header(path)
            .unwrap()
            .remove("blocks.0.weight")
            .unwrap();
        let mut f = File::open(path).unwrap();
        f.seek(SeekFrom::Start(t.offset)).unwrap();
        let mut buf = vec![0; t.bytes as usize];
        f.read_exact(&mut buf).unwrap();
        buf.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
    #[test]
    fn slerp_orthogonal_endpoints_and_antipodal_fallback() {
        let f = Fixture::new();
        let a = vector(&f, "a", &[1., 0.]);
        let b = vector(&f, "b", &[0., 1.]);
        let mut r = recipe(a.clone(), vec![(b.clone(), 0.5)]);
        r.method = Method::Slerp;
        let o = f.path("spherical.safetensors");
        run(&r, &o, |_| {}).unwrap();
        assert!(values(&o).iter().all(|v| (*v - 0.5f32.sqrt()).abs() < 1e-6));
        r.donors[0].weight = 1.;
        let o = f.path("endpoint.safetensors");
        run(&r, &o, |_| {}).unwrap();
        assert_eq!(sha256_file(&o).unwrap(), sha256_file(&b).unwrap());
        r.donors[0].path = vector(&f, "negative", &[-1., 0.]);
        r.donors[0].weight = 0.5;
        let o = f.path("fallback.safetensors");
        let receipt = run(&r, &o, |_| {}).unwrap();
        assert_eq!(values(&o), vec![0., 0.]);
        assert_eq!(
            receipt["slerp_linear_fallback_tensors"],
            json!(["blocks.0.weight"])
        );
        r.donors.push(Donor {
            path: b,
            weight: 0.,
        });
        assert!(plan(&r, &f.path("bad.safetensors")).is_err());
    }
    #[test]
    fn ties_exact_trim_conflict_and_anchor_addback() {
        let f = Fixture::new();
        let base = vector(&f, "base", &[0., 0., 0., 0.]);
        let anchor = vector(&f, "anchor", &[10., 10., 10., 10.]);
        let b = vector(&f, "b", &[4., 3., 2., 1.]);
        let c = vector(&f, "c", &[-5., 3., 1., 2.]);
        let mut r = recipe(anchor, vec![(b, 1.), (c, 1.)]);
        r.method = Method::Ties;
        r.base = Some(base);
        r.density = Some(0.5);
        let o = f.path("ties.safetensors");
        let receipt = run(&r, &o, |_| {}).unwrap();
        assert_eq!(values(&o), vec![5., 13., 10., 10.]);
        assert_eq!(receipt["conflicting_elements"], 1);
        assert_eq!(receipt["discarded_donor_values"], 1);
        assert_eq!(receipt["trimmed_donor_values"], 4);
        r.density = Some(0.);
        let o = f.path("zero.safetensors");
        run(&r, &o, |_| {}).unwrap();
        assert_eq!(values(&o), vec![10.; 4]);
        r.density = Some(1.1);
        assert!(plan(&r, &f.path("invalid.safetensors")).is_err());
    }
    #[test]
    fn slerp_uses_tensor_global_angle_across_chunks() {
        let f = Fixture::new();
        let n = CHUNK / 4 + 1;
        let mut a = vec![0.; n];
        a[0] = 1.;
        let mut b = vec![0.; n];
        b[n - 1] = 1.;
        let mut r = recipe(vector(&f, "a", &a), vec![(vector(&f, "b", &b), 0.5)]);
        r.method = Method::Slerp;
        let o = f.path("out.safetensors");
        run(&r, &o, |_| {}).unwrap();
        let v = values(&o);
        assert!((v[0] - 0.5f32.sqrt()).abs() < 1e-6);
        assert!((v[n - 1] - 0.5f32.sqrt()).abs() < 1e-6);
        assert!(v[1..n - 1].iter().all(|x| *x == 0.));
    }
    #[test]
    fn spectral_merge_filters_residual_and_full_residual_matches_delta() {
        let f = Fixture::new();
        let make = |name: &str, v: &[f32]| {
            let path = f.path(name);
            let mut out = File::create(&path).unwrap();
            out.write_all(&header(
                &[Entry {
                    name: "blocks.0.weight".into(),
                    dtype: "F32",
                    shape: vec![2, 2],
                    bytes: 16,
                }],
                &Map::new(),
            ))
            .unwrap();
            for x in v {
                out.write_all(&x.to_le_bytes()).unwrap();
            }
            path
        };
        let a = make("anchor", &[10., 0., 0., 10.]);
        let base = make("base", &[0., 0., 0., 0.]);
        let b = make("donor", &[3., 0., 0., 1.]);
        let mut r = recipe(a, vec![(b, 1.)]);
        r.method = Method::Spectral;
        r.base = Some(base);
        r.rank = Some(1);
        r.residual_scale = Some(0.);
        let o = f.path("spectral.safetensors");
        let p = plan(&r, &o).unwrap();
        assert!(p["spectral_workspace_bytes"].as_u64().unwrap() > 0);
        let report = run(&r, &o, |_| {}).unwrap();
        let v = values(&o);
        for (x, y) in v.iter().zip([13., 0., 0., 10.]) {
            assert!((*x - y).abs() < 1e-6);
        }
        let capture = report["tensor_merge_statistics"]["blocks.0.weight"]["donors"][0]
            ["captured_fraction"]
            .as_f64()
            .unwrap();
        assert!((capture - 0.9).abs() < 1e-8);
        r.residual_scale = Some(1.);
        let o = f.path("full.safetensors");
        run(&r, &o, |_| {}).unwrap();
        assert_eq!(values(&o), vec![13., 0., 0., 11.]);
        r.method = Method::Delta;
        r.rank = None;
        r.residual_scale = None;
        let d = f.path("delta.safetensors");
        run(&r, &d, |_| {}).unwrap();
        assert_eq!(sha256_file(&o).unwrap(), sha256_file(&d).unwrap());
    }
    #[test]
    fn overflow_and_nonfinite_never_publish() {
        let f = Fixture::new();
        let a = f.model("a", "F16", vec![4], 60000.);
        let base = f.model("base", "F16", vec![4], 0.);
        let b = f.model("b", "F16", vec![4], 60000.);
        let o = f.path("out.safetensors");
        let mut r = recipe(a, vec![(b.clone(), 2.)]);
        r.method = Method::Delta;
        r.base = Some(base);
        assert!(run(&r, &o, |_| {})
            .unwrap_err()
            .to_string()
            .contains("overflow"));
        assert!(!o.exists() && !o.with_extension("safetensors.part").exists());
        let t = read_safetensors_header(&b)
            .unwrap()
            .remove("blocks.0.weight")
            .unwrap();
        let mut file = OpenOptions::new().write(true).open(b).unwrap();
        file.seek(SeekFrom::Start(t.offset)).unwrap();
        file.write_all(&0x7e00u16.to_le_bytes()).unwrap();
        drop(file);
        assert!(run(&r, &o, |_| {}).is_err());
        assert!(!o.exists() && !o.with_extension("safetensors.part").exists());
    }
}
