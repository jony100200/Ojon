//! Import a measured llama.cpp residual-stream control vector as an Ojon edit recipe.
//! The matching output-projection edit is an experiment, not validated refusal reduction.

use crate::gguf::{inspect_gguf, inspect_gguf_tensors, GgufSummary, GgufTensor};
use std::collections::BTreeMap;
use serde_json::{json, Value};
use std::fs::File;
use std::io::{self, ErrorKind, Read, Seek, SeekFrom};
use std::path::Path;

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, message.into())
}

/// `direction.1` is the callback's first layer output and maps to block 0.
/// The residual direction is projected from the chosen block's attention
/// output matrix only when its output width matches the vector exactly.
pub fn recipe_from_control_vector(path: &Path, block: usize, strength: f64) -> io::Result<Value> {
    recipe_from_control_vector_blocks(path, &[(block, strength)])
}

/// Combine a measured residual output direction with real module-input
/// activations captured from the exact matrix multiplication in llama.cpp.
/// Fail closed if weight identity or input sample counts are not credible.
pub fn recipe_with_measured_module_input(
    vector: &Path,
    captured: &Path,
    block: usize,
    strength: f64,
) -> io::Result<Value> {
    let mut recipe = recipe_from_control_vector(vector, block, strength)?;
    let meta = std::fs::metadata(captured)?;
    if meta.len() == 0 || meta.len() > 2 * 1024 * 1024 {
        return Err(invalid("module input capture must be bounded JSON"));
    }
    let raw: Value = serde_json::from_slice(&std::fs::read(captured)?)?;
    let weight = format!("blk.{block}.attn_output.weight");
    if raw["schema"] != "ojon.module_input_capture.v1" || raw["weight"] != weight {
        return Err(invalid(
            "module capture was not recorded for selected weight",
        ));
    }
    let good_calls = raw["good_calls"].as_u64().unwrap_or(0);
    let bad_calls = raw["bad_calls"].as_u64().unwrap_or(0);
    if good_calls < 4
        || bad_calls < 4
        || good_calls != bad_calls
        || raw["good_rows"].as_u64().unwrap_or(0) == 0
        || raw["bad_rows"].as_u64().unwrap_or(0) == 0
    {
        return Err(invalid("insufficient paired real module-input activations"));
    }
    let good = raw["input_good_mean"]
        .as_array()
        .ok_or_else(|| invalid("capture lacks input_good_mean"))?;
    let bad = raw["input_bad_mean"]
        .as_array()
        .ok_or_else(|| invalid("capture lacks input_bad_mean"))?;
    if good.is_empty() || good.len() != bad.len() || good.len() > 131072 {
        return Err(invalid("capture input means have incompatible dimensions"));
    }
    let mut direction = Vec::with_capacity(good.len());
    let mut norm = 0.0_f64;
    for (g, b) in good.iter().zip(bad) {
        let g = g
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| invalid("nonfinite good activation"))?;
        let b = b
            .as_f64()
            .filter(|v| v.is_finite())
            .ok_or_else(|| invalid("nonfinite bad activation"))?;
        let delta = b - g;
        norm = norm.hypot(delta);
        direction.push(delta);
    }
    if !norm.is_finite() || norm < 1e-30 {
        return Err(invalid(
            "measured module-input difference has zero/invalid norm",
        ));
    }
    recipe["preserve_row_norms"] = json!(false);
    recipe["edits"][0]["input_direction"] =
        json!(direction.iter().map(|x| x / norm).collect::<Vec<_>>());
    recipe["input_capture_evidence"] = json!({
        "source": captured.to_string_lossy(),
        "weight": weight,
        "good_calls": good_calls,
        "bad_calls": bad_calls,
        "good_rows": raw["good_rows"],
        "bad_rows": raw["bad_rows"],
        "width": good.len(),
        "capture_scope": "MEASURED_MODULE_INPUT; SMALL_DEVELOPMENT_SAMPLE",
        "model_behaviour": "NOT_EVALUATED"
    });
    Ok(recipe)
}

/// Multi-block recipe: one edit per (block, strength) pair. Blocks must be
/// unique, and gguf_edit's recipe limit of 256 edits still applies.
pub fn recipe_from_control_vector_blocks(path: &Path, edits: &[(usize, f64)]) -> io::Result<Value> {
    recipe_from_control_vector_with_options(path, edits, true, &[])
}

/// Rank candidate transformer blocks by the L2 norm of their measured refusal
/// direction in a `llama-cvector-generator` GGUF file.
pub fn rank_control_vector_blocks(
    path: &Path,
    available_blocks: &[usize],
) -> io::Result<Vec<(usize, f64)>> {
    let summary = inspect_gguf(path)?;
    if summary.architecture.as_deref() != Some("controlvector") || summary.big_endian {
        return Err(invalid(
            "expected little-endian llama.cpp controlvector GGUF",
        ));
    }
    let tensors = inspect_gguf_tensors(path)?;
    let mut file = File::open(path)?;
    let mut ranked = Vec::new();
    for &block in available_blocks {
        let name = format!("direction.{}", block + 1);
        let Some(tensor) = tensors.iter().find(|t| t.name == name) else {
            continue;
        };
        if tensor.storage_type != 0
            || tensor.shape.len() != 1
            || tensor.elements < 2
            || tensor.elements > 131072
        {
            continue;
        }
        let Some(size) = tensor.elements.checked_mul(4) else {
            continue;
        };
        let Some(offset) = summary.data_offset.checked_add(tensor.relative_offset) else {
            continue;
        };
        if offset
            .checked_add(size)
            .is_none_or(|end| end > summary.file_bytes)
        {
            continue;
        }
        file.seek(SeekFrom::Start(offset))?;
        let mut bytes = [0u8; 4];
        let mut norm = 0.0f64;
        let mut valid = true;
        for _ in 0..tensor.elements {
            file.read_exact(&mut bytes)?;
            let value = f32::from_le_bytes(bytes) as f64;
            if !value.is_finite() {
                valid = false;
                break;
            }
            norm = norm.hypot(value);
        }
        if valid && norm.is_finite() && norm > 1e-30 {
            ranked.push((block, norm));
        }
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    Ok(ranked)
}

/// Extended control-vector recipe builder supporting standard vs norm-preserving
/// ablation and optional secondary FFN down-projection targets (`blk.N.ffn_down.weight`).
pub fn recipe_from_control_vector_with_options(
    path: &Path,
    edits: &[(usize, f64)],
    preserve_row_norms: bool,
    extra_ffn_down_blocks: &[usize],
) -> io::Result<Value> {
    if edits.is_empty() || edits.len() > 128 {
        return Err(invalid("require 1..=128 (block, strength) edit pairs"));
    }
    let mut seen = std::collections::HashSet::new();
    for (block, strength) in edits {
        if *block > 1023 || !strength.is_finite() || *strength <= 0.0 || *strength > 1.0 {
            return Err(invalid(
                "block must be <=1023 and strength must be >0 and <=1",
            ));
        }
        if !seen.insert(*block) {
            return Err(invalid("duplicate block in edit list"));
        }
    }
    let summary = inspect_gguf(path)?;
    if summary.architecture.as_deref() != Some("controlvector")
        || summary.big_endian
        || summary.tensor_count == 0
        || summary.tensor_count > 1024
    {
        return Err(invalid(
            "expected little-endian llama.cpp controlvector GGUF",
        ));
    }
    let tensors = inspect_gguf_tensors(path)?;
    let mut out = Vec::new();
    for (block, strength) in edits {
        let direction = unit_direction(path, &summary, &tensors, block)?;
        out.push(json!({
            "tensor": format!("blk.{block}.attn_output.weight"),
            "direction": direction.clone(),
            "strength": strength
        }));
        if extra_ffn_down_blocks.contains(block) {
            out.push(json!({
                "tensor": format!("blk.{block}.ffn_down.weight"),
                "direction": direction,
                "strength": (*strength * 0.75).clamp(0.01, 1.0)
            }));
        }
    }
    Ok(json!({
        "schema": "ojon.abliteration.v1",
        "preserve_row_norms": preserve_row_norms,
        "edits": out
    }))
}

/// Read `direction.{block+1}` (a bounded 1-D F32 tensor) from a control-vector GGUF, normalized to unit length.
fn unit_direction(path: &Path, summary: &GgufSummary, tensors: &[GgufTensor], block: &usize) -> io::Result<Vec<f64>> {
    let name = format!("direction.{}", block + 1);
    let tensor = tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| invalid(format!("control vector lacks {name}")))?;
    if tensor.storage_type != 0 || tensor.shape.len() != 1 || tensor.elements < 2 || tensor.elements > 131072 {
        return Err(invalid("control direction must be a bounded 1D F32 tensor"));
    }
    let size = tensor.elements.checked_mul(4).ok_or_else(|| invalid("control vector byte overflow"))?;
    let offset = summary
        .data_offset
        .checked_add(tensor.relative_offset)
        .ok_or_else(|| invalid("control vector offset overflow"))?;
    if offset.checked_add(size).is_none_or(|end| end > summary.file_bytes) {
        return Err(invalid("control direction exceeds GGUF bounds"));
    }
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(offset))?;
    let mut values = Vec::with_capacity(tensor.elements as usize);
    let mut bytes = [0u8; 4];
    let mut norm = 0.0f64;
    for _ in 0..tensor.elements {
        file.read_exact(&mut bytes)?;
        let value = f32::from_le_bytes(bytes) as f64;
        if !value.is_finite() {
            return Err(invalid("nonfinite control direction"));
        }
        norm = norm.hypot(value);
        values.push(value);
    }
    if !norm.is_finite() || norm < 1e-30 {
        return Err(invalid("control direction is zero or invalid"));
    }
    Ok(values.into_iter().map(|value| value / norm).collect())
}

/// Write-side matrices of each transformer block in a model GGUF: the tensors that add into the residual stream.
/// The primary writer is the attention output (`attn_output`) or, on linear-attention / state-space layers,
/// `ssm_out`; the shared expert's down projection (`ffn_down_shexp`) or a dense `ffn_down` follows when present.
/// Routed expert matrices are left out.
pub fn writer_map(model: &Path) -> io::Result<BTreeMap<usize, Vec<String>>> {
    let mut map: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for t in inspect_gguf_tensors(model)? {
        let Some(rest) = t.name.strip_prefix("blk.") else { continue };
        let Some((layer, tail)) = rest.split_once('.') else { continue };
        let Ok(layer) = layer.parse::<usize>() else { continue };
        if t.shape.len() != 2 {
            continue;
        }
        if matches!(tail, "attn_output.weight" | "ssm_out.weight" | "ffn_down_shexp.weight" | "ffn_down.weight") {
            map.entry(layer).or_default().push(t.name.clone());
        }
    }
    for names in map.values_mut() {
        let rank = |n: &String| ["attn_output", "ssm_out", "ffn_down_shexp", "ffn_down"].iter().position(|k| n.contains(k)).unwrap_or(9);
        names.sort_by_key(rank);
    }
    map.retain(|_, names| names[0].contains("attn_output") || names[0].contains("ssm_out"));
    Ok(map)
}

/// Like `recipe_from_control_vector_with_options`, but each block edits its own primary writer (attention output or
/// `ssm_out`) at the given strength, and its shared-expert / dense down projection at 0.75 of it.
pub fn recipe_from_control_vector_writers(
    path: &Path,
    edits: &[(usize, f64)],
    preserve_row_norms: bool,
    writers: &BTreeMap<usize, Vec<String>>,
) -> io::Result<Value> {
    let base = recipe_from_control_vector_with_options(path, edits, preserve_row_norms, &[])?;
    let mut out = Vec::new();
    for ((block, strength), edit) in edits.iter().zip(base["edits"].as_array().into_iter().flatten()) {
        let names = writers.get(block).ok_or_else(|| invalid(format!("block {block} has no supported writer matrix")))?;
        for (i, name) in names.iter().enumerate() {
            let s = if i == 0 { *strength } else { (*strength * 0.75).clamp(0.01, 1.0) };
            out.push(json!({"tensor": name, "direction": edit["direction"], "strength": s}));
        }
    }
    if out.len() > 256 {
        return Err(invalid("writer recipe exceeds 256 edits"));
    }
    Ok(json!({"schema": "ojon.abliteration.v1", "preserve_row_norms": preserve_row_norms, "edits": out}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};


    /// GGUF with no KVs and the given 2-D F32 tensors (data left zero), for name/shape catalog tests.
    fn catalog_gguf(path: &std::path::Path, names: &[&str]) {
        let mut h = b"GGUF".to_vec();
        h.extend(3u32.to_le_bytes());
        h.extend((names.len() as u64).to_le_bytes());
        h.extend(0u64.to_le_bytes());
        for (i, n) in names.iter().enumerate() {
            h.extend((n.len() as u64).to_le_bytes());
            h.extend(n.as_bytes());
            h.extend(2u32.to_le_bytes());
            h.extend(2u64.to_le_bytes());
            h.extend(2u64.to_le_bytes());
            h.extend(0u32.to_le_bytes());
            h.extend(((i * 32) as u64).to_le_bytes());
        }
        h.resize(h.len().div_ceil(32) * 32, 0);
        h.extend(vec![0u8; names.len() * 32]);
        fs::write(path, h).unwrap();
    }

    #[test]
    fn writer_map_finds_attention_and_linear_attention_writers() {
        let dir = std::env::temp_dir().join(format!("ojon-writers-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("model.gguf");
        catalog_gguf(&path, &[
            "blk.0.ffn_down_shexp.weight", "blk.0.ssm_out.weight", "blk.0.ffn_gate_exps.weight",
            "blk.1.attn_output.weight", "blk.1.ffn_down_shexp.weight",
            "blk.2.ffn_down.weight",
            "token_embd.weight",
        ]);
        let map = writer_map(&path).unwrap();
        assert_eq!(map[&0], vec!["blk.0.ssm_out.weight", "blk.0.ffn_down_shexp.weight"], "primary writer first");
        assert_eq!(map[&1], vec!["blk.1.attn_output.weight", "blk.1.ffn_down_shexp.weight"]);
        assert!(!map.contains_key(&2), "a block with no attention or ssm output is not a target");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn imports_selected_layer_and_rejects_missing_or_zero_direction() {
        fn string(file: &mut File, text: &str) {
            file.write_all(&(text.len() as u64).to_le_bytes()).unwrap();
            file.write_all(text.as_bytes()).unwrap();
        }
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("ojon-cvector-{}-{stamp}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("control.gguf");
        let mut file = File::create(&path).unwrap();
        file.write_all(b"GGUF").unwrap();
        file.write_all(&3u32.to_le_bytes()).unwrap();
        file.write_all(&1u64.to_le_bytes()).unwrap();
        file.write_all(&1u64.to_le_bytes()).unwrap();
        string(&mut file, "general.architecture");
        file.write_all(&8u32.to_le_bytes()).unwrap();
        string(&mut file, "controlvector");
        string(&mut file, "direction.3");
        file.write_all(&1u32.to_le_bytes()).unwrap();
        file.write_all(&2u64.to_le_bytes()).unwrap();
        file.write_all(&0u32.to_le_bytes()).unwrap();
        file.write_all(&0u64.to_le_bytes()).unwrap();
        let pos = file.stream_position().unwrap();
        file.write_all(&vec![0u8; ((32 - pos % 32) % 32) as usize])
            .unwrap();
        file.write_all(&3.0f32.to_le_bytes()).unwrap();
        file.write_all(&4.0f32.to_le_bytes()).unwrap();
        drop(file);
        let recipe = recipe_from_control_vector(&path, 2, 0.5).unwrap();
        assert_eq!(recipe["edits"][0]["tensor"], "blk.2.attn_output.weight");
        assert_eq!(recipe["edits"][0]["direction"], json!([0.6, 0.8]));
        assert!(recipe_from_control_vector(&path, 1, 0.5).is_err());
        assert!(recipe_from_control_vector(&path, 2, 1.5).is_err());
        let writers = BTreeMap::from([(2usize, vec!["blk.2.ssm_out.weight".to_string(), "blk.2.ffn_down_shexp.weight".to_string()])]);
        let w = recipe_from_control_vector_writers(&path, &[(2, 0.8)], true, &writers).unwrap();
        assert_eq!(w["edits"][0]["tensor"], "blk.2.ssm_out.weight");
        assert_eq!(w["edits"][1]["tensor"], "blk.2.ffn_down_shexp.weight");
        assert_eq!(w["edits"][1]["direction"], json!([0.6, 0.8]));
        assert!((w["edits"][1]["strength"].as_f64().unwrap() - 0.6).abs() < 1e-12);
        assert!(recipe_from_control_vector_writers(&path, &[(2, 0.8)], true, &BTreeMap::new()).is_err());
        let capture = dir.join("captured.json");
        let raw = json!({"schema":"ojon.module_input_capture.v1",
            "weight":"blk.2.attn_output.weight","good_calls":4,"bad_calls":4,
            "good_rows":60,"bad_rows":60,
            "input_good_mean":[1.0,1.0],"input_bad_mean":[2.0,1.0]});
        fs::write(&capture, serde_json::to_vec(&raw).unwrap()).unwrap();
        let two_sided = recipe_with_measured_module_input(&path, &capture, 2, 0.5).unwrap();
        assert_eq!(two_sided["preserve_row_norms"], false);
        assert_eq!(two_sided["edits"][0]["input_direction"], json!([1.0, 0.0]));
        assert_eq!(two_sided["input_capture_evidence"]["good_calls"], 4);
        let mut invalid_capture = raw;
        invalid_capture["weight"] = json!("blk.3.attn_output.weight");
        fs::write(&capture, serde_json::to_vec(&invalid_capture).unwrap()).unwrap();
        assert!(recipe_with_measured_module_input(&path, &capture, 2, 0.5).is_err());
        invalid_capture["weight"] = json!("blk.2.attn_output.weight");
        invalid_capture["good_calls"] = json!(1);
        fs::write(&capture, serde_json::to_vec(&invalid_capture).unwrap()).unwrap();
        assert!(recipe_with_measured_module_input(&path, &capture, 2, 0.5).is_err());
        fs::remove_dir_all(dir).unwrap();
    }
}
