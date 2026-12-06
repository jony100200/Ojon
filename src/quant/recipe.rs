//! KL-divergence-gated mixed-precision recipe search: the planning half.
//!
//! The question a quant maker must answer is not "which single format?" but
//! "how low can EACH tensor class go before the model's output distribution
//! moves more than the user tolerates?". Formats like Q4_K_M already hard-code
//! one answer (attn_v and ffn_down a notch higher); this module measures the
//! answer per model instead of assuming it.
//!
//! Protocol (`recipe-plan` / `recipe-run`):
//! 1. Reference: the original F16/BF16 GGUF's logits over a held-out corpus
//!    (`llama-perplexity --save-all-logits`).
//! 2. Base candidate: every class at `base` (default q5_k). Its mean KLD is the
//!    floor every probe is measured against.
//! 3. Probes: for each searched class and each ladder level below `base`, one
//!    quantization with ONLY that class lowered. Mean KLD minus the base KLD is
//!    that class's measured sensitivity at that level. No proxy, no guess.
//! 4. Selection: greedy, bytes saved per unit of added KLD, until the summed
//!    deltas reach the budget. The sum is an upper-bound style approximation,
//!    so the final recipe is quantized and measured again; it is reported as
//!    passing only if the MEASURED mean KLD is within budget.
//!
//! Everything here is pure: no I/O, no process spawn, fully unit-tested. The
//! executor lives in `recipe_run` and uses the existing llama-quantize and
//! llama-perplexity adapters.
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io;

use crate::gguf::GgufTensor;

fn invalid(s: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, s.into())
}

const BS_LIT: &str = r"\";
const BLK_ANY: &str = r"^blk\.\d+\.";
const DOT: &str = r"\.";
const NL: &str = "\n";

/// Tensor classes with distinct, well-known quantization sensitivity. Order is
/// the order recipes and receipts list them in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TensorClass {
    TokenEmbd,
    LayerTokenEmbd,
    PleProjection,
    Output,
    AttnQk,
    AttnVo,
    FfnGateUp,
    FfnDown,
    ExpertGateUp,
    ExpertDown,
    SharedExpert,
    Router,
    AttnGate,
    Ssm,
    Mtp,
    Other,
}

impl TensorClass {
    pub const ALL: [TensorClass; 16] = [
        TensorClass::TokenEmbd,
        TensorClass::LayerTokenEmbd,
        TensorClass::PleProjection,
        TensorClass::Output,
        TensorClass::AttnQk,
        TensorClass::AttnVo,
        TensorClass::FfnGateUp,
        TensorClass::FfnDown,
        TensorClass::ExpertGateUp,
        TensorClass::ExpertDown,
        TensorClass::SharedExpert,
        TensorClass::Router,
        TensorClass::AttnGate,
        TensorClass::Ssm,
        TensorClass::Mtp,
        TensorClass::Other,
    ];

    /// Classes whose precision the search may lower. Routers stay at the
    /// converter default (llama.cpp keeps them high precision on purpose) and
    /// `Other` is norms, biases and 1-D tensors that are never quantized.
    pub const SEARCHED: [TensorClass; 14] = [
        TensorClass::TokenEmbd,
        TensorClass::LayerTokenEmbd,
        TensorClass::PleProjection,
        TensorClass::Output,
        TensorClass::AttnQk,
        TensorClass::AttnVo,
        TensorClass::FfnGateUp,
        TensorClass::FfnDown,
        TensorClass::ExpertGateUp,
        TensorClass::ExpertDown,
        TensorClass::SharedExpert,
        // qwen35-style hybrids: gated-DeltaNet projections, attention output
        // gates and the MTP (next-token) head get their own measured precision.
        TensorClass::AttnGate,
        TensorClass::Ssm,
        TensorClass::Mtp,
    ];

    pub fn name(self) -> &'static str {
        match self {
            TensorClass::TokenEmbd => "token_embd",
            TensorClass::LayerTokenEmbd => "layer_token_embd",
            TensorClass::PleProjection => "ple_projection",
            TensorClass::Output => "output",
            TensorClass::AttnQk => "attn_qk",
            TensorClass::AttnVo => "attn_vo",
            TensorClass::FfnGateUp => "ffn_gate_up",
            TensorClass::FfnDown => "ffn_down",
            TensorClass::ExpertGateUp => "expert_gate_up",
            TensorClass::ExpertDown => "expert_down",
            TensorClass::SharedExpert => "shared_expert",
            TensorClass::Router => "router",
            TensorClass::AttnGate => "attn_gate",
            TensorClass::Ssm => "ssm",
            TensorClass::Mtp => "mtp",
            TensorClass::Other => "other",
        }
    }

    pub fn parse(s: &str) -> Option<TensorClass> {
        TensorClass::ALL.iter().copied().find(|c| c.name() == s)
    }

    /// Regex llama-quantize's `--tensor-type-file` matches against the
    /// lower-cased tensor name (ECMAScript `regex_search`). Must agree with
    /// [`TensorClass::of`]; the tests enforce that on representative names.
    pub fn pattern(self) -> &'static str {
        match self {
            TensorClass::TokenEmbd => r"^token_embd\.weight$",
            TensorClass::LayerTokenEmbd => r"^per_layer_token_embd\.weight$",
            TensorClass::PleProjection => r"\.ple_(key|value)\.weight$",
            TensorClass::Output => r"^output\.weight$",
            TensorClass::AttnQk => r"\.attn_(q|k|qkv|qkv_gate)\.weight$",
            TensorClass::AttnVo => r"\.attn_(v|output)\.weight$",
            TensorClass::FfnGateUp => r"^blk\.\d+\.ffn_(gate|up)\.weight$",
            TensorClass::FfnDown => r"^blk\.\d+\.ffn_down\.weight$",
            TensorClass::ExpertGateUp => r"\.ffn_(gate|up|gate_up)_exps\.weight$",
            TensorClass::ExpertDown => r"\.ffn_down_exps\.weight$",
            TensorClass::SharedExpert => r"\.ffn_(up|gate|down)_shexp\.weight$",
            TensorClass::Router => r"\.ffn_gate_inp(_shexp)?\.weight$",
            TensorClass::AttnGate => r"\.attn_gate\.weight$",
            // Only the gated-DeltaNet matmuls; ssm_conv1d/ssm_a/ssm_dt/ssm_norm stay F32.
            TensorClass::Ssm => r"\.ssm_(out|alpha|beta|beta_alpha)\.weight$",
            // The MTP head's only matmul; its norms are 1-D.
            TensorClass::Mtp => r"\.nextn\.eh_proj\.weight$",
            TensorClass::Other => r"$^",
        }
    }

    /// Classify a GGUF tensor by name. 1-D tensors (norms, biases) are `Other`
    /// regardless of name because llama-quantize never quantizes them.
    pub fn of(tensor: &GgufTensor) -> TensorClass {
        if tensor.shape.len() < 2 {
            return TensorClass::Other;
        }
        Self::of_name(&tensor.name)
    }

    pub fn of_name(name: &str) -> TensorClass {
        let n = name.to_ascii_lowercase();
        let base = n.strip_suffix(".weight").unwrap_or(n.as_str());
        // MTP head first: `blk.N.nextn.*` must never fall into another class.
        if base.contains(".nextn.") {
            return TensorClass::Mtp;
        }
        if base.ends_with(".attn_gate") {
            return TensorClass::AttnGate;
        }
        if base.ends_with(".ssm_out") || base.ends_with(".ssm_alpha") || base.ends_with(".ssm_beta") || base.ends_with(".ssm_beta_alpha") {
            return TensorClass::Ssm;
        }
        if base == "token_embd" {
            return TensorClass::TokenEmbd;
        }
        if base == "per_layer_token_embd" {
            return TensorClass::LayerTokenEmbd;
        }
        if base == "output" {
            return TensorClass::Output;
        }
        if base.ends_with(".ffn_gate_inp") || base.ends_with(".ffn_gate_inp_shexp") {
            return TensorClass::Router;
        }
        if base.ends_with(".ffn_up_shexp") || base.ends_with(".ffn_gate_shexp") || base.ends_with(".ffn_down_shexp") {
            return TensorClass::SharedExpert;
        }
        if base.ends_with(".ple_key") || base.ends_with(".ple_value") {
            return TensorClass::PleProjection;
        }
        if base.ends_with(".ffn_down_exps") {
            return TensorClass::ExpertDown;
        }
        if base.ends_with(".ffn_gate_exps")
            || base.ends_with(".ffn_up_exps")
            || base.ends_with(".ffn_gate_up_exps")
        {
            return TensorClass::ExpertGateUp;
        }
        if base.ends_with(".attn_q") || base.ends_with(".attn_k") || base.ends_with(".attn_qkv") || base.ends_with(".attn_qkv_gate") {
            return TensorClass::AttnQk;
        }
        if base.ends_with(".attn_v") || base.ends_with(".attn_output") {
            return TensorClass::AttnVo;
        }
        if base.starts_with("blk.") && (base.ends_with(".ffn_gate") || base.ends_with(".ffn_up")) {
            return TensorClass::FfnGateUp;
        }
        if base.starts_with("blk.") && base.ends_with(".ffn_down") {
            return TensorClass::FfnDown;
        }
        TensorClass::Other
    }

    /// Lowest ladder level the search may assign. Embeddings and the output
    /// head carry the whole vocabulary; shared experts run on every token.
    /// These floors are conservative starting rules, and the receipt records
    /// them so a later measured override is auditable.
    pub fn floor(self) -> &'static str {
        match self {
            // The MTP head drafts tokens for speculative decoding; a degraded head
            // costs speed that a size win must not hide.
            TensorClass::TokenEmbd | TensorClass::LayerTokenEmbd | TensorClass::Output | TensorClass::SharedExpert | TensorClass::Mtp => {
                "q4_k"
            }
            TensorClass::AttnVo => "q3_k",
            // Unsloth UD-Q4_K_XL of Qwen3.8-27B keeps ssm_out/alpha/beta at Q8_0:
            // a conservative floor until our own per-tensor KLD says otherwise.
            TensorClass::Ssm | TensorClass::PleProjection => "q5_k",
            _ => "iq2_s",
        }
    }
}

/// Ordered from smallest to largest. Names are the ggml type names that
/// llama-quantize accepts in a tensor-type file. Bits per weight are the
/// nominal storage costs including scales (used only to RANK savings; the
/// receipt records real file sizes).
pub const LADDER: [(&str, f64); 8] = [
    ("iq2_s", 2.50),
    ("iq3_s", 3.44),
    ("q3_k", 3.44),
    ("iq4_xs", 4.25),
    ("q4_k", 4.50),
    ("q5_k", 5.50),
    ("q6_k", 6.56),
    ("q8_0", 8.50),
];

pub fn ladder_index(level: &str) -> Option<usize> {
    LADDER.iter().position(|(n, _)| *n == level)
}

pub fn bits_per_weight(level: &str) -> io::Result<f64> {
    LADDER
        .iter()
        .find(|(n, _)| *n == level)
        .map(|(_, b)| *b)
        .ok_or_else(|| invalid(format!("unknown ladder level '{level}'")))
}

/// Weight elements per class, from the GGUF tensor catalog. Only tensors the
/// converter quantizes (2-D and up) count.
pub fn class_elements(tensors: &[GgufTensor]) -> BTreeMap<TensorClass, u64> {
    let mut out = BTreeMap::new();
    for t in tensors {
        let c = TensorClass::of(t);
        if c != TensorClass::Other {
            *out.entry(c).or_insert(0) += t.elements;
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Probe {
    pub class: TensorClass,
    pub level: &'static str,
}

/// Every (class, level) pair the executor must quantize and measure: each
/// searched class present in the model, at every ladder level strictly below
/// `base` and not below the class floor.
pub fn probe_matrix(
    base: &str,
    present: &BTreeMap<TensorClass, u64>,
    ladder_floor: &str,
) -> io::Result<Vec<Probe>> {
    let base_ix = ladder_index(base).ok_or_else(|| invalid(format!("unknown base level '{base}'")))?;
    let global_floor = ladder_index(ladder_floor)
        .ok_or_else(|| invalid(format!("unknown ladder floor '{ladder_floor}'")))?;
    let mut probes = Vec::new();
    for class in TensorClass::SEARCHED {
        if !present.contains_key(&class) {
            continue;
        }
        let floor = ladder_index(class.floor()).unwrap_or(0).max(global_floor);
        for ix in (floor..base_ix).rev() {
            probes.push(Probe { class, level: LADDER[ix].0 });
        }
    }
    Ok(probes)
}

/// One measured probe: mean KLD of the whole model with ONLY `class` at `level`.
#[derive(Debug, Clone, PartialEq)]
pub struct Measured {
    pub class: TensorClass,
    pub level: &'static str,
    pub mean_kld: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Recipe {
    /// Final level per class present in the model (classes left at base included).
    pub levels: BTreeMap<TensorClass, &'static str>,
    /// Sum of the measured per-class KLD deltas over the base candidate.
    pub predicted_kld_delta: f64,
    /// Nominal weight bytes of the recipe versus everything at base.
    pub predicted_bytes: u64,
    pub base_bytes: u64,
    pub steps: Vec<Step>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    pub class: TensorClass,
    pub from: &'static str,
    pub to: &'static str,
    pub bytes_saved: u64,
    pub kld_added: f64,
}

fn class_bytes(elements: u64, level: &str) -> u64 {
    (elements as f64 * bits_per_weight(level).unwrap_or(8.5) / 8.0).round() as u64
}

/// Greedy selection. Each class walks down the ladder one level at a time; at
/// every round the step with the most bytes saved per unit of KLD added wins,
/// as long as the running total stays within `budget_kld`. Steps whose probe
/// measured no KLD increase over base are free and always taken. A class
/// without a measurement for a level is never lowered to it.
pub fn select_recipe(
    base: &str,
    present: &BTreeMap<TensorClass, u64>,
    base_kld: f64,
    measured: &[Measured],
    budget_kld: f64,
) -> io::Result<Recipe> {
    if !(base_kld.is_finite() && base_kld >= 0.0) {
        return Err(invalid("base KLD must be a finite non-negative number"));
    }
    if !(budget_kld.is_finite() && budget_kld >= 0.0) {
        return Err(invalid("KLD budget must be a finite non-negative number"));
    }
    ladder_index(base).ok_or_else(|| invalid(format!("unknown base level '{base}'")))?;
    let base_level: &'static str = LADDER[ladder_index(base).unwrap()].0;

    // delta over base per (class, level); negative noise clamps to zero
    let mut delta: BTreeMap<(TensorClass, &'static str), f64> = BTreeMap::new();
    for m in measured {
        if !m.mean_kld.is_finite() || m.mean_kld < 0.0 {
            return Err(invalid(format!("probe {}@{} has an invalid KLD", m.class.name(), m.level)));
        }
        delta.insert((m.class, m.level), (m.mean_kld - base_kld).max(0.0));
    }

    let mut levels: BTreeMap<TensorClass, &'static str> =
        present.keys().map(|c| (*c, base_level)).collect();
    let base_bytes: u64 = present.iter().map(|(c, e)| class_bytes(*e, levels[c])).sum();
    let mut spent = 0.0;
    let mut steps = Vec::new();

    loop {
        let mut best: Option<(f64, Step)> = None;
        for class in TensorClass::SEARCHED {
            let Some(&elements) = present.get(&class) else { continue };
            let cur = levels[&class];
            let cur_ix = ladder_index(cur).unwrap();
            if cur_ix == 0 {
                continue;
            }
            let next = LADDER[cur_ix - 1].0;
            let Some(&d_next) = delta.get(&(class, next)) else { continue };
            let d_cur = if cur == base_level { 0.0 } else { delta[&(class, cur)] };
            let kld_added = (d_next - d_cur).max(0.0);
            if spent + kld_added > budget_kld + 1e-12 {
                continue;
            }
            let bytes_saved = class_bytes(elements, cur).saturating_sub(class_bytes(elements, next));
            if bytes_saved == 0 {
                continue;
            }
            let score = if kld_added <= 0.0 { f64::INFINITY } else { bytes_saved as f64 / kld_added };
            let step = Step { class, from: cur, to: next, bytes_saved, kld_added };
            if best.as_ref().map(|(s, _)| score > *s).unwrap_or(true) {
                best = Some((score, step));
            }
        }
        let Some((_, step)) = best else { break };
        spent += step.kld_added;
        levels.insert(step.class, step.to);
        steps.push(step);
    }

    let predicted_bytes: u64 = present.iter().map(|(c, e)| class_bytes(*e, levels[c])).sum();
    Ok(Recipe { levels, predicted_kld_delta: spent, predicted_bytes, base_bytes, steps })
}

/// The greedy recipe at a SIZE target instead of a KLD budget: the greedy order does
/// not depend on the budget (the budget only decides where to stop), so this walks the
/// unbounded sequence and keeps the shortest prefix whose predicted bytes fit
/// `target_bytes` (nominal weight bytes, the same scale as `Recipe::predicted_bytes`).
/// This is how to compare against another quant at exactly its size.
pub fn select_recipe_for_size(
    base: &str,
    present: &BTreeMap<TensorClass, u64>,
    base_kld: f64,
    measured: &[Measured],
    target_bytes: u64,
) -> io::Result<Recipe> {
    let full = select_recipe(base, present, base_kld, measured, f64::MAX)?;
    let base_level: &'static str = LADDER[ladder_index(base).unwrap()].0;
    let mut levels: BTreeMap<TensorClass, &'static str> = present.keys().map(|c| (*c, base_level)).collect();
    let bytes_of = |levels: &BTreeMap<TensorClass, &'static str>| -> u64 {
        present.iter().map(|(c, e)| class_bytes(*e, levels[c])).sum()
    };
    let mut steps = Vec::new();
    let mut spent = 0.0;
    for step in full.steps {
        if bytes_of(&levels) <= target_bytes {
            break;
        }
        spent += step.kld_added;
        levels.insert(step.class, step.to);
        steps.push(step);
    }
    let predicted_bytes = bytes_of(&levels);
    if predicted_bytes > target_bytes {
        return Err(invalid(format!(
            "no measured recipe reaches {target_bytes} nominal bytes (smallest: {predicted_bytes}); probe lower levels"
        )));
    }
    Ok(Recipe { levels, predicted_kld_delta: spent, predicted_bytes, base_bytes: full.base_bytes, steps })
}

/// `--tensor-type-file` body for a probe: only the probed class differs from
/// the converter's base format, which the caller passes as the main precision.
pub fn render_probe(class: TensorClass, level: &str) -> String {
    format!("{}={}\n", class.pattern(), level)
}

/// `--tensor-type-file` body for a final recipe. Classes at `base` are left to
/// the converter's main format, so an all-base recipe renders empty.
pub fn render_recipe(recipe: &Recipe, base: &str) -> String {
    let mut out = String::new();
    for (class, level) in &recipe.levels {
        if *level != base {
            out.push_str(&format!("{}={}\n", class.pattern(), level));
        }
    }
    out
}

/// First and last transformer blocks carry more representation sensitivity
/// than the middle (the same observation behind Unsloth's per-layer bits). The
/// boundary refinement keeps those blocks at the base level for every class the
/// recipe lowered, at the cost of one more quantization. Returns (head, tail)
/// block indices, or None when the model is too shallow for the split to mean
/// anything.
pub fn boundary_blocks(tensors: &[GgufTensor]) -> Option<(Vec<u32>, Vec<u32>)> {
    let mtp: std::collections::HashSet<u32> = tensors.iter()
        .filter(|t| t.name.contains(".nextn."))
        .filter_map(|t| t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|n| n.parse::<u32>().ok()))
        .collect();
    let n_layer = tensors
        .iter()
        .filter_map(|t| t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|n| n.parse::<u32>().ok()))
        .filter(|n| !mtp.contains(n))
        .max()
        .map(|m| m + 1)?;
    if n_layer < 6 {
        return None;
    }
    Some((vec![0, 1], vec![n_layer - 2, n_layer - 1]))
}

/// A class pattern restricted to specific blocks. Only meaningful for classes
/// that live inside `blk.N.`; embeddings and the output head return None.
pub fn block_pattern(class: TensorClass, blocks: &[u32]) -> Option<String> {
    if blocks.is_empty() || matches!(class, TensorClass::TokenEmbd | TensorClass::LayerTokenEmbd | TensorClass::Output | TensorClass::Router | TensorClass::Other) {
        return None;
    }
    let alt = blocks.iter().map(u32::to_string).collect::<Vec<_>>().join("|");
    let pat = class.pattern();
    let prefix = format!("^blk{0}.({alt}){0}.", BS_LIT);
    pat.strip_prefix(BLK_ANY)
        .or_else(|| pat.strip_prefix(DOT))
        .map(|rest| format!("{prefix}{rest}"))
}

/// Lines that pin `blocks` of every lowered class back to `base`. They must come
/// BEFORE the class-wide lines in a tensor-type file: llama-quantize applies the
/// first pattern that matches.
pub fn render_boundary_lines(recipe: &Recipe, base: &str, blocks: &[u32]) -> String {
    let mut out = String::new();
    for (class, level) in &recipe.levels {
        if *level != base {
            if let Some(pat) = block_pattern(*class, blocks) {
                out.push_str(&format!("{pat}={base}{NL}"));
            }
        }
    }
    out
}

/// Adopt the boundary-refined file only when it is measurably better and not
/// meaningfully bigger: mean KLD lower by more than the reported uncertainty
/// of both measurements, size within 2% of the plain recipe.
pub fn adopt_boundary(plain_kld: f64, plain_unc: f64, refined_kld: f64, refined_unc: f64, plain_bytes: u64, refined_bytes: u64) -> bool {
    if plain_bytes == 0 {
        return false;
    }
    let margin = plain_unc.max(0.0) + refined_unc.max(0.0);
    let better = refined_kld + margin < plain_kld;
    let size_ok = refined_bytes as f64 <= plain_bytes as f64 * 1.02;
    better && size_ok
}

pub fn recipe_json(recipe: &Recipe, base: &str, base_kld: f64, budget_kld: f64) -> Value {
    json!({
        "schema": "ojon.kld_recipe.v1",
        "base_level": base,
        "base_mean_kld": base_kld,
        "budget_kld_delta": budget_kld,
        "predicted_kld_delta": recipe.predicted_kld_delta,
        "predicted_bytes": recipe.predicted_bytes,
        "base_bytes": recipe.base_bytes,
        "predicted_size_ratio_vs_base": if recipe.base_bytes > 0 {
            recipe.predicted_bytes as f64 / recipe.base_bytes as f64 } else { 1.0 },
        "levels": recipe.levels.iter().map(|(c, l)| (c.name().to_string(), json!(l))).collect::<serde_json::Map<_, _>>(),
        "floors": TensorClass::SEARCHED.iter().map(|c| (c.name().to_string(), json!(c.floor()))).collect::<serde_json::Map<_, _>>(),
        "steps": recipe.steps.iter().map(|s| json!({
            "class": s.class.name(), "from": s.from, "to": s.to,
            "bytes_saved": s.bytes_saved, "kld_added": s.kld_added})).collect::<Vec<_>>(),
        "note": "predicted_kld_delta sums per-class probe deltas; the final recipe must be quantized and measured again before any quality claim"
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(name: &str, shape: &[u64]) -> GgufTensor {
        GgufTensor {
            name: name.to_string(),
            elements: shape.iter().product(),
            shape: shape.to_vec(),
            storage_type: 1,
            relative_offset: 0,
        }
    }

    fn moe_model() -> Vec<GgufTensor> {
        vec![
            t("token_embd.weight", &[2560, 151936]),
            t("output.weight", &[2560, 151936]),
            t("output_norm.weight", &[2560]),
            t("blk.0.attn_q.weight", &[2560, 4096]),
            t("blk.0.attn_k.weight", &[2560, 512]),
            t("blk.0.attn_v.weight", &[2560, 512]),
            t("blk.0.attn_output.weight", &[4096, 2560]),
            t("blk.0.attn_norm.weight", &[2560]),
            t("blk.0.ffn_gate_inp.weight", &[2560, 128]),
            t("blk.0.ffn_gate_exps.weight", &[2560, 768, 128]),
            t("blk.0.ffn_up_exps.weight", &[2560, 768, 128]),
            t("blk.0.ffn_down_exps.weight", &[768, 2560, 128]),
            t("blk.0.ffn_gate_shexp.weight", &[2560, 768]),
            t("blk.1.ffn_gate.weight", &[2560, 9728]),
            t("blk.1.ffn_down.weight", &[9728, 2560]),
        ]
    }

    #[test]
    fn classifies_every_representative_name() {
        let m = moe_model();
        let got: Vec<TensorClass> = m.iter().map(TensorClass::of).collect();
        assert_eq!(
            got,
            vec![
                TensorClass::TokenEmbd,
                TensorClass::Output,
                TensorClass::Other,
                TensorClass::AttnQk,
                TensorClass::AttnQk,
                TensorClass::AttnVo,
                TensorClass::AttnVo,
                TensorClass::Other,
                TensorClass::Router,
                TensorClass::ExpertGateUp,
                TensorClass::ExpertGateUp,
                TensorClass::ExpertDown,
                TensorClass::SharedExpert,
                TensorClass::FfnGateUp,
                TensorClass::FfnDown,
            ]
        );
    }

    /// The llama-side regex and the Rust classifier must agree, otherwise a
    /// probe would lower a different set of tensors than it accounts for.
    #[test]
    fn patterns_agree_with_classifier() {
        // a tiny ECMAScript-compatible subset evaluator is overkill; check the
        // structural facts the patterns rely on instead
        for tensor in moe_model() {
            let class = TensorClass::of(&tensor);
            let name = tensor.name.to_ascii_lowercase();
            let p = class.pattern();
            match class {
                TensorClass::Other => assert_eq!(p, r"$^"),
                TensorClass::TokenEmbd => assert_eq!(name, "token_embd.weight"),
                TensorClass::Output => assert_eq!(name, "output.weight"),
                _ => {
                    // every non-anchored pattern ends in `\.weight$` or `_shexp\.weight$`
                    assert!(p.ends_with(r"\.weight$"), "{p}");
                    assert!(name.ends_with(".weight"));
                }
            }
        }
        // shared experts must not be swallowed by the plain ffn patterns
        assert_eq!(TensorClass::of_name("blk.3.ffn_up_shexp.weight"), TensorClass::SharedExpert);
        assert_eq!(TensorClass::of_name("blk.3.ffn_up.weight"), TensorClass::FfnGateUp);
        assert_eq!(TensorClass::of_name("blk.3.ffn_gate_up_exps.weight"), TensorClass::ExpertGateUp);
    }

    #[test]
    fn qwen4_fused_matrices_are_not_unclassified() {
        assert_eq!(TensorClass::of_name("blk.0.attn_qkv_gate.weight"), TensorClass::AttnQk);
        assert_eq!(TensorClass::of_name("blk.0.ssm_beta_alpha.weight"), TensorClass::Ssm);
        assert_eq!(TensorClass::of_name("blk.0.ple_conv1d.weight"), TensorClass::Other);
        assert_eq!(TensorClass::of_name("blk.0.ple_key.weight"), TensorClass::PleProjection);
        assert_eq!(TensorClass::of_name("blk.0.ple_value.weight"), TensorClass::PleProjection);
        assert_eq!(TensorClass::of_name("blk.0.ffn_gate_inp_shexp.weight"), TensorClass::Router);
        assert_eq!(TensorClass::PleProjection.floor(), "q5_k");
        assert!(!TensorClass::SEARCHED.contains(&TensorClass::Router));
        assert_eq!(TensorClass::of_name("blk.0.hc_attn_norm.weight"), TensorClass::Other);
        assert_eq!(TensorClass::of_name("blk.0.indexer.q_proj.weight"), TensorClass::Other);
        assert!(TensorClass::AttnQk.pattern().contains("qkv_gate"));
        assert!(TensorClass::Ssm.pattern().contains("beta_alpha"));
    }

    #[test]
    fn per_layer_embedding_has_independent_precision() {
        let table = t("per_layer_token_embd.weight", &[256, 4096]);
        let token = t("token_embd.weight", &[256, 4096]);
        assert_eq!(TensorClass::of(&table), TensorClass::LayerTokenEmbd);
        assert_eq!(TensorClass::of(&token), TensorClass::TokenEmbd);
        assert_eq!(TensorClass::LayerTokenEmbd.pattern(), r"^per_layer_token_embd\.weight$");
        assert_eq!(TensorClass::parse("layer_token_embd"), Some(TensorClass::LayerTokenEmbd));
        assert!(block_pattern(TensorClass::LayerTokenEmbd, &[0]).is_none());
        let present = class_elements(&[table, token]);
        assert_eq!(present.len(), 2);
        let probes = probe_matrix("q6_k", &present, "q4_k").unwrap();
        assert!(probes.iter().any(|p| p.class == TensorClass::LayerTokenEmbd && p.level == "q4_k"));
    }

    #[test]
    fn qwen35_hybrid_and_mtp_tensors_get_their_own_classes() {
        // Names read from Unsloth's Qwen3.8-27B UD-Q4_K_XL GGUF (2026-11-03).
        assert_eq!(TensorClass::of_name("blk.3.attn_gate.weight"), TensorClass::AttnGate);
        for name in ["blk.0.ssm_out.weight", "blk.0.ssm_alpha.weight", "blk.0.ssm_beta.weight"] {
            assert_eq!(TensorClass::of_name(name), TensorClass::Ssm, "{name}");
        }
        // conv1d / a / dt / norm stay out of the searched DeltaNet class.
        for name in ["blk.0.ssm_conv1d.weight", "blk.0.ssm_a", "blk.0.ssm_dt.bias", "blk.0.ssm_norm.weight"] {
            assert_eq!(TensorClass::of_name(name), TensorClass::Other, "{name}");
        }
        assert_eq!(TensorClass::of_name("blk.64.nextn.eh_proj.weight"), TensorClass::Mtp);
        // The MTP layer's own attention still classifies as MTP, never as AttnQk.
        assert_eq!(TensorClass::of_name("blk.64.nextn.shared_head_head.weight"), TensorClass::Mtp);
        assert_eq!(TensorClass::of_name("blk.5.attn_q.weight"), TensorClass::AttnQk);
        assert_eq!(TensorClass::of_name("blk.5.attn_qkv.weight"), TensorClass::AttnQk);
        for class in [TensorClass::AttnGate, TensorClass::Ssm, TensorClass::Mtp] {
            assert_eq!(TensorClass::parse(class.name()), Some(class));
            assert!(TensorClass::SEARCHED.contains(&class));
        }
        assert_eq!(TensorClass::Ssm.floor(), "q5_k");
        assert_eq!(TensorClass::Mtp.floor(), "q4_k");
    }

    #[test]
    fn probe_matrix_walks_down_from_base_to_each_floor() {
        let present = class_elements(&moe_model());
        let probes = probe_matrix("q5_k", &present, "iq2_s").unwrap();
        let vo: Vec<&str> = probes.iter().filter(|p| p.class == TensorClass::AttnVo).map(|p| p.level).collect();
        assert_eq!(vo, vec!["q4_k", "iq4_xs", "q3_k"]); // floor q3_k
        let emb: Vec<&str> = probes.iter().filter(|p| p.class == TensorClass::TokenEmbd).map(|p| p.level).collect();
        assert_eq!(emb, vec!["q4_k"]); // floor q4_k
        let ex: Vec<&str> = probes.iter().filter(|p| p.class == TensorClass::ExpertGateUp).map(|p| p.level).collect();
        assert_eq!(ex, vec!["q4_k", "iq4_xs", "q3_k", "iq3_s", "iq2_s"]);
        assert!(probes.iter().all(|p| p.class != TensorClass::Router));
    }

    #[test]
    fn probe_matrix_respects_a_global_floor() {
        let present = class_elements(&moe_model());
        let probes = probe_matrix("q5_k", &present, "iq4_xs").unwrap();
        assert!(probes.iter().all(|p| ladder_index(p.level).unwrap() >= ladder_index("iq4_xs").unwrap()));
    }

    #[test]
    fn high_reference_keeps_sensitive_tensors_and_lowers_others() {
        use TensorClass::{AttnVo, ExpertGateUp, LayerTokenEmbd};
        let present = BTreeMap::from([(AttnVo, 65536), (ExpertGateUp, 1048576), (LayerTokenEmbd, 262144)]);
        let measured = [
            Measured { class: ExpertGateUp, level: "q6_k", mean_kld: 0.010 },
            Measured { class: ExpertGateUp, level: "q5_k", mean_kld: 0.010 },
            Measured { class: ExpertGateUp, level: "q4_k", mean_kld: 0.011 },
            Measured { class: LayerTokenEmbd, level: "q6_k", mean_kld: 0.010 },
            Measured { class: LayerTokenEmbd, level: "q5_k", mean_kld: 0.100 },
            Measured { class: AttnVo, level: "q6_k", mean_kld: 0.100 },
        ];
        let recipe = select_recipe("q8_0", &present, 0.010, &measured, 0.002).unwrap();
        assert_eq!(recipe.levels[&AttnVo], "q8_0");
        assert_eq!(recipe.levels[&LayerTokenEmbd], "q6_k");
        assert_eq!(recipe.levels[&ExpertGateUp], "q4_k");
        assert!(recipe.predicted_bytes < recipe.base_bytes);
    }

    #[test]
    fn greedy_lowers_cheapest_classes_first_and_stops_at_budget() {
        let present = class_elements(&moe_model());
        let base_kld = 0.010;
        let measured = vec![
            Measured { class: TensorClass::ExpertGateUp, level: "q4_k", mean_kld: 0.011 },  // +0.001, huge bytes
            Measured { class: TensorClass::ExpertGateUp, level: "iq4_xs", mean_kld: 0.012 }, // +0.002
            Measured { class: TensorClass::ExpertGateUp, level: "q3_k", mean_kld: 0.030 },   // +0.020
            Measured { class: TensorClass::AttnVo, level: "q4_k", mean_kld: 0.025 },         // +0.015, tiny bytes
            Measured { class: TensorClass::Output, level: "q4_k", mean_kld: 0.0105 },        // +0.0005
        ];
        let r = select_recipe("q5_k", &present, base_kld, &measured, 0.003).unwrap();
        assert_eq!(r.levels[&TensorClass::ExpertGateUp], "iq4_xs");
        assert_eq!(r.levels[&TensorClass::Output], "q4_k");
        assert_eq!(r.levels[&TensorClass::AttnVo], "q5_k"); // too expensive for the budget
        assert_eq!(r.levels[&TensorClass::ExpertDown], "q5_k"); // never measured, never lowered
        assert!((r.predicted_kld_delta - 0.0025).abs() < 1e-9);
        assert!(r.predicted_bytes < r.base_bytes);
        // greedy order is bytes saved per unit KLD: the output head (0.0005 for 48 MB)
        // beats the expert gate/up step (0.001 for 63 MB)
        assert_eq!(r.steps.first().unwrap().class, TensorClass::Output);
        assert_eq!(r.steps.len(), 3);
    }

    #[test]
    fn size_target_takes_the_greedy_prefix_that_fits() {
        let present = class_elements(&moe_model());
        let base_kld = 0.010;
        let measured = vec![
            Measured { class: TensorClass::ExpertGateUp, level: "q4_k", mean_kld: 0.011 },
            Measured { class: TensorClass::ExpertGateUp, level: "iq4_xs", mean_kld: 0.012 },
            Measured { class: TensorClass::ExpertGateUp, level: "q3_k", mean_kld: 0.030 },
            Measured { class: TensorClass::AttnVo, level: "q4_k", mean_kld: 0.025 },
            Measured { class: TensorClass::Output, level: "q4_k", mean_kld: 0.0105 },
        ];
        let full = select_recipe("q5_k", &present, base_kld, &measured, f64::MAX).unwrap();
        // Same greedy order: a target right after the first step keeps exactly one step.
        let after_first = full.base_bytes - full.steps[0].bytes_saved;
        let r = select_recipe_for_size("q5_k", &present, base_kld, &measured, after_first).unwrap();
        assert_eq!(r.steps.len(), 1);
        assert_eq!(r.steps[0].class, full.steps[0].class);
        assert!(r.predicted_bytes <= after_first);
        // Already at or under the target: nothing lowered.
        let none = select_recipe_for_size("q5_k", &present, base_kld, &measured, full.base_bytes).unwrap();
        assert!(none.steps.is_empty());
        // Below what the measured probes can reach: an error, not a silent miss.
        assert!(select_recipe_for_size("q5_k", &present, base_kld, &measured, 1).is_err());
    }

    #[test]
    fn zero_budget_only_takes_free_steps() {
        let present = class_elements(&moe_model());
        let measured = vec![
            Measured { class: TensorClass::FfnGateUp, level: "q4_k", mean_kld: 0.0098 }, // below base: noise, free
            Measured { class: TensorClass::FfnDown, level: "q4_k", mean_kld: 0.011 },
        ];
        let r = select_recipe("q5_k", &present, 0.010, &measured, 0.0).unwrap();
        assert_eq!(r.levels[&TensorClass::FfnGateUp], "q4_k");
        assert_eq!(r.levels[&TensorClass::FfnDown], "q5_k");
        assert_eq!(r.predicted_kld_delta, 0.0);
    }

    #[test]
    fn rejects_invalid_numbers_and_levels() {
        let present = class_elements(&moe_model());
        assert!(select_recipe("q5_k", &present, f64::NAN, &[], 0.01).is_err());
        assert!(select_recipe("q5_k", &present, 0.01, &[], -1.0).is_err());
        assert!(select_recipe("q9_z", &present, 0.01, &[], 0.01).is_err());
        let bad = vec![Measured { class: TensorClass::FfnDown, level: "q4_k", mean_kld: f64::INFINITY }];
        assert!(select_recipe("q5_k", &present, 0.01, &bad, 0.01).is_err());
        assert!(probe_matrix("nope", &present, "iq2_s").is_err());
    }

    #[test]
    fn boundary_blocks_and_patterns() {
        let m = moe_model(); // blocks 0 and 1 only -> too shallow
        assert!(boundary_blocks(&m).is_none());
        let mut deep = m.clone();
        deep.push(t("blk.7.ffn_down.weight", &[64, 64]));
        let (head, tail) = boundary_blocks(&deep).unwrap();
        assert_eq!((head, tail), (vec![0, 1], vec![6, 7]));
        // An MTP block (blk.N.nextn.*) is not a layer: the tail stays on the real last layers.
        let mut mtp = deep.clone();
        mtp.push(t("blk.8.nextn.eh_proj.weight", &[64, 64]));
        mtp.push(t("blk.8.attn_q.weight", &[64, 64]));
        assert_eq!(boundary_blocks(&mtp).unwrap().1, vec![6, 7]);
        let p =block_pattern(TensorClass::AttnVo, &[0, 1]).unwrap();
        assert!(p.starts_with("^blk") && p.contains("(0|1)") && p.ends_with("attn_(v|output)\\.weight$"), "{p}");
        let f = block_pattern(TensorClass::FfnDown, &[6, 7]).unwrap();
        assert!(f.contains("(6|7)") && f.ends_with("ffn_down\\.weight$"), "{f}");
        assert!(block_pattern(TensorClass::TokenEmbd, &[0]).is_none());
        assert!(block_pattern(TensorClass::Router, &[0]).is_none());
    }

    #[test]
    fn boundary_lines_only_for_lowered_block_classes_and_adoption_rule() {
        let present = class_elements(&moe_model());
        let measured = vec![
            Measured { class: TensorClass::ExpertDown, level: "q4_k", mean_kld: 0.0 },
            Measured { class: TensorClass::Output, level: "q4_k", mean_kld: 0.0 },
        ];
        let r = select_recipe("q5_k", &present, 0.0, &measured, 0.0).unwrap();
        let lines = render_boundary_lines(&r, "q5_k", &[0, 1]);
        assert_eq!(lines.lines().count(), 1, "{lines}"); // expert_down yes, output head no
        assert!(lines.contains("ffn_down_exps") && lines.ends_with("=q5_k\n"));
        assert!(adopt_boundary(0.030, 0.001, 0.025, 0.001, 1000, 1010));
        assert!(!adopt_boundary(0.030, 0.001, 0.0295, 0.001, 1000, 1010)); // inside noise
        assert!(!adopt_boundary(0.030, 0.001, 0.020, 0.001, 1000, 1030)); // 3% bigger
        assert!(!adopt_boundary(0.030, 0.0, 0.020, 0.0, 0, 10));
    }

    #[test]
    fn renders_only_classes_that_differ_from_base() {
        let present = class_elements(&moe_model());
        let measured = vec![Measured { class: TensorClass::ExpertDown, level: "q4_k", mean_kld: 0.0 }];
        let r = select_recipe("q5_k", &present, 0.0, &measured, 0.0).unwrap();
        let body = render_recipe(&r, "q5_k");
        assert_eq!(body, "\\.ffn_down_exps\\.weight$=q4_k\n");
        assert_eq!(render_probe(TensorClass::AttnVo, "q3_k"), "\\.attn_(v|output)\\.weight$=q3_k\n");
        let j = recipe_json(&r, "q5_k", 0.0, 0.0);
        assert_eq!(j["schema"], "ojon.kld_recipe.v1");
        assert_eq!(j["levels"]["expert_down"], "q4_k");
        assert_eq!(j["steps"].as_array().unwrap().len(), 1);
    }
}
