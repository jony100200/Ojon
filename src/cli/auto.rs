//! `auto-quant`: the one-command front door.
//!
//! Load an original, pick a preset, press. Everything below is the existing
//! measured pipeline (importance matrix from a hold-out split, per-class KLD
//! probes, greedy recipe, boundary refinement, final measurement, receipt)
//! with defaults chosen so the common case needs no flags. Every default is
//! printed in plan mode and written into the receipt, so "easy" never means
//! "hidden".
use crate::cli::common::{invalid, next_argument};
use ojon_backend::discovery::{resolve_backend_command, BackendId};
use ojon_backend::kld::KldSettings;
use ojon_backend::recipe_run::{plain, prepare_recipe, run_recipe, RecipeJob};
use std::ffi::OsString;
use std::io;
use std::path::PathBuf;

/// Presets are the three answers people actually give to "how much loss is ok?".
/// They set the base precision every class starts from, the lowest level the
/// search may try, and the mean / tail KLD budgets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    Smallest,
    Balanced,
    Safest,
}

impl Preset {
    pub fn parse(s: &str) -> io::Result<Preset> {
        match s {
            "smallest" => Ok(Preset::Smallest),
            "balanced" => Ok(Preset::Balanced),
            "safest" => Ok(Preset::Safest),
            other => Err(invalid(format!("unknown preset '{other}'; use smallest, balanced or safest"))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Preset::Smallest => "smallest",
            Preset::Balanced => "balanced",
            Preset::Safest => "safest",
        }
    }

    /// (base, floor, mean KLD budget over base, p99 budget over base)
    pub fn knobs(self) -> (&'static str, &'static str, f64, f64) {
        match self {
            Preset::Smallest => ("q4_k", "iq2_s", 0.02, 0.08),
            Preset::Balanced => ("q5_k", "iq3_s", 0.01, 0.05),
            Preset::Safest => ("q6_k", "q4_k", 0.005, 0.03),
        }
    }

    pub fn meaning(self) -> &'static str {
        match self {
            Preset::Smallest => "smallest file that keeps the output distribution within a relaxed budget; expect visible changes on hard prompts",
            Preset::Balanced => "default: near-q5 quality at the smallest size the measurements allow",
            Preset::Safest => "q6 base, tight budget; for models you will not re-test downstream",
        }
    }
}

pub fn handle(cmd: &str, mut args: impl Iterator<Item = OsString>) -> io::Result<bool> {
    if cmd == "recipe-library" {
        // recipe-library list: every stored family recipe (signature/preset).
        let lib = ojon_backend::quant::recipe_library::library_dir()?;
        println!("library: {}", plain(&lib));
        for fam in std::fs::read_dir(&lib).into_iter().flatten().flatten() {
            for preset in std::fs::read_dir(fam.path()).into_iter().flatten().flatten() {
                println!("  {} / {}", fam.file_name().to_string_lossy(), preset.file_name().to_string_lossy());
            }
        }
        return Ok(true);
    }
    if cmd != "auto-quant" {
        return Ok(false);
    }
    let source = PathBuf::from(next_argument(&mut args, "original F16/BF16 GGUF model")?);
    let output_dir = PathBuf::from(next_argument(&mut args, "empty output directory")?);
    let mut preset = Preset::Balanced;
    let mut corpus: Option<PathBuf> = None;
    let mut eval_corpus: Option<PathBuf> = None;
    let mut device: Option<String> = None;
    let mut chunks = 24u32;
    let mut target_bytes: Option<u64> = None;
    let mut threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4);
    let (mut confirm, mut resume, mut json, mut force_search) = (false, false, false, false);
    let text = |v: OsString, what: &str| -> io::Result<String> {
        v.to_str().map(str::to_owned).ok_or_else(|| invalid(format!("{what} requires UTF-8")))
    };
    while let Some(option) = args.next() {
        match option.to_str() {
            Some("--preset") => preset = Preset::parse(&text(next_argument(&mut args, "preset")?, "preset")?)?,
            Some("--corpus") => corpus = Some(PathBuf::from(next_argument(&mut args, "calibration text")?)),
            Some("--eval-corpus") => eval_corpus = Some(PathBuf::from(next_argument(&mut args, "held-out text")?)),
            Some("--chunks") => chunks = text(next_argument(&mut args, "chunks")?, "chunks")?.parse().map_err(|_| invalid("chunks must be a number"))?,
            Some("--device") => device = Some(text(next_argument(&mut args, "backend device list, e.g. Vulkan0")?, "device")?),
            Some("--threads") => threads = text(next_argument(&mut args, "threads")?, "threads")?.parse().map_err(|_| invalid("threads must be a number"))?,
            Some("--confirm") => confirm = true,
            Some("--resume") => resume = true,
            Some("--json") => json = true,
            Some("--search") => force_search = true,
            Some("--target-bytes") => target_bytes = Some(text(next_argument(&mut args, "target file size in bytes")?, "target-bytes")?.parse().map_err(|_| invalid("target-bytes must be a whole number of bytes"))?),
            _ => return Err(invalid(format!("unknown auto-quant option: {}", option.to_string_lossy()))),
        }
    }
    // Default corpus: the bundled calibration text. It is small; the plan says so
    // and points at corpus-build, because calibration text is the biggest lever.
    let corpus = corpus.unwrap_or_else(|| PathBuf::from("data").join("calibration.txt"));
    let (base, floor, budget, p99) = preset.knobs();
    let quantize_tool = resolve_backend_command(BackendId::LlamaQuantize, "llama-quantize")?;
    let perplexity_tool = resolve_backend_command(BackendId::LlamaPerplexity, "llama-perplexity")?;
    let imatrix_tool = resolve_backend_command(BackendId::LlamaImatrix, "llama-imatrix")?;

    // Known family (same architecture and tensor shapes as a model already measured):
    // apply its stored recipe, one quantization, instead of a new probe search.
    let library = ojon_backend::quant::recipe_library::library_dir()?;
    let signature = ojon_backend::quant::recipe_library::model_signature(&source).ok();
    // A size target needs its own search: the stored family recipe is for the preset budget.
    if let (Some(sig), false) = (&signature, force_search || target_bytes.is_some()) {
        if let Some(entry) = ojon_backend::quant::recipe_library::lookup(&library, sig, preset.name())? {
            println!("auto-quant: known family {sig} ({}): applying the stored measured recipe, no probe search", preset.name());
            println!("  recipe: {}", plain(&entry.receipt));
            if !confirm {
                println!("next_step: add --confirm (one quantization; --search forces a fresh search)");
                return Ok(true);
            }
            std::fs::create_dir_all(&output_dir)?;
            let verify_settings = eval_corpus.clone().map(|c| KldSettings {
                tool: perplexity_tool.clone(), corpus: c, gpu_layers: 99, fit: true, context: 512, chunks, device: device.clone(),
            });
            // Gate: this model's KLD may exceed the stored family result by at most the
            // preset's budget (an absolute gate = stored final mean + budget).
            let stored: serde_json::Value = serde_json::from_slice(&std::fs::read(&entry.receipt)?)?;
            let stored_final = stored["final"]["kld"]["mean"].as_f64().unwrap_or(0.0);
            let verify = verify_settings.as_ref().map(|s| (s, stored_final + budget));
            let out = ojon_backend::recipe_run::apply_recipe(
                &source, &output_dir, &entry.receipt, &quantize_tool, entry.imatrix.as_deref(), threads, verify, |line| eprintln!("{line}"),
            )?;
            println!("receipt: {}", plain(&out));
            return Ok(true);
        }
    }

    let plan = prepare_recipe(RecipeJob {
        source,
        output_dir,
        base,
        floor,
        budget_kld: budget,
        quantize_tool,
        imatrix: None,
        imatrix_tool: Some(imatrix_tool),
        threads,
        kld: KldSettings { tool: perplexity_tool, corpus, gpu_layers: 99, fit: true, context: 512, chunks, device },
        keep_probes: false,
        budget_p99: Some(p99),
        resume,
        eval_corpus,
        refine_boundaries: true, target_bytes,
        from_q8: false,
    })?;
    let plan_path = plan.write_plan()?;
    let plan_json = plan.plan_json();
    if json {
        let mut v = plan_json.clone();
        v["preset"] = serde_json::json!({"name": preset.name(), "meaning": preset.meaning()});
        println!("{}", serde_json::to_string_pretty(&v)?);
    } else {
        println!("auto-quant preset: {} ({})", preset.name(), preset.meaning());
        println!("  base {base}, floor {floor}, budget +{budget} mean KLD, +{p99} p99 KLD, imatrix auto, GPU fit auto, boundary refinement on");
        println!("  model: {} | classes {} | probes {} | quantizations {}", plain(&plan.job.source), plan.present.len(), plan.probes.len(), plan.probes.len() + 2 + 1);
        if let Some(w) = plan_json.get("corpus_warning").and_then(|v| v.as_str()) {
            println!("  warning: {w}; build a bigger one with: ojon corpus-build <out.txt> <your chats/docs/code>");
        }
        println!("  plan: {}", plain(&plan_path));
    }
    if !confirm {
        println!("next_step: add --confirm to run (one quantization per probe; hours for large MoE models; --resume continues a stopped run)");
        return Ok(true);
    }
    let receipt_path = run_recipe(&plan, |line| eprintln!("{line}"))?;
    let receipt: serde_json::Value = serde_json::from_slice(&std::fs::read(&receipt_path)?)?;
    // Remember the measured recipe for this family, so the next fine-tune/edit of the
    // same base needs one quantization instead of a search. Only within-budget results.
    // Size-targeted recipes are not the family default, so they are not stored.
    if let (Some(sig), true, None) = (&signature, receipt["final"]["measured_within_budget"].as_bool().unwrap_or(false), plan.job.target_bytes) {
        let imatrix = plan.job.imatrix.clone().or_else(|| {
            std::fs::read_dir(&plan.job.output_dir).ok()?.flatten().map(|e| e.path())
                .find(|p| p.to_string_lossy().ends_with("imatrix.gguf"))
        });
        let name = plan.job.source.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        match ojon_backend::quant::recipe_library::store(&library, sig, preset.name(), &receipt_path, imatrix.as_deref(), &name) {
            Ok(dir) => println!("library: stored this family's recipe at {}", plain(&dir)),
            Err(e) => println!("library: not stored ({e})"),
        }
    }
    let f = &receipt["final"];
    println!("receipt: {}", plain(&receipt_path));
    println!(
        "result: {} | {:.1}% of the original | mean KLD {} (base {}) | {}",
        f["path"].as_str().unwrap_or("?"),
        f["size_ratio_vs_source"].as_f64().unwrap_or(0.0) * 100.0,
        f["kld"]["mean"],
        receipt["base"]["kld"]["mean"],
        if f["measured_within_budget"].as_bool().unwrap_or(false) { "WITHIN BUDGET" } else { "OVER BUDGET: keep the base candidate" }
    );
    for key in ["base_advisory", "noise_advisory"] {
        if let Some(note) = receipt.get(key).and_then(|v| v.as_str()) {
            println!("advisory: {note}");
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_are_ordered_from_loose_to_tight() {
        let (b1, f1, k1, p1) = Preset::Smallest.knobs();
        let (b2, f2, k2, p2) = Preset::Balanced.knobs();
        let (b3, f3, k3, p3) = Preset::Safest.knobs();
        assert!(k1 > k2 && k2 > k3 && p1 > p2 && p2 > p3);
        assert_eq!((b1, b2, b3), ("q4_k", "q5_k", "q6_k"));
        assert_eq!((f1, f2, f3), ("iq2_s", "iq3_s", "q4_k"));
        assert_eq!(Preset::parse("balanced").unwrap(), Preset::Balanced);
        assert!(Preset::parse("fastest").is_err());
    }
}
