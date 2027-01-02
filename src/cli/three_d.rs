//! `3d-plan` / `3d-quant`: image-to-3D flow DiT safetensors -> Q4_K_M / Q5_K GGUF for ggml loaders.

use crate::cli::common::{invalid, next_argument};
use ojon_backend::models::three_d::{describe, prepare, run, Overrides, ThreeDQuant};
use std::ffi::OsString;
use std::io;
use std::path::{Path, PathBuf};

const HELP: &str = "3d-plan|3d-quant <source.safetensors | dir> <output dir> --quant Q4_K_M|Q5_K|Q6_K [--threads N] [--keep-blocks 0,29] [--keep-kinds mlp.mlp.2,to_kv] [--only-blocks 7] [--tag -name] [--prefix model.img2shape_512] [--name stem] [--recipe family.json] [--confirm]";

pub fn handle(cmd: &str, mut args: impl Iterator<Item = OsString>) -> io::Result<bool> {
    if cmd == "3d-recipe" {
        return recipe_cmd(args).map(|_| true);
    }
    if cmd == "3d-probe" {
        return probe_cmd(args).map(|()| true);
    }
    if cmd != "3d-plan" && cmd != "3d-quant" {
        return Ok(false);
    }
    let source = PathBuf::from(next_argument(&mut args, "source safetensors or model folder")?);
    let out_dir = PathBuf::from(next_argument(&mut args, "output directory")?);
    let (mut quant, mut threads, mut confirm) = (None, default_threads(), false);
    let mut ov = Overrides::default();
    while let Some(opt) = args.next() {
        match opt.to_str() {
            Some("--quant") => quant = Some(ThreeDQuant::from_name(&text(&mut args, "Q4_K_M, Q5_K or Q6_K")?)?),
            Some("--threads") => threads = text(&mut args, "thread count")?.parse().map_err(|_| invalid("--threads must be a number"))?,
            Some("--keep-blocks") => ov.keep_blocks = list(&text(&mut args, "block indices")?)?,
            Some("--only-blocks") => ov.only_blocks = Some(list(&text(&mut args, "block indices")?)?),
            Some("--keep-kinds") => ov.keep_kinds = text(&mut args, "tensor name suffixes")?.split(',').map(str::to_owned).collect(),
            Some("--prefix") => ov.prefix = text(&mut args, "tensor name prefix")?,
            Some("--name") => ov.name = Some(text(&mut args, "output file stem")?),
            Some("--tag") => ov.tag = text(&mut args, "file name tag")?,
            Some("--recipe") => ov.recipe = Some(ojon_backend::models::three_d_recipe::Recipe::load(Path::new(&text(&mut args, "recipe path")?))?),
            Some("--confirm") => confirm = true,
            _ => return Err(invalid(format!("unknown option {}; usage: {HELP}", opt.to_string_lossy()))),
        }
    }
    let quant = quant.ok_or_else(|| invalid(format!("--quant is required; usage: {HELP}")))?;
    if cmd == "3d-quant" && !confirm {
        return Err(invalid("3d-quant writes new files and requires --confirm"));
    }
    for file in flow_files(&source)? {
        let plan = prepare(&file, &out_dir, quant, threads, ov.clone())?;
        if cmd == "3d-plan" {
            println!("{}", serde_json::to_string_pretty(&describe(&plan)?)?);
        } else {
            std::fs::create_dir_all(&out_dir)?;
            let receipt = run(&plan, |m| eprintln!("{m}"))?;
            println!("{}", serde_json::to_string_pretty(&receipt)?);
        }
    }
    Ok(true)
}

/// A single file, or every `*_dit_*.safetensors` flow checkpoint in a model folder (or its `ckpts`).
fn flow_files(source: &Path) -> io::Result<Vec<PathBuf>> {
    if source.is_file() {
        return Ok(vec![source.to_path_buf()]);
    }
    let dir = if source.join("ckpts").is_dir() { source.join("ckpts") } else { source.to_path_buf() };
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "safetensors") && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains("_dit_")))
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(invalid(format!("no *_dit_*.safetensors flow checkpoints in {}", dir.display())));
    }
    Ok(files)
}

fn text(args: &mut impl Iterator<Item = OsString>, what: &str) -> io::Result<String> {
    next_argument(args, what)?.into_string().map_err(|_| invalid(format!("{what} must be UTF-8")))
}

fn default_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get().saturating_sub(2).clamp(1, 6)).unwrap_or(2)
}

fn list(text: &str) -> io::Result<Vec<usize>> {
    text.split(',').map(|n| n.trim().parse().map_err(|_| invalid("block list must be comma-separated numbers"))).collect()
}

const PROBE_HELP: &str = "3d-probe <source.safetensors | dir> [--threads N] [--prefix p] [--limit N] [--out report.json]";

/// Weight-space error map (Q4_K/Q5_K/Q6_K) of every safetensors file given; writes only the report.
fn probe_cmd(mut args: impl Iterator<Item = OsString>) -> io::Result<()> {
    let source = PathBuf::from(next_argument(&mut args, "source safetensors or model folder")?);
    let (mut threads, mut prefix, mut limit, mut out) = (default_threads(), String::new(), 0usize, None);
    while let Some(opt) = args.next() {
        match opt.to_str() {
            Some("--threads") => threads = text(&mut args, "thread count")?.parse().map_err(|_| invalid("--threads must be a number"))?,
            Some("--prefix") => prefix = text(&mut args, "tensor name prefix")?,
            Some("--limit") => limit = text(&mut args, "tensor count")?.parse().map_err(|_| invalid("--limit must be a number"))?,
            Some("--out") => out = Some(PathBuf::from(text(&mut args, "report path")?)),
            _ => return Err(invalid(format!("unknown option {}; usage: {PROBE_HELP}", opt.to_string_lossy()))),
        }
    }
    let files = if source.is_file() {
        vec![source]
    } else {
        let dir = if source.join("ckpts").is_dir() { source.join("ckpts") } else { source };
        let mut f: Vec<PathBuf> = std::fs::read_dir(&dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
            .collect();
        f.sort();
        f
    };
    let mut reports = Vec::new();
    for file in &files {
        eprintln!("probing {}", file.display());
        reports.push(ojon_backend::models::three_d_probe::probe(file, &prefix, threads, limit, |m| eprintln!("  {m}"))?);
    }
    let all = serde_json::json!({"schema": "ojon.3d_probe_set.v1", "files": reports});
    let text = serde_json::to_string_pretty(&all)?;
    match out {
        Some(p) => std::fs::write(p, text)?,
        None => println!("{text}"),
    }
    Ok(())
}

const RECIPE_HELP: &str = "3d-recipe draft <probe-report.json> --family NAME [--default Q5_K] [--ratio 1.15] [--out recipe.json]";

/// `3d-recipe draft`: a first per-family recipe from a `3d-probe` report.
fn recipe_cmd(mut args: impl Iterator<Item = OsString>) -> io::Result<()> {
    if args.next().and_then(|a| a.into_string().ok()).as_deref() != Some("draft") {
        return Err(invalid(format!("usage: {RECIPE_HELP}")));
    }
    let probe = PathBuf::from(args.next().ok_or_else(|| invalid(format!("usage: {RECIPE_HELP}")))?);
    let (mut family, mut default, mut ratio, mut out) = (None, "Q5_K".to_string(), 1.15f64, None);
    while let Some(a) = args.next() {
        match a.to_str() {
            Some("--family") => family = Some(text(&mut args, "family name")?),
            Some("--default") => default = text(&mut args, "default quant")?,
            Some("--ratio") => ratio = text(&mut args, "ratio")?.parse().map_err(|_| invalid("--ratio must be a number"))?,
            Some("--out") => out = Some(PathBuf::from(text(&mut args, "output path")?)),
            _ => return Err(invalid(format!("usage: {RECIPE_HELP}"))),
        }
    }
    let family = family.ok_or_else(|| invalid("--family is required"))?;
    let report: serde_json::Value = serde_json::from_slice(&std::fs::read(&probe)?).map_err(|e| invalid(format!("{}: {e}", probe.display())))?;
    let recipe = ojon_backend::models::three_d_recipe::draft(&report, &family, &default, ratio)?;
    let json = serde_json::to_string_pretty(&recipe).map_err(|e| invalid(e.to_string()))?;
    match out {
        Some(p) => std::fs::write(&p, json + "\n")?,
        None => println!("{json}"),
    }
    Ok(())
}
