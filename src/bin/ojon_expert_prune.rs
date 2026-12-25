//! ojon_expert_prune plan  <model.gguf> <LLAMA_MOE_TRACE file> <keep> <keep.json>
//! ojon_expert_prune prune <model.gguf> <keep.json> <output.gguf>
//! plan: counts expert use per layer from a Twarok routing trace, writes the kept ids and the routing share kept.
//! prune: writes a smaller GGUF with only those experts (router rows sliced, expert_count patched).
use ojon_backend::{gguf::{inspect_gguf, inspect_gguf_metadata}, quant::expert_prune};
use serde_json::{json, Value};
use std::{env, fs, io, path::Path, process::ExitCode};

fn run() -> io::Result<()> {
    let a: Vec<String> = env::args().collect();
    let bad = || io::Error::new(io::ErrorKind::InvalidInput, "usage: plan MODEL TRACE KEEP OUT.json | prune MODEL KEEP.json OUT.gguf");
    match a.get(1).map(String::as_str) {
        Some("plan") if a.len() == 6 => {
            let m = Path::new(&a[2]);
            let arch = inspect_gguf(m)?.architecture.ok_or_else(bad)?;
            let md = inspect_gguf_metadata(m)?;
            let (n_layer, n_exp) = (md.int(&format!("{arch}.block_count")).ok_or_else(bad)? as usize, md.int(&format!("{arch}.expert_count")).ok_or_else(bad)? as usize);
            let keep: usize = a[4].parse().map_err(|_| bad())?;
            let counts = expert_prune::count_trace(Path::new(&a[3]), n_layer, n_exp)?;
            let sets = expert_prune::keep_sets(&counts, keep);
            let share = expert_prune::kept_share(&counts, &sets);
            let routed: u64 = counts.iter().flatten().sum();
            let min = share.iter().cloned().fold(1.0, f64::min);
            let mean = share.iter().sum::<f64>() / share.len().max(1) as f64;
            fs::write(&a[5], serde_json::to_vec_pretty(&json!({"model": a[2], "trace": a[3], "keep": keep, "expert_count": n_exp,
                "routed_ids": routed, "kept_share_mean": mean, "kept_share_min": min, "kept_share": share, "layers": sets}))?)?;
            println!("PLAN keep={keep}/{n_exp} routed_ids={routed} kept_share mean={mean:.4} min={min:.4} -> {}", a[5]);
        }
        Some("prune") if a.len() == 5 => {
            let v: Value = serde_json::from_slice(&fs::read(&a[3])?)?;
            let sets: Vec<Vec<usize>> = serde_json::from_value(v["layers"].clone())?;
            let n = expert_prune::prune(Path::new(&a[2]), Path::new(&a[4]), &sets)?;
            println!("PRUNED bytes={n} -> {}", a[4]);
        }
        _ => return Err(bad()),
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() { Ok(()) => ExitCode::SUCCESS, Err(e) => { eprintln!("ojon_expert_prune: {e}"); ExitCode::FAILURE } }
}
