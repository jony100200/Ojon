//! Public repository boundary check. Run from the repository root.
use std::{path::Path, process::Command};

const DOCS: &[&str] = &[
    "README.md",
    "USER_GUIDE.md",
    "ROADMAP.md",
    "CHANGELOG.md",
    "SECURITY.md",
    "THIRD_PARTY_NOTICES.md",
    "recipes/README.md",
    "docs/COMPATIBILITY.md",
    "docs/MINIMAX_H3.md",
    "docs/ECHO_RUST_QUANT.md",
    "docs/ple-gpu.md",
];
const ROOTS: &[&str] = &[
    "_local",
    "_private",
    "development",
    "research",
    "experiments",
    "session-logs",
    "logs",
    "_logs",
    "scratch",
    "_scratch",
    "outputs",
    "output",
    "models",
    "weights",
    "checkpoints",
    "downloads",
    ".agents",
    ".claude",
    ".codex",
];
const PRIVATE_EXT: &[&str] = &[
    "log",
    "jsonl",
    "sqlite",
    "sqlite3",
    "db",
    "safetensors",
    "gguf",
    "ggml",
    "ckpt",
    "pth",
    "onnx",
    "key",
    "pem",
    "token",
    "pyc",
];
// Existing compatibility and test adapters only. Shrink this list as native
// replacements pass parity; never add entries to introduce new Python code.
const LEGACY_PY: &[&str] = &[
    "scripts/comfy_gguf_parity.py",
    "scripts/comfy_gguf_smoke.py",
    "scripts/comfy_safetensors_video_smoke.py",
    "scripts/flint/run_live_benchmark.py",
    "scripts/make_ocr_pages.py",
    "scripts/ppm_to_png.py",
    "scripts/test_comfy_gguf_parity.py",
    "scripts/test_comfy_gguf_smoke.py",
    "scripts/test_comfy_safetensors_video_smoke.py",
    "scripts/test_video_quality_acceptance.py",
    "scripts/trellis3d_parity.py",
    "scripts/video_quality_acceptance.py",
    "src/quant/w4a8/torch_bridge.py",
    "src/workflows/hqq_bridge.py",
];

fn rejected(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let path = Path::new(&lower);
    let filename = path.file_name().and_then(|v| v.to_str()).unwrap_or("");
    let ext = path.extension().and_then(|v| v.to_str()).unwrap_or("");
    let root = lower.split('/').next().unwrap_or("");
    ROOTS.contains(&root)
        || lower
            .split('/')
            .any(|p| [".agents", ".claude", ".codex"].contains(&p))
        || ["agents.md", "claude.md", "codex.md", "gemini.md"].contains(&filename)
        || (filename.starts_with(".env") && filename != ".env.example")
        || PRIVATE_EXT.contains(&ext)
        || (["md", "markdown", "mdx"].contains(&ext) && !DOCS.contains(&name))
        || (["py", "pyw"].contains(&ext) && !LEGACY_PY.contains(&name))
}

fn git(args: &[&str]) -> Result<Vec<u8>, String> {
    let output = Command::new("git")
        .args(args)
        .output()
        .map_err(|e| e.to_string())?;
    if !output.status.success() {
        return Err(format!("git {:?} failed: {}", args, output.status));
    }
    Ok(output.stdout)
}

fn run() -> Result<(), String> {
    let tracked = git(&["ls-files", "-z"])?;
    let names = std::str::from_utf8(&tracked).map_err(|e| e.to_string())?;
    let mut bad: Vec<_> = names
        .split('\0')
        .filter(|s| !s.is_empty() && rejected(s))
        .collect();
    bad.sort_unstable();
    bad.dedup();
    if !bad.is_empty() {
        return Err(format!(
            "Private or unapproved tracked paths:\n{}",
            bad.join("\n")
        ));
    }
    let readme = String::from_utf8(git(&["show", ":README.md"])?).map_err(|e| e.to_string())?;
    let intro: String = readme.chars().take(700).collect::<String>().to_lowercase();
    if !intro.contains("quantiz") || !intro.contains("uncensor") {
        return Err("README must introduce quantization and uncensoring".into());
    }
    println!("Ojon public repository boundary: PASS (no new Python paths)");
    Ok(())
}

fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn path_boundary() {
        for name in [
            "research/report.md",
            "src/new.py",
            "src/tool.PYW",
            "assets/a.gguf",
            "src/.env.local",
            "src/.agents/private.txt",
            "docs/internal.md",
            "scripts/check_public_docs.py",
        ] {
            assert!(rejected(name), "{name}");
        }
        for name in [
            "README.md",
            "src/quant/ple.rs",
            "Cargo.lock",
            "scripts/comfy_gguf_smoke.py",
            ".env.example",
        ] {
            assert!(!rejected(name), "{name}");
        }
    }
}
