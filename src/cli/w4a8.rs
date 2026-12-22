//! Plan, audit, calibrate and convert floating-point or native INT8 safetensors.

use crate::cli::common::{invalid, next_argument};
use ojon_backend::quant::w4a8::convert::{
    adaptive, audit_precision, describe_plan_with_refinement, run_with_calibration_cancellable,
    run_with_options_cancellable, Calibration,
};
use ojon_backend::quant::w4a8::ldlq::{
    allocate_fitq_precision, compare_checkpoint_gptaq, AllocationBudget, UntracedPolicy,
};
use ojon_backend::quant::w4a8::output_calibration::read_trace;
use ojon_backend::quant::w4a8::{
    h3_default_layers, wan_default_layers, Bits, PrecisionMap, Request,
};
use std::ffi::OsString;
use std::io;
use std::path::PathBuf;

const HELP: &str = "w4a8-plan|w4a8-run <source.safetensors> <output.safetensors> [--bits 4|6] [--profile h3|wan] [--layers glob,glob] [--threads N] [--precision-map FILE.json] [--trace FILE.json] [--clean-trace FILE.json] [--damp F] [--gptaq-alpha F] [--gptaq-max-rel-shift F] [--allow-trace-source-mismatch] [--refine-grid] [--resume] [--confirm]";

pub fn handle(cmd: &str, mut args: impl Iterator<Item = OsString>) -> io::Result<bool> {
    if cmd == "w4a8-ldlq-compare" {
        let source = PathBuf::from(next_argument(&mut args, "source safetensors")?);
        let trace_path = PathBuf::from(next_argument(&mut args, "activation trace JSON")?);
        let mut bits = Bits::Four;
        let mut damp = 0.01f64;
        let mut max_rows = 256usize;
        let mut clean_trace_path: Option<PathBuf> = None;
        let mut gptaq_alpha = 1.0f64;
        let mut gptaq_max_rel_shift: Option<f64> = None;
        let mut strict_hash = true;
        while let Some(arg) = args.next() {
            match arg.to_string_lossy().as_ref() {
                "--bits" => {
                    bits = match text(&mut args, "bits (4|6)")?.as_str() {
                        "4" => Bits::Four,
                        "6" => Bits::Six,
                        _ => return Err(invalid("expected --bits 4 or 6")),
                    };
                }
                "--damp" => {
                    damp = text(&mut args, "damp")?
                        .parse()
                        .map_err(|_| invalid("invalid --damp float"))?;
                }
                "--max-rows" => {
                    max_rows = text(&mut args, "max rows")?
                        .parse()
                        .map_err(|_| invalid("invalid --max-rows integer"))?;
                }
                "--clean-trace" => {
                    clean_trace_path = Some(PathBuf::from(next_argument(&mut args, "clean trace JSON")?));
                }
                "--gptaq-alpha" => {
                    gptaq_alpha = text(&mut args, "gptaq alpha")?
                        .parse()
                        .map_err(|_| invalid("invalid --gptaq-alpha float"))?;
                }
                "--gptaq-max-rel-shift" => {
                    gptaq_max_rel_shift = Some(
                        text(&mut args, "gptaq max rel shift")?
                            .parse()
                            .map_err(|_| invalid("invalid --gptaq-max-rel-shift float"))?,
                    );
                }
                "--allow-trace-source-mismatch" => strict_hash = false,
                other => return Err(invalid(format!("unexpected option `{other}`"))),
            }
        }
        let trace = read_trace(&trace_path)?;
        let clean_trace = clean_trace_path.as_deref().map(read_trace).transpose()?;
        let report = compare_checkpoint_gptaq(
            &source,
            &trace,
            clean_trace.as_ref(),
            bits,
            damp,
            gptaq_alpha,
            gptaq_max_rel_shift,
            max_rows,
            strict_hash,
        )?;
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(true);
    }
    if cmd == "w4a8-fitq-allocate" {
        let source = PathBuf::from(next_argument(&mut args, "source safetensors")?);
        let trace_path = PathBuf::from(next_argument(&mut args, "activation trace JSON")?);
        let mut out_map: Option<PathBuf> = None;
        let mut clean_trace_path: Option<PathBuf> = None;
        let mut profile = String::from("h3");
        let mut explicit_layers: Option<Vec<String>> = None;
        let mut target_bpw: Option<f64> = None;
        let mut target_bytes: Option<u64> = None;
        let mut max_l2: Option<f64> = None;
        let mut untraced = UntracedPolicy::Source;
        let mut damp = 0.01f64;
        let mut gptaq_alpha = 1.0f64;
        let mut gptaq_max_rel_shift: Option<f64> = None;
        let mut max_rows = 256usize;
        let mut threads = default_threads();
        let mut strict_hash = true;
        while let Some(arg) = args.next() {
            match arg.to_string_lossy().as_ref() {
                "--out-map" => {
                    out_map = Some(PathBuf::from(next_argument(&mut args, "output precision map JSON")?));
                }
                "--clean-trace" => {
                    clean_trace_path = Some(PathBuf::from(next_argument(&mut args, "clean trace JSON")?));
                }
                "--profile" => profile = text(&mut args, "h3 or wan")?,
                "--layers" => {
                    explicit_layers = Some(
                        text(&mut args, "comma-separated layer globs")?
                            .split(',')
                            .map(|s| s.trim().to_owned())
                            .collect(),
                    );
                }
                "--target-bpw" => {
                    target_bpw = Some(
                        text(&mut args, "target bpw")?
                            .parse()
                            .map_err(|_| invalid("invalid --target-bpw float"))?,
                    );
                }
                "--target-bytes" => {
                    target_bytes = Some(
                        text(&mut args, "target bytes")?
                            .parse()
                            .map_err(|_| invalid("invalid --target-bytes integer"))?,
                    );
                }
                "--max-l2" => {
                    max_l2 = Some(
                        text(&mut args, "max relative L2")?
                            .parse()
                            .map_err(|_| invalid("invalid --max-l2 float"))?,
                    );
                }
                "--untraced" => {
                    untraced = match text(&mut args, "source|w4|w6")?.as_str() {
                        "source" => UntracedPolicy::Source,
                        "w4" | "w4a8" => UntracedPolicy::W4a8,
                        "w6" | "w6a8" => UntracedPolicy::W6a8,
                        other => return Err(invalid(format!("--untraced must be source|w4|w6, got {other}"))),
                    };
                }
                "--damp" => {
                    damp = text(&mut args, "damp")?
                        .parse()
                        .map_err(|_| invalid("invalid --damp float"))?;
                }
                "--gptaq-alpha" => {
                    gptaq_alpha = text(&mut args, "gptaq alpha")?
                        .parse()
                        .map_err(|_| invalid("invalid --gptaq-alpha float"))?;
                }
                "--gptaq-max-rel-shift" => {
                    gptaq_max_rel_shift = Some(
                        text(&mut args, "gptaq max rel shift")?
                            .parse()
                            .map_err(|_| invalid("invalid --gptaq-max-rel-shift float"))?,
                    );
                }
                "--max-rows" => {
                    max_rows = text(&mut args, "max rows")?
                        .parse()
                        .map_err(|_| invalid("invalid --max-rows integer"))?;
                }
                "--threads" => {
                    threads = text(&mut args, "thread count")?
                        .parse()
                        .map_err(|_| invalid("invalid --threads integer"))?;
                }
                "--allow-trace-source-mismatch" => strict_hash = false,
                other => return Err(invalid(format!("unexpected option `{other}`"))),
            }
        }
        let budget = match (target_bpw, target_bytes, max_l2) {
            (Some(b), None, None) => AllocationBudget::TargetBpw(b),
            (None, Some(b), None) => AllocationBudget::TargetBytes(b),
            (None, None, Some(l)) => AllocationBudget::MaxRelL2(l),
            (None, None, None) => AllocationBudget::TargetBpw(5.0),
            _ => return Err(invalid("specify at most one of --target-bpw, --target-bytes, or --max-l2")),
        };
        let layers = explicit_layers.unwrap_or(match profile.as_str() {
            "h3" => h3_default_layers(),
            "wan" => wan_default_layers(),
            other => return Err(invalid(format!("--profile must be h3 or wan, got {other}"))),
        });
        let trace = read_trace(&trace_path)?;
        let clean_trace = clean_trace_path.as_deref().map(read_trace).transpose()?;
        let (pmap, report) = allocate_fitq_precision(
            &source,
            &layers,
            &trace,
            clean_trace.as_ref(),
            budget,
            untraced,
            damp,
            gptaq_alpha,
            gptaq_max_rel_shift,
            max_rows,
            threads,
            strict_hash,
        )?;
        if let Some(p) = out_map {
            let bytes = serde_json::to_vec_pretty(&pmap)?;
            std::fs::write(&p, bytes)?;
        }
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(true);
    }
    if cmd == "nested-int8-probe" {
        let path = PathBuf::from(next_argument(&mut args, "INT8 safetensors")?);
        let tensor = text(&mut args, "tensor name")?;
        let mut rows = 64usize;
        if let Some(opt) = args.next() {
            if opt != "--rows" {
                return Err(invalid("expected --rows N"));
            }
            rows = text(&mut args, "sample rows")?
                .parse()
                .map_err(|_| invalid("invalid row count"))?;
        }
        if args.next().is_some() {
            return Err(invalid("unexpected nested probe arguments"));
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&ojon_backend::quant::w4a8::nested_int8::probe(
                &path, &tensor, rows
            )?)?
        );
        return Ok(true);
    }
    if cmd == "video-delta-probe" {
        use std::io::Read;
        let path = PathBuf::from(next_argument(&mut args, "activation probe JSON")?);
        if args.next().is_some() {
            return Err(invalid("video-delta-probe expects one JSON path"));
        }
        let f = std::fs::File::open(path)?;
        let limit = 16 * 1024 * 1024;
        let mut raw = Vec::new();
        f.take(limit + 1).read_to_end(&mut raw)?;
        if raw.len() as u64 > limit {
            return Err(invalid("activation JSON exceeds 16 MiB"));
        }
        let p: ojon_backend::quant::video_delta::Probe = serde_json::from_slice(&raw)?;
        println!(
            "{}",
            serde_json::to_string_pretty(&ojon_backend::quant::video_delta::probe(&p)?)?
        );
        return Ok(true);
    }
    if cmd == "checkpoint-compat" {
        let a = PathBuf::from(next_argument(&mut args, "left checkpoint")?);
        let b = PathBuf::from(next_argument(&mut args, "right checkpoint")?);
        if args.next().is_some() {
            return Err(invalid(
                "checkpoint-compat expects exactly two safetensors paths",
            ));
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&ojon_backend::quant::w4a8::compatibility::audit(
                &a, &b
            )?)?
        );
        return Ok(true);
    }
    if cmd != "w4a8-plan"
        && cmd != "w4a8-run"
        && cmd != "w4a8-audit"
        && cmd != "w4a8-calibrate"
        && cmd != "w4a8-adaptive"
    {
        return Ok(false);
    }
    let source = PathBuf::from(next_argument(&mut args, "source safetensors")?);
    let trace_path = if cmd == "w4a8-calibrate" {
        Some(PathBuf::from(next_argument(
            &mut args,
            "activation trace JSON",
        )?))
    } else {
        None
    };
    let output = if cmd == "w4a8-audit" || cmd == "w4a8-calibrate" {
        PathBuf::new()
    } else {
        PathBuf::from(next_argument(&mut args, "output safetensors")?)
    };
    let mut req = Request {
        source,
        output,
        bits: Bits::Four,
        layers: h3_default_layers(),
        threads: default_threads(),
    };
    let mut confirm = false;
    let mut refine = false;
    let mut resume = false;
    let mut max_l2: Option<f64> = None;
    let mut profile = String::from("h3");
    let mut explicit_layers = None;
    let mut policy = PrecisionMap::new();
    let mut trace_file: Option<PathBuf> = None;
    let mut clean_trace_file: Option<PathBuf> = None;
    let mut damp = 0.01f64;
    let mut gptaq_alpha = 1.0f64;
    let mut gptaq_max_rel_shift: Option<f64> = None;
    let mut strict_hash = true;
    while let Some(opt) = args.next() {
        match opt.to_str() {
            Some("--bits") => {
                req.bits = match text(&mut args, "4 or 6")?.as_str() {
                    "4" => Bits::Four,
                    "6" => Bits::Six,
                    other => return Err(invalid(format!("--bits must be 4 or 6, got {other}"))),
                }
            }
            Some("--profile") => profile = text(&mut args, "h3 or wan")?,
            Some("--layers") => {
                explicit_layers = Some(
                    text(&mut args, "comma-separated layer globs")?
                        .split(',')
                        .map(|s| s.trim().to_owned())
                        .collect(),
                )
            }
            Some("--threads") => {
                req.threads = text(&mut args, "thread count")?
                    .parse()
                    .map_err(|_| invalid("--threads must be a number"))?
            }
            Some("--precision-map") => {
                let path = PathBuf::from(next_argument(&mut args, "precision map JSON")?);
                if std::fs::metadata(&path)?.len() > 4 * 1024 * 1024 {
                    return Err(invalid("precision map exceeds 4 MiB"));
                }
                policy = serde_json::from_slice(&std::fs::read(path)?)?;
            }
            Some("--trace") => {
                trace_file = Some(PathBuf::from(next_argument(&mut args, "activation trace JSON")?));
            }
            Some("--clean-trace") => {
                clean_trace_file = Some(PathBuf::from(next_argument(&mut args, "clean trace JSON")?));
            }
            Some("--damp") => {
                damp = text(&mut args, "damp")?
                    .parse()
                    .map_err(|_| invalid("invalid --damp float"))?;
            }
            Some("--gptaq-alpha") => {
                gptaq_alpha = text(&mut args, "gptaq alpha")?
                    .parse()
                    .map_err(|_| invalid("invalid --gptaq-alpha float"))?;
            }
            Some("--gptaq-max-rel-shift") => {
                gptaq_max_rel_shift = Some(
                    text(&mut args, "gptaq max rel shift")?
                        .parse()
                        .map_err(|_| invalid("invalid --gptaq-max-rel-shift float"))?,
                );
            }
            Some("--allow-trace-source-mismatch") => strict_hash = false,
            Some("--max-l2") => {
                max_l2 = Some(
                    text(&mut args, "weight relative L2 limit")?
                        .parse()
                        .map_err(|_| invalid("invalid --max-l2"))?,
                )
            }
            Some("--refine-grid") => refine = true,
            Some("--resume") => resume = true,
            Some("--confirm") => confirm = true,
            _ => {
                return Err(invalid(format!(
                    "unknown option {}; usage: {HELP}",
                    opt.to_string_lossy()
                )))
            }
        }
    }
    let defaults = match profile.as_str() {
        "h3" => h3_default_layers(),
        "wan" => wan_default_layers(),
        other => return Err(invalid(format!("--profile must be h3 or wan, got {other}"))),
    };
    req.layers = explicit_layers.unwrap_or(defaults);
    if cmd == "w4a8-calibrate" {
        if confirm || !policy.is_empty() || req.bits != Bits::Four {
            return Err(invalid("calibration compares both precisions; omit --confirm, --precision-map and --bits 6"));
        }
        let threshold = max_l2.ok_or_else(|| invalid("calibration requires explicit --max-l2"))?;
        use ojon_backend::quant::w4a8::output_calibration::{calibrate, read_trace};
        let trace = read_trace(&trace_path.unwrap())?;
        println!(
            "{}",
            serde_json::to_string_pretty(&calibrate(
                &req,
                &trace,
                threshold,
                refine,
                |m| eprintln!("{m}")
            )?)?
        );
        return Ok(true);
    }
    if cmd == "w4a8-audit" {
        if confirm || !policy.is_empty() || req.bits != Bits::Four {
            return Err(invalid(
                "audit compares both precisions; omit --confirm, --precision-map and --bits 6",
            ));
        }
        let threshold = max_l2.ok_or_else(|| invalid("audit requires explicit --max-l2"))?;
        println!(
            "{}",
            serde_json::to_string_pretty(&audit_precision(
                &req,
                threshold,
                refine,
                |m| eprintln!("{m}")
            )?)?
        );
        return Ok(true);
    }
    if cmd == "w4a8-adaptive" {
        if !policy.is_empty() || resume || req.bits != Bits::Four {
            return Err(invalid(
                "adaptive chooses precision itself; omit --precision-map, --resume and --bits 6",
            ));
        }
        let threshold = max_l2.ok_or_else(|| invalid("adaptive requires explicit --max-l2"))?;
        println!(
            "{}",
            serde_json::to_string_pretty(&adaptive(
                &req,
                threshold,
                refine,
                confirm,
                |m| eprintln!("{m}")
            )?)?
        );
        return Ok(true);
    }
    if max_l2.is_some() {
        return Err(invalid(
            "--max-l2 only applies to w4a8-audit, w4a8-calibrate or w4a8-adaptive",
        ));
    }
    if cmd == "w4a8-plan" {
        println!(
            "{}",
            serde_json::to_string_pretty(&describe_plan_with_refinement(&req, &policy, refine)?)?
        );
        return Ok(true);
    }
    if !confirm {
        return Err(invalid(
            "w4a8-run writes a new checkpoint and requires --confirm",
        ));
    }
    let receipt = if let Some(tp) = trace_file {
        let trace = read_trace(&tp)?;
        let clean = clean_trace_file.as_deref().map(read_trace).transpose()?;
        let cal = Calibration {
            trace: &trace,
            clean_trace: clean.as_ref(),
            damp,
            gptaq_alpha,
            gptaq_max_rel_shift,
            strict_hash,
        };
        run_with_calibration_cancellable(&req, &policy, refine, resume, &cal, |m| eprintln!("{m}"), || false)?
    } else {
        run_with_options_cancellable(
            &req,
            &policy,
            refine,
            resume,
            |m| eprintln!("{m}"),
            || false,
        )?
    };
    println!("{}", serde_json::to_string_pretty(&receipt)?);
    Ok(true)
}

fn text(args: &mut impl Iterator<Item = OsString>, what: &str) -> io::Result<String> {
    next_argument(args, what)?
        .into_string()
        .map_err(|_| invalid(format!("{what} must be UTF-8")))
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().saturating_sub(2).max(1))
        .unwrap_or(4)
}
