//! Bounded PQ25 encoding/qualification command. Raw payloads only.
use ojon_backend::quant::ple::{
    encode_ple_range, load_ple_encoder, PleEncodeJob, PleGpuBackend, PleGpuVerification,
};
use std::{env, path::{Path, PathBuf}};

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = env::args_os().collect();
    if args.len() != 11 && args.len() != 13 {
        return Err("usage: ojon_ple_encode cpu|cuda|intel WORKER_OR_DASH BASE_BOOK RESIDUAL_BOOK GRAM_F32 SOURCE SOURCE_BYTE_OFFSET HEAD ROWS OUTPUT_RAW [--experimental-sample-stride N]".into());
    }
    let backend = args[1].to_str().ok_or("invalid backend")?;
    let gpu = match backend {
        "cpu" if args[2] == "-" => None,
        "cuda" => Some(PleGpuBackend::Cuda),
        "intel" => Some(PleGpuBackend::Intel),
        _ => return Err("choose cpu, cuda or intel; cpu requires worker '-'".into()),
    };
    let verification = if args.len() == 13 {
        if gpu.is_none() || args[11] != "--experimental-sample-stride" {
            return Err("sampling is an explicit GPU-only experimental option".into());
        }
        PleGpuVerification::Sampled {
            stride: args[12].to_str().ok_or("invalid stride")?.parse()?,
        }
    } else {
        PleGpuVerification::Exact
    };
    let job = PleEncodeJob {
        gpu: gpu.map(|g| (g, PathBuf::from(&args[2]))),
        verification,
        source: PathBuf::from(&args[6]),
        offset: args[7].to_str().ok_or("invalid offset")?.parse()?,
        head: args[8].to_str().ok_or("invalid head")?.parse()?,
        rows: args[9].to_str().ok_or("invalid row count")?.parse()?,
        output: PathBuf::from(&args[10]),
    };
    job.validate()?;
    let encoder = load_ple_encoder(Path::new(&args[3]), Path::new(&args[4]), Path::new(&args[5]))?;
    encode_ple_range(&encoder, &job, |line| {
        if !line.starts_with("PQ25 rows encoded") {
            println!("{line}");
        }
    }, || false)?;
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("PLE_ENCODE_FAILED: {e}");
        std::process::exit(1);
    }
}
