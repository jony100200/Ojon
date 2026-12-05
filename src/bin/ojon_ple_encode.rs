//! Bounded PQ25 encoding/qualification command. Raw payloads only.
use ojon_backend::quant::ple::{PleEncoder, PleGpuBackend, PleGpuVerification, MAX_GPU_BATCH_ROWS};
use std::{
    env,
    fs::{self, File, OpenOptions},
    io::{self, Read, Seek, SeekFrom, Write},
    path::Path,
    time::Instant,
};

const MAX_COMMAND_ROWS: usize = 8 * MAX_GPU_BATCH_ROWS;

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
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
    let offset: u64 = args[7].to_str().ok_or("invalid offset")?.parse()?;
    let head: usize = args[8].to_str().ok_or("invalid head")?.parse()?;
    let rows: usize = args[9].to_str().ok_or("invalid row count")?.parse()?;
    if head >= 16 || rows == 0 || rows > MAX_COMMAND_ROWS {
        return Err("invalid head or batch row count (1..262144)".into());
    }
    let output = Path::new(&args[10]);
    if output.exists() {
        return Err("output already exists".into());
    }
    let read_book = |path: &std::ffi::OsStr, size: usize| -> io::Result<Vec<u8>> {
        let file = File::open(path)?;
        let mut bytes = Vec::with_capacity(size);
        file.take((size + 1) as u64).read_to_end(&mut bytes)?;
        if bytes.len() != size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "book size mismatch",
            ));
        }
        Ok(bytes)
    };
    let base = read_book(&args[3], 197_128)?;
    let residual = read_book(&args[4], 65_552)?;
    let gram_bytes = read_book(&args[5], 16 * 128 * 128 * 4)?;
    let gram: Vec<f32> = gram_bytes
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().expect("fixed length")))
        .collect();
    let encoder = PleEncoder::from_books(&base, &residual, &gram)?;
    let mut file = File::open(&args[6])?;
    let bytes = rows * 88;
    if offset.checked_add(bytes as u64).ok_or("offset overflow")? > file.metadata()?.len() {
        return Err("source range out of bounds".into());
    }
    file.seek(SeekFrom::Start(offset))?;
    let mut payload = Vec::with_capacity(rows * 25);
    let mut total_checked = 0;
    let mut gpu_seconds = 0.0;
    let mut verification_seconds = 0.0;
    let tick = Instant::now();
    let mut remaining = rows;
    while remaining > 0 {
        let count = remaining.min(MAX_GPU_BATCH_ROWS);
        let mut raw = vec![0u8; count * 88];
        file.read_exact(&mut raw)?;
        if let Some(gpu) = gpu {
            let audit =
                encoder.encode_gpu_q5_rows(gpu, Path::new(&args[2]), head, &raw, verification)?;
            println!("GPU_AUDIT backend={backend} head={head} rows={} checked_rows={} mismatched_rows={} gpu_wall_s={:.6} verification_s={:.6}",audit.rows,audit.checked_rows,audit.mismatched_rows,audit.gpu_seconds,audit.cpu_seconds);
            total_checked += audit.checked_rows;
            gpu_seconds += audit.gpu_seconds;
            verification_seconds += audit.cpu_seconds;
            payload.extend(
                audit
                    .accepted_bytes
                    .ok_or("GPU parity failed; no output published")?,
            );
        } else {
            encoder.encode_q5_rows(head, count as u64, &mut &raw[..], &mut payload)?;
        }
        remaining -= count;
    }
    if gpu.is_some() {
        println!("GPU_BATCH_SUMMARY rows={rows} checked_rows={total_checked} gpu_wall_s={gpu_seconds:.6} verification_s={verification_seconds:.6}");
    } else {
        println!(
            "CPU_ENCODE head={head} rows={rows} seconds={:.6}",
            tick.elapsed().as_secs_f64()
        );
    }
    if payload.len() != rows * 25 {
        return Err("unexpected packed payload length".into());
    }
    // Atomic no-clobber publication via same-directory hard link.
    let mut tmp = output.as_os_str().to_os_string();
    tmp.push(".partial");
    let tmp = Path::new(&tmp);
    let mut file = OpenOptions::new().create_new(true).write(true).open(tmp)?;
    let write_result = (|| -> io::Result<()> {
        file.write_all(&payload)?;
        file.sync_all()
    })();
    drop(file);
    if let Err(e) = write_result {
        let _ = fs::remove_file(tmp);
        return Err(e.into());
    }
    match fs::read(tmp) {
        Ok(readback) if readback == payload => {}
        Ok(_) => {
            let _ = fs::remove_file(tmp);
            return Err("packed readback mismatch".into());
        }
        Err(e) => {
            let _ = fs::remove_file(tmp);
            return Err(e.into());
        }
    }
    if let Err(e) = fs::hard_link(tmp, output) {
        let _ = fs::remove_file(tmp);
        return Err(e.into());
    }
    fs::remove_file(tmp)?;
    if verification == PleGpuVerification::Exact {
        println!("ENCODE_VERIFIED backend={backend} bytes={}", payload.len());
    } else {
        println!(
            "ENCODE_EXPERIMENTAL_SAMPLED backend={backend} bytes={}",
            payload.len()
        );
    }
    println!(
        "ENCODE_WALL rows={rows} seconds={:.6}",
        start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("PLE_ENCODE_FAILED: {e}");
        std::process::exit(1);
    }
}
