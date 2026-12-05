//! Native command-line entry point for verified PLE GGUF assembly.
use ojon_backend::{
    gguf::{ggml_type_block_info, inspect_gguf, inspect_gguf_tensors},
    quant::ple::{assemble_ple_gguf, PleShardTable},
};
use std::{env, io, path::Path, process::ExitCode};

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg)
}

fn run() -> io::Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() == 3 && args[1] == "inspect" {
        let path = Path::new(&args[2]);
        let s = inspect_gguf(path)?;
        let ts = inspect_gguf_tensors(path)?;
        for t in &ts {
            let (block, width) = ggml_type_block_info(t.storage_type)
                .ok_or_else(|| invalid("unsupported storage type"))?;
            if t.shape[0] % block != 0
                || t.elements
                    .checked_div(block)
                    .and_then(|n| n.checked_mul(width))
                    .is_none()
            {
                return Err(invalid("invalid tensor block size"));
            }
        }
        let t = ts
            .iter()
            .find(|t| t.name == "per_layer_token_embd.weight")
            .ok_or_else(|| invalid("missing PLE tensor"))?;
        println!("PLE_INSPECT architecture={:?} version={} source_bytes={} data_offset={} alignment={} tensors={} ple_shape={:?} ple_type={} ple_absolute_offset={}",s.architecture,s.version,s.file_bytes,s.data_offset,s.alignment,ts.len(),t.shape,t.storage_type,s.data_offset.checked_add(t.relative_offset).ok_or_else(||invalid("offset overflow"))?);
        return Ok(());
    }
    if args.len() != 9 || args[1] != "assemble" {
        return Err(invalid("usage: ojon_ple_pack inspect SOURCE | assemble SOURCE OUTPUT SHARDS HEAD_SIZES_CSV BASE_SHA RESIDUAL_SHA SOURCE_SHA"));
    }
    let sizes: Vec<u64> = args[5]
        .split(',')
        .map(|v| v.parse::<u64>().map_err(|_| invalid("invalid head size")))
        .collect::<io::Result<_>>()?;
    let sizes: [u64; 16] = sizes
        .try_into()
        .map_err(|_| invalid("expected 16 head sizes"))?;
    let table = PleShardTable::open_complete(Path::new(&args[4]), sizes, &args[6], &args[7])?;
    println!("PLE_COMPLETE_TABLE verified_rows={}", table.verified_rows());
    let n = assemble_ple_gguf(Path::new(&args[2]), Path::new(&args[3]), &args[8], &table)?;
    println!("PLE_GGUF_ASSEMBLED bytes={n}");
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("PLE pack: {e}");
            ExitCode::FAILURE
        }
    }
}
