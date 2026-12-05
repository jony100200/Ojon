//! Streaming conversion of the Qwen4 PLE tensor into the dense PQ25 I8 format.
//! Other tensors and metadata are preserved byte-for-byte.
use super::{invalid, PleShardTable};
use crate::gguf::{ggml_type_block_info, inspect_gguf, inspect_gguf_tensors, GgufTensor};
use sha2::{Digest, Sha256};
use std::{
    fs::{File, OpenOptions},
    io::{self, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};

const PLE_NAME: &str = "per_layer_token_embd.weight";
const HEADER_LIMIT: u64 = 64 * 1024 * 1024;

fn align(n: u64, a: u64) -> io::Result<u64> {
    n.checked_add((a - n % a) % a)
        .ok_or_else(|| invalid("alignment overflow"))
}
fn catalog(tensors: &[GgufTensor]) -> Vec<u8> {
    let mut v = Vec::new();
    for t in tensors {
        v.extend((t.name.len() as u64).to_le_bytes());
        v.extend(t.name.as_bytes());
        v.extend((t.shape.len() as u32).to_le_bytes());
        for n in &t.shape {
            v.extend(n.to_le_bytes());
        }
        v.extend(t.storage_type.to_le_bytes());
        v.extend(t.relative_offset.to_le_bytes());
    }
    v
}
fn bytes(t: &GgufTensor) -> io::Result<u64> {
    let (block, width) =
        ggml_type_block_info(t.storage_type).ok_or_else(|| invalid("unsupported tensor type"))?;
    if t.shape[0] % block != 0 || t.elements % block != 0 {
        return Err(invalid("unaligned tensor block"));
    }
    (t.elements / block)
        .checked_mul(width)
        .ok_or_else(|| invalid("tensor length overflow"))
}
fn exact_copy<R: Read, W: Write>(r: &mut R, w: &mut W, n: u64) -> io::Result<()> {
    if io::copy(&mut r.take(n), w)? != n {
        return Err(invalid("source truncated during copy"));
    }
    Ok(())
}

/// Build a new standalone GGUF, never overwriting an existing file.
/// Caller supplies the verified source hash and a complete shard table.
/// The output is published only after the entire file is written and inspected.
/// The target engine must explicitly support the PQ25 I8 trailer layout.
pub fn assemble_ple_gguf(
    source: &Path,
    output: &Path,
    expected_source_sha: &str,
    table: &PleShardTable,
) -> io::Result<u64> {
    if output.exists() || !table.is_complete() {
        return Err(invalid("existing output or incomplete PLE table"));
    }
    let s = inspect_gguf(source)?;
    if s.version != 3
        || s.big_endian
        || s.architecture.as_deref() != Some("qwen4exp")
        || s.split_count.unwrap_or(1) != 1
        || s.data_offset > HEADER_LIMIT
    {
        return Err(invalid("unsupported source GGUF"));
    }
    let mut ts = inspect_gguf_tensors(source)?;
    let pi = ts
        .iter()
        .position(|t| t.name == PLE_NAME)
        .ok_or_else(|| invalid("missing PLE tensor"))?;
    if ts.iter().filter(|t| t.name == PLE_NAME).count() != 1
        || ts[pi].storage_type != 6
        || ts[pi].shape.len() != 2
        || ts[pi].shape[0] != 128
    {
        return Err(invalid("unsupported PLE tensor"));
    }
    let allocated = ts[pi].shape[1];
    let new_rows = table.dense_rows(allocated)?;
    let a = u64::from(s.alignment);
    let old_start = ts[pi].relative_offset;
    let old_end = old_start
        .checked_add(align(bytes(&ts[pi])?, a)?)
        .ok_or_else(|| invalid("old end overflow"))?;
    let new_len = new_rows
        .checked_mul(25)
        .ok_or_else(|| invalid("new size overflow"))?;
    let new_end = old_start
        .checked_add(align(new_len, a)?)
        .ok_or_else(|| invalid("new end overflow"))?;
    let reduction = old_end
        .checked_sub(new_end)
        .ok_or_else(|| invalid("no space saving"))?;
    let mut order: Vec<_> = ts.iter().collect();
    order.sort_by_key(|t| t.relative_offset);
    let mut end = 0u64;
    for t in order {
        if t.relative_offset < end {
            return Err(invalid("overlapping tensor data"));
        }
        end = t
            .relative_offset
            .checked_add(align(bytes(t)?, a)?)
            .ok_or_else(|| invalid("tensor end overflow"))?;
    }
    if s.data_offset
        .checked_add(end)
        .ok_or_else(|| invalid("file end overflow"))?
        > s.file_bytes
    {
        return Err(invalid("truncated source data"));
    }
    let old_catalog = catalog(&ts);
    ts[pi].storage_type = 24;
    ts[pi].shape = vec![25, new_rows];
    ts[pi].elements = new_len;
    for (i, t) in ts.iter_mut().enumerate() {
        if i != pi && t.relative_offset >= old_end {
            t.relative_offset -= reduction;
        }
    }
    let new_catalog = catalog(&ts);
    if new_catalog.len() != old_catalog.len() {
        return Err(invalid("catalog length changed"));
    }
    let mut src = File::open(source)?;
    let mut header = vec![0; s.data_offset as usize];
    src.read_exact(&mut header)?;
    // Catalog is the last unpadded header region. Match exact descriptor bytes
    // and reject ambiguity rather than relying on model-specific offsets.
    let mut found = None;
    for pad in 0..a as usize {
        if let Some(start) = header.len().checked_sub(pad + old_catalog.len()) {
            if header[start..start + old_catalog.len()] == old_catalog
                && header[start + old_catalog.len()..].iter().all(|&x| x == 0)
            {
                if found.replace(start).is_some() {
                    return Err(invalid("ambiguous tensor catalog"));
                }
            }
        }
    }
    let start = found.ok_or_else(|| invalid("source tensor catalog mismatch"))?;
    // Verify source contents before creating the destination.
    src.seek(SeekFrom::Start(0))?;
    let mut digest = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = src.read(&mut buf)?;
        if n == 0 {
            break;
        }
        digest.update(&buf[..n]);
    }
    if format!("{:x}", digest.finalize()) != expected_source_sha {
        return Err(invalid("source checksum mismatch"));
    }
    header[start..start + new_catalog.len()].copy_from_slice(&new_catalog);
    let partial = output.with_extension("gguf.partial");
    let mut w = BufWriter::with_capacity(
        1024 * 1024,
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&partial)?,
    );
    w.write_all(&header)?;
    src.seek(SeekFrom::Start(s.data_offset))?;
    exact_copy(&mut src, &mut w, old_start)?;
    if table.write_dense(allocated, &mut w)? != new_len {
        return Err(invalid("packed tensor length mismatch"));
    }
    buf.fill(0);
    w.write_all(&buf[..(align(new_len, a)? - new_len) as usize])?;
    src.seek(SeekFrom::Start(s.data_offset + old_end))?;
    exact_copy(&mut src, &mut w, s.file_bytes - s.data_offset - old_end)?;
    w.flush()?;
    w.get_ref().sync_all()?;
    drop(w);
    let result = inspect_gguf(&partial)?;
    let actual = inspect_gguf_tensors(&partial)?;
    if result.file_bytes != s.file_bytes - reduction
        || result.data_offset != s.data_offset
        || actual.len() != ts.len()
        || actual.iter().zip(&ts).any(|(x, y)| {
            x.name != y.name
                || x.shape != y.shape
                || x.storage_type != y.storage_type
                || x.relative_offset != y.relative_offset
        })
    {
        return Err(invalid("assembled GGUF catalog verification failed"));
    }
    // Hard link publishes without overwriting even if another process created
    // the destination while the copy ran. Both paths are on the same filesystem.
    std::fs::hard_link(&partial, output)?;
    std::fs::remove_file(&partial)?;
    Ok(result.file_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::ple::shards::tests::{fixture, Temp};
    #[test]
    fn real_container_assembly_preserves_neighbors() {
        let t = Temp::new();
        let (base, res) = fixture(&t.0, 16);
        let table = PleShardTable::open_complete(&t.0, [1; 16], &base, &res).unwrap();
        // Oversized padding in the synthetic Q5 tensor makes the appended
        // dictionaries a net size saving even though only 16 rows are logical.
        let allocated = 8192u64;
        let old = allocated * 88;
        let mut header = b"GGUF".to_vec();
        header.extend(3u32.to_le_bytes());
        header.extend(3u64.to_le_bytes());
        header.extend(1u64.to_le_bytes());
        fn string(v: &mut Vec<u8>, s: &str) {
            v.extend((s.len() as u64).to_le_bytes());
            v.extend(s.as_bytes());
        }
        string(&mut header, "general.architecture");
        header.extend(8u32.to_le_bytes());
        string(&mut header, "qwen4exp");
        let tensors = vec![
            GgufTensor {
                name: "first".into(),
                elements: 8,
                shape: vec![8],
                storage_type: 0,
                relative_offset: 0,
            },
            GgufTensor {
                name: PLE_NAME.into(),
                elements: 128 * allocated,
                shape: vec![128, allocated],
                storage_type: 6,
                relative_offset: 32,
            },
            GgufTensor {
                name: "last".into(),
                elements: 8,
                shape: vec![8],
                storage_type: 0,
                relative_offset: 32 + old,
            },
        ];
        header.extend(catalog(&tensors));
        header.resize(align(header.len() as u64, 32).unwrap() as usize, 0);
        let at = header.len();
        header.extend([0x15; 32]);
        header.resize(header.len() + old as usize, 0x42);
        header.extend([0xa7; 32]);
        let source = t.0.join("source.gguf");
        let output = t.0.join("output.gguf");
        std::fs::write(&source, &header).unwrap();
        let hash = format!("{:x}", Sha256::digest(&header));
        assert!(assemble_ple_gguf(&source, &output, &"0".repeat(64), &table).is_err());
        assert!(!output.exists());
        let n = assemble_ple_gguf(&source, &output, &hash, &table).unwrap();
        let result = std::fs::read(&output).unwrap();
        assert_eq!(n, result.len() as u64);
        let ts = inspect_gguf_tensors(&output).unwrap();
        assert_eq!(ts[1].storage_type, 24);
        assert_eq!(ts[1].shape, vec![25, allocated + 10508]);
        assert_eq!(&result[at..at + 32], &[0x15; 32]);
        assert_eq!(
            &result[at + 32 + allocated as usize * 25..at + 40 + allocated as usize * 25],
            b"KSPQ2301"
        );
        assert_eq!(&result[at + ts[2].relative_offset as usize..], &[0xa7; 32]);
        assert_eq!(std::fs::read(&source).unwrap(), header);
        assert!(assemble_ple_gguf(&source, &output, &hash, &table).is_err());
    }
}
