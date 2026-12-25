//! MoE expert pruning by measured usage: keep the same N most-used experts in every layer.
//! Each expert is one contiguous slab along the last dimension of `*_exps` tensors (and one row of the router
//! `ffn_gate_inp` / bias `exp_probs_b`), so pruning copies the kept slabs; every other tensor and all metadata
//! are copied byte-for-byte except `<arch>.expert_count`. Output is written to `.partial`, checked, then renamed.
use crate::gguf::{ggml_type_block_info, inspect_gguf, inspect_gguf_metadata, inspect_gguf_tensors, GgufTensor};
use std::{
    fs::{File, OpenOptions},
    io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};

fn invalid(m: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.to_string())
}

/// Per-layer expert use counts from a Twarok `LLAMA_MOE_TRACE` file ("<layer> <n> <id>...").
pub fn count_trace(path: &Path, n_layer: usize, n_expert: usize) -> io::Result<Vec<Vec<u64>>> {
    let mut c = vec![vec![0u64; n_expert]; n_layer];
    for line in BufReader::new(File::open(path)?).lines() {
        let line = line?;
        let mut it = line.split_ascii_whitespace().map(str::parse::<usize>);
        let (Some(Ok(l)), Some(Ok(_))) = (it.next(), it.next()) else { continue };
        for id in it.flatten() {
            if l < n_layer && id < n_expert { c[l][id] += 1; }
        }
    }
    Ok(c)
}

/// The `keep` most-used experts of each layer, ascending ids (ties: lower id first).
pub fn keep_sets(counts: &[Vec<u64>], keep: usize) -> Vec<Vec<usize>> {
    counts.iter().map(|row| {
        let mut ids: Vec<usize> = (0..row.len()).collect();
        ids.sort_by(|&a, &b| row[b].cmp(&row[a]).then(a.cmp(&b)));
        let mut k = ids[..keep.min(ids.len())].to_vec();
        k.sort_unstable();
        k
    }).collect()
}

fn layer_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}
fn is_expert_tensor(name: &str) -> bool {
    name.ends_with("_exps.weight") || name.ends_with(".ffn_gate_inp.weight") || name.ends_with(".exp_probs_b.bias")
}
fn bytes(t: &GgufTensor) -> io::Result<u64> {
    let (block, width) = ggml_type_block_info(t.storage_type).ok_or_else(|| invalid("unsupported tensor type"))?;
    Ok(t.elements / block * width)
}
fn align(n: u64, a: u64) -> u64 { n.div_ceil(a) * a }
fn catalog(ts: &[GgufTensor]) -> Vec<u8> {
    let mut v = Vec::new();
    for t in ts {
        v.extend((t.name.len() as u64).to_le_bytes());
        v.extend(t.name.as_bytes());
        v.extend((t.shape.len() as u32).to_le_bytes());
        for n in &t.shape { v.extend(n.to_le_bytes()); }
        v.extend(t.storage_type.to_le_bytes());
        v.extend(t.relative_offset.to_le_bytes());
    }
    v
}
fn find_unique(hay: &[u8], needle: &[u8]) -> io::Result<usize> {
    let mut hits = hay.windows(needle.len()).enumerate().filter(|(_, w)| *w == needle).map(|(i, _)| i);
    match (hits.next(), hits.next()) { (Some(i), None) => Ok(i), _ => Err(invalid("header pattern missing or ambiguous")) }
}

/// Write a pruned copy of `source` keeping `keep[layer]` experts per layer (same count in every layer).
pub fn prune(source: &Path, output: &Path, keep: &[Vec<usize>]) -> io::Result<u64> {
    if output.exists() { return Err(invalid("output exists")); }
    let s = inspect_gguf(source)?;
    if s.version != 3 || s.big_endian || s.split_count.unwrap_or(1) != 1 { return Err(invalid("needs a single-file little-endian GGUF v3")); }
    let arch = s.architecture.clone().ok_or_else(|| invalid("no architecture"))?;
    let key = format!("{arch}.expert_count");
    let meta = inspect_gguf_metadata(source)?;
    let n_exp = meta.int(&key).ok_or_else(|| invalid("no expert_count"))? as u64;
    let used = meta.int(&format!("{arch}.expert_used_count")).unwrap_or(1) as usize;
    let k = keep.first().map_or(0, Vec::len);
    if k < used || k as u64 >= n_exp || keep.iter().any(|v| v.len() != k || v.iter().any(|&e| e as u64 >= n_exp) || v.windows(2).any(|w| w[0] >= w[1])) {
        return Err(invalid("keep sets must be ascending, the same size per layer, >= expert_used_count and < expert_count"));
    }
    let old = inspect_gguf_tensors(source)?;
    let a = u64::from(s.alignment);
    // new descriptors: expert tensors lose (n_exp - k) slabs on the last dim; offsets repacked in data order
    let mut order: Vec<usize> = (0..old.len()).collect();
    order.sort_by_key(|&i| old[i].relative_offset);
    let mut new = old.clone();
    let mut off = 0u64;
    for &i in &order {
        let t = &mut new[i];
        if is_expert_tensor(&t.name) {
            let l = layer_of(&t.name).ok_or_else(|| invalid("expert tensor without layer"))?;
            if l >= keep.len() || *t.shape.last().unwrap() != n_exp { return Err(invalid("unexpected expert tensor shape")); }
            *t.shape.last_mut().unwrap() = k as u64;
            t.elements = t.elements / n_exp * k as u64;
        }
        t.relative_offset = off;
        off += align(bytes(t)?, a);
    }
    // header: same bytes, new catalog (same length) and the new expert_count value
    let mut src = File::open(source)?;
    let mut header = vec![0u8; s.data_offset as usize];
    src.read_exact(&mut header)?;
    let (oc, nc) = (catalog(&old), catalog(&new));
    if oc.len() != nc.len() { return Err(invalid("catalog size changed")); }
    let at = find_unique(&header, &oc)?;
    header[at..at + nc.len()].copy_from_slice(&nc);
    let mut kv = (key.len() as u64).to_le_bytes().to_vec();
    kv.extend(key.as_bytes());
    let kt = find_unique(&header, &kv)? + kv.len();
    let vt = u32::from_le_bytes(header[kt..kt + 4].try_into().unwrap());
    match vt {
        4 | 5 => header[kt + 4..kt + 8].copy_from_slice(&(k as u32).to_le_bytes()),
        10 | 11 => header[kt + 4..kt + 12].copy_from_slice(&(k as u64).to_le_bytes()),
        _ => return Err(invalid("expert_count has an unexpected type")),
    }
    // data
    let partial = output.with_extension("gguf.partial");
    let mut w = BufWriter::with_capacity(8 << 20, OpenOptions::new().write(true).create_new(true).open(&partial)?);
    w.write_all(&header)?;
    let mut buf = vec![0u8; 8 << 20];
    let zero = vec![0u8; a as usize];
    for &i in &order {
        let (o, n) = (&old[i], &new[i]);
        let base = s.data_offset + o.relative_offset;
        let total = bytes(o)?;
        let runs: Vec<(u64, u64)> = if is_expert_tensor(&o.name) {
            let slab = total / n_exp;
            keep[layer_of(&o.name).unwrap()].iter().map(|&e| (base + e as u64 * slab, slab)).collect()
        } else {
            vec![(base, total)]
        };
        let mut written = 0u64;
        for (pos, len) in runs {
            src.seek(SeekFrom::Start(pos))?;
            let mut left = len;
            while left > 0 {
                let m = left.min(buf.len() as u64) as usize;
                src.read_exact(&mut buf[..m])?;
                w.write_all(&buf[..m])?;
                left -= m as u64;
            }
            written += len;
        }
        if written != bytes(n)? { return Err(invalid("tensor length mismatch")); }
        w.write_all(&zero[..(align(written, a) - written) as usize])?;
    }
    w.flush()?;
    w.get_ref().sync_all()?;
    drop(w);
    let check = inspect_gguf_tensors(&partial)?;
    let m2 = inspect_gguf_metadata(&partial)?;
    if check.len() != new.len() || check.iter().zip(&new).any(|(x, y)| x.name != y.name || x.shape != y.shape || x.relative_offset != y.relative_offset)
        || m2.int(&key) != Some(k as i64) {
        return Err(invalid("written GGUF failed verification"));
    }
    std::fs::rename(&partial, output)?;
    Ok(inspect_gguf(output)?.file_bytes)
}

/// Shares of routing mass kept per layer (for the receipt).
pub fn kept_share(counts: &[Vec<u64>], keep: &[Vec<usize>]) -> Vec<f64> {
    counts.iter().zip(keep).map(|(c, k)| {
        let t: u64 = c.iter().sum();
        if t == 0 { 0.0 } else { k.iter().map(|&e| c[e]).sum::<u64>() as f64 / t as f64 }
    }).collect()
}

