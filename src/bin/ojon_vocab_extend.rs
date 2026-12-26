//! Extend a byte-level BPE model's vocabulary with a donor's merge chain for one script, without touching any existing
//! token id. usage: ojon_vocab_extend TARGET.gguf DONOR.gguf OUT.gguf [--merges N] [--script bengali]
//! The donor's merges whose result is pure target-script text are placed FIRST (donor order), then the target's own
//! merges; new tokens are appended after the last id. Each new token's embedding and output rows are the mean of the rows
//! of the pieces the target's own tokenizer splits it into today, so the model starts where it was. Only F32/F16/BF16
//! embedding and output tables are supported (extend the full-precision source, then quantize).
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

type Res<T> = Result<T, String>;

struct Kv {
    key: String,
    ty: u32,
    raw: Vec<u8>,
}

struct Tensor {
    name: String,
    ne: Vec<u64>,
    ty: u32,
    off: u64,
}

struct Gguf {
    version: u32,
    kvs: Vec<Kv>,
    tensors: Vec<Tensor>,
    data_start: u64,
    align: u64,
}

fn rd<const N: usize>(f: &mut impl Read) -> Res<[u8; N]> {
    let mut b = [0u8; N];
    f.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b)
}
fn u32r(f: &mut impl Read) -> Res<u32> {
    Ok(u32::from_le_bytes(rd(f)?))
}
fn u64r(f: &mut impl Read) -> Res<u64> {
    Ok(u64::from_le_bytes(rd(f)?))
}
fn strr(f: &mut impl Read) -> Res<String> {
    let n = u64r(f)? as usize;
    let mut b = vec![0u8; n];
    f.read_exact(&mut b).map_err(|e| e.to_string())?;
    String::from_utf8(b).map_err(|e| e.to_string())
}
fn scalar_size(ty: u32) -> Option<usize> {
    match ty {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}
/// Raw bytes of one value (type already read), so unchanged keys are copied byte-for-byte.
fn value_raw(f: &mut impl Read, ty: u32) -> Res<Vec<u8>> {
    let mut out = Vec::new();
    match ty {
        8 => {
            let n = u64r(f)?;
            out.extend(n.to_le_bytes());
            let mut b = vec![0u8; n as usize];
            f.read_exact(&mut b).map_err(|e| e.to_string())?;
            out.extend(b);
        }
        9 => {
            let et = u32r(f)?;
            let n = u64r(f)?;
            out.extend(et.to_le_bytes());
            out.extend(n.to_le_bytes());
            for _ in 0..n {
                out.extend(value_raw(f, et)?);
            }
        }
        t => {
            let s = scalar_size(t).ok_or(format!("unknown kv type {t}"))?;
            let mut b = vec![0u8; s];
            f.read_exact(&mut b).map_err(|e| e.to_string())?;
            out.extend(b);
        }
    }
    Ok(out)
}

fn parse(path: &Path) -> Res<Gguf> {
    let mut f = io::BufReader::new(File::open(path).map_err(|e| format!("{}: {e}", path.display()))?);
    if &rd::<4>(&mut f)? != b"GGUF" {
        return Err("not a GGUF file".into());
    }
    let version = u32r(&mut f)?;
    let (nt, nk) = (u64r(&mut f)?, u64r(&mut f)?);
    let mut kvs = Vec::new();
    for _ in 0..nk {
        let key = strr(&mut f)?;
        let ty = u32r(&mut f)?;
        let raw = value_raw(&mut f, ty)?;
        kvs.push(Kv { key, ty, raw });
    }
    let mut tensors = Vec::new();
    for _ in 0..nt {
        let name = strr(&mut f)?;
        let nd = u32r(&mut f)?;
        let ne = (0..nd).map(|_| u64r(&mut f)).collect::<Res<Vec<_>>>()?;
        let ty = u32r(&mut f)?;
        let off = u64r(&mut f)?;
        tensors.push(Tensor { name, ne, ty, off });
    }
    let align = kvs.iter().find(|k| k.key == "general.alignment").map_or(32, |k| u32::from_le_bytes(k.raw[..4].try_into().unwrap()) as u64);
    let pos = f.stream_position().map_err(|e| e.to_string())?;
    Ok(Gguf { version, kvs, tensors, data_start: pos.div_ceil(align) * align, align })
}

fn kv<'a>(g: &'a Gguf, key: &str) -> Res<&'a Kv> {
    g.kvs.iter().find(|k| k.key == key).ok_or(format!("missing key {key}"))
}
/// A string array's elements.
fn strings(k: &Kv) -> Res<Vec<String>> {
    let mut c = io::Cursor::new(&k.raw);
    if u32r(&mut c)? != 8 {
        return Err(format!("{} is not a string array", k.key));
    }
    let n = u64r(&mut c)?;
    (0..n).map(|_| strr(&mut c)).collect()
}
fn str_array(v: &[String]) -> Vec<u8> {
    let mut o = Vec::new();
    o.extend(8u32.to_le_bytes());
    o.extend((v.len() as u64).to_le_bytes());
    for s in v {
        o.extend((s.len() as u64).to_le_bytes());
        o.extend(s.as_bytes());
    }
    o
}

/// GPT-2 byte-level alphabet: char → byte.
fn byte_of() -> HashMap<char, u8> {
    let mut bs: Vec<u32> = (33..=126).chain(161..=172).chain(174..=255).collect();
    let mut cs = bs.clone();
    let mut n = 0;
    for b in 0..256u32 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    bs.iter().zip(&cs).map(|(&b, &c)| (char::from_u32(c).unwrap(), b as u8)).collect()
}
fn decode(tok: &str, map: &HashMap<char, u8>) -> Option<String> {
    String::from_utf8(tok.chars().map(|c| map.get(&c).copied()).collect::<Option<Vec<u8>>>()?).ok()
}
fn in_script(s: &str, script: &str) -> bool {
    let range = match script {
        "bengali" => 0x0980..=0x09FF,
        _ => return false,
    };
    let t = s.strip_prefix(' ').unwrap_or(s);
    !t.is_empty() && t.chars().all(|c| range.contains(&(c as u32)))
}
/// Split `word` (byte-level chars) with the target's own merges.
fn bpe(word: &str, ranks: &HashMap<(String, String), usize>) -> Vec<String> {
    let mut parts: Vec<String> = word.chars().map(String::from).collect();
    loop {
        let best = (0..parts.len().saturating_sub(1))
            .filter_map(|i| ranks.get(&(parts[i].clone(), parts[i + 1].clone())).map(|r| (*r, i)))
            .min();
        let Some((_, i)) = best else { break };
        let merged = format!("{}{}", parts[i], parts[i + 1]);
        parts.splice(i..i + 2, [merged]);
    }
    parts
}

fn to_f32(b: &[u8], ty: u32) -> Res<Vec<f32>> {
    Ok(match ty {
        0 => b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        1 => b.as_chunks::<2>().0.iter().map(|c| f16_to_f32(u16::from_le_bytes(*c))).collect(),
        30 => b.as_chunks::<2>().0.iter().map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16)).collect(),
        t => return Err(format!("table type {t} not supported: extend the F32/F16/BF16 source, then quantize")),
    })
}
fn from_f32(v: &[f32], ty: u32) -> Vec<u8> {
    match ty {
        0 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        1 => v.iter().flat_map(|x| f32_to_f16(*x).to_le_bytes()).collect(),
        _ => v.iter().flat_map(|x| {
            let b = x.to_bits();
            (((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16).to_le_bytes() // round to nearest even
        }).collect(),
    }
}
fn f16_to_f32(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let bits = match e {
        0 if m == 0 => s << 31,
        0 => {
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            (s << 31) | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
        31 => (s << 31) | 0x7f80_0000 | (m << 13),
        _ => (s << 31) | ((e + 127 - 15) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}
fn f32_to_f16(x: f32) -> u16 {
    let b = x.to_bits();
    let s = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x7f_ffff;
    if e <= 0 {
        return s;
    }
    if e >= 31 {
        return s | 0x7c00;
    }
    s | ((e as u16) << 10) | ((m >> 13) as u16)
}

fn run(target: &Path, donor: &Path, out: &Path, n_merges: usize, script: &str) -> Res<()> {
    let t = parse(target)?;
    let d = parse(donor)?;
    for g in [&t, &d] {
        let model = String::from_utf8_lossy(&kv(g, "tokenizer.ggml.model")?.raw[8..]).into_owned();
        if model != "gpt2" {
            return Err(format!("only byte-level BPE (gpt2) tokenizers: found {model}"));
        }
    }
    let tokens = strings(kv(&t, "tokenizer.ggml.tokens")?)?;
    let merges = strings(kv(&t, "tokenizer.ggml.merges")?)?;
    let dmerges = strings(kv(&d, "tokenizer.ggml.merges")?)?;
    let map = byte_of();
    let ranks: HashMap<(String, String), usize> = merges.iter().enumerate()
        .filter_map(|(r, m)| m.split_once(' ').map(|(a, b)| ((a.to_string(), b.to_string()), r))).collect();
    let id_of: HashMap<&str, usize> = tokens.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
    // The donor's script chain, in donor order.
    let mut chain: Vec<String> = Vec::new();
    let mut new_tokens: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for m in &dmerges {
        if chain.len() >= n_merges {
            break;
        }
        let Some((a, b)) = m.split_once(' ') else { continue };
        let res = format!("{a}{b}");
        if !decode(&res, &map).is_some_and(|s| in_script(&s, script)) {
            continue;
        }
        chain.push(m.clone());
        if !id_of.contains_key(res.as_str()) && seen.insert(res.clone()) {
            new_tokens.push(res);
        }
    }
    let chain_set: HashSet<&String> = chain.iter().collect();
    let mut all_merges = chain.clone();
    all_merges.extend(merges.iter().filter(|m| !chain_set.contains(m)).cloned());
    let old_vocab = tokens.len();
    let new_vocab = old_vocab + new_tokens.len();
    eprintln!("chain merges {} → new tokens {} (vocab {old_vocab} → {new_vocab})", chain.len(), new_tokens.len());
    // Pieces of each new token under the target's own merges → mean rows.
    let pieces: Vec<Vec<usize>> = new_tokens.iter().map(|w| {
        bpe(w, &ranks).iter().map(|p| id_of.get(p.as_str()).copied().ok_or(format!("piece {p:?} not in vocab"))).collect::<Res<Vec<_>>>()
    }).collect::<Res<_>>()?;
    // New metadata.
    let mut token_types: Vec<u8> = Vec::new();
    {
        let k = kv(&t, "tokenizer.ggml.token_type")?;
        token_types.extend(&k.raw);
        let n_new = new_tokens.len() as u64;
        let n_old = u64::from_le_bytes(k.raw[4..12].try_into().unwrap());
        token_types[4..12].copy_from_slice(&(n_old + n_new).to_le_bytes());
        for _ in 0..n_new {
            token_types.extend(1i32.to_le_bytes()); // NORMAL
        }
    }
    let mut all_tokens = tokens.clone();
    all_tokens.extend(new_tokens.iter().cloned());
    let mut kvs: Vec<Kv> = Vec::new();
    for k in &t.kvs {
        let raw = match k.key.as_str() {
            "tokenizer.ggml.tokens" => str_array(&all_tokens),
            "tokenizer.ggml.merges" => str_array(&all_merges),
            "tokenizer.ggml.token_type" => token_types.clone(),
            "tokenizer.ggml.scores" => return Err("scores array present: not handled for BPE extension".into()),
            key if key.ends_with(".vocab_size") && k.ty == 4 => (new_vocab as u32).to_le_bytes().to_vec(),
            _ => k.raw.clone(),
        };
        kvs.push(Kv { key: k.key.clone(), ty: k.ty, raw });
    }
    // Tensor layout with the two tables grown.
    let grown = |n: &str| n == "token_embd.weight" || n == "output.weight";
    let mut src = File::open(target).map_err(|e| e.to_string())?;
    let mut infos: Vec<(String, Vec<u64>, u32, u64, u64)> = Vec::new(); // name, ne, ty, new off, src bytes
    let mut cur = 0u64;
    let sizes: Vec<u64> = {
        let mut offs: Vec<u64> = t.tensors.iter().map(|x| x.off).collect();
        let file_len = src.metadata().map_err(|e| e.to_string())?.len() - t.data_start;
        offs.push(file_len);
        let mut sorted = offs.clone();
        sorted.sort_unstable();
        t.tensors.iter().map(|x| {
            let next = sorted.iter().find(|&&o| o > x.off).copied().unwrap_or(file_len);
            next - x.off
        }).collect()
    };
    for (x, &sz) in t.tensors.iter().zip(&sizes) {
        let mut ne = x.ne.clone();
        let mut bytes = elem_bytes(x)?;
        if grown(&x.name) {
            if ne.len() != 2 || ne[1] as usize != old_vocab {
                return Err(format!("{} shape {:?} is not [n_embd, {old_vocab}]", x.name, x.ne));
            }
            ne[1] = new_vocab as u64;
            bytes = bytes / old_vocab as u64 * new_vocab as u64;
        } else {
            bytes = bytes.min(sz);
        }
        infos.push((x.name.clone(), ne, x.ty, cur, bytes));
        cur = (cur + bytes).div_ceil(t.align) * t.align;
    }
    // Write.
    let tmp = out.with_extension("gguf.tmp");
    let mut w = BufWriter::with_capacity(8 << 20, File::create(&tmp).map_err(|e| e.to_string())?);
    let wr = |w: &mut BufWriter<File>, b: &[u8]| w.write_all(b).map_err(|e| e.to_string());
    wr(&mut w, b"GGUF")?;
    wr(&mut w, &t.version.to_le_bytes())?;
    wr(&mut w, &(infos.len() as u64).to_le_bytes())?;
    wr(&mut w, &(kvs.len() as u64).to_le_bytes())?;
    for k in &kvs {
        wr(&mut w, &(k.key.len() as u64).to_le_bytes())?;
        wr(&mut w, k.key.as_bytes())?;
        wr(&mut w, &k.ty.to_le_bytes())?;
        wr(&mut w, &k.raw)?;
    }
    let mut header = 24u64 + kvs.iter().map(|k| 8 + k.key.len() as u64 + 4 + k.raw.len() as u64).sum::<u64>();
    for (name, ne, ty, off, _) in &infos {
        wr(&mut w, &(name.len() as u64).to_le_bytes())?;
        wr(&mut w, name.as_bytes())?;
        wr(&mut w, &(ne.len() as u32).to_le_bytes())?;
        for v in ne {
            wr(&mut w, &v.to_le_bytes())?;
        }
        wr(&mut w, &ty.to_le_bytes())?;
        wr(&mut w, &off.to_le_bytes())?;
        header += 8 + name.len() as u64 + 4 + 8 * ne.len() as u64 + 4 + 8;
    }
    let pad = header.div_ceil(t.align) * t.align - header;
    wr(&mut w, &vec![0u8; pad as usize])?;
    let mut written = 0u64;
    for (x, (name, _, ty, off, bytes)) in t.tensors.iter().zip(&infos) {
        wr(&mut w, &vec![0u8; (off - written) as usize])?;
        let old_bytes = if grown(name) { bytes / new_vocab as u64 * old_vocab as u64 } else { *bytes };
        let mut buf = vec![0u8; old_bytes as usize];
        src.seek(SeekFrom::Start(t.data_start + x.off)).map_err(|e| e.to_string())?;
        src.read_exact(&mut buf).map_err(|e| e.to_string())?;
        wr(&mut w, &buf)?;
        if grown(name) {
            let n_embd = x.ne[0] as usize;
            let rows = to_f32(&buf, *ty)?;
            let mut extra = Vec::with_capacity(new_tokens.len() * n_embd);
            for p in &pieces {
                let mut acc = vec![0f32; n_embd];
                for &id in p {
                    for (a, v) in acc.iter_mut().zip(&rows[id * n_embd..(id + 1) * n_embd]) {
                        *a += v;
                    }
                }
                extra.extend(acc.iter().map(|a| a / p.len() as f32));
            }
            wr(&mut w, &from_f32(&extra, *ty))?;
        }
        written = off + bytes;
    }
    w.flush().map_err(|e| e.to_string())?;
    drop(w);
    std::fs::rename(&tmp, out).map_err(|e| e.to_string())?;
    eprintln!("wrote {} ({} new tokens, rows = mean of the target's own pieces)", out.display(), new_tokens.len());
    Ok(())
}

fn elem_bytes(x: &Tensor) -> Res<u64> {
    let n: u64 = x.ne.iter().product();
    let (blk, bytes) = ojon_backend::models::gguf::ggml_type_block_info(x.ty).ok_or(format!("unknown type {} for {}", x.ty, x.name))?;
    Ok(n / blk * bytes)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 4 {
        eprintln!("usage: ojon_vocab_extend TARGET.gguf DONOR.gguf OUT.gguf [--merges N] [--script bengali]");
        std::process::exit(2);
    }
    let get = |f: &str| a.iter().position(|x| x == f).and_then(|i| a.get(i + 1)).cloned();
    let n = get("--merges").and_then(|v| v.parse().ok()).unwrap_or(8000);
    let script = get("--script").unwrap_or_else(|| "bengali".into());
    if let Err(e) = run(Path::new(&a[1]), Path::new(&a[2]), Path::new(&a[3]), n, &script) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
