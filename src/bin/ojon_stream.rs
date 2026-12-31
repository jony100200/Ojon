//! ojon_stream plan ORG/MODEL DIR GB [GB...]     read the headers of a model on Hugging Face and share out the bits
//! ojon_stream run DIR [--threads N] [--shards N] fetch, squeeze, check and delete, one file after another
//! ojon_stream check DIR                         read every finished layer again and compare it with its record
//! ojon_stream local MODEL.gguf FRAME.gguf DIR GB [GB...]
//!                                               plan from a GGUF (or its first part) already on this computer; `run`
//!                                               then only reads it. FRAME: the same model with everything else done
//! ojon_stream trial DIR FRAME.gguf GB OUT.gguf  FRAME with the squeezed experts unpacked to Q8_0, so that any
//!                                               llama.cpp can measure a mix before an engine reads it. Large; delete it
//! ojon_stream pack DIR FRAME.gguf GB OUT.gguf   the finished model: FRAME with the squeezed experts of that size, as
//!                                               they are in DIR/layer-NN.gguf but each only once
//!
//! Squeezes a mixture-of-experts model that is too large to keep: at no time are more than three of its files here.
//! DIR/work holds importance matrices (*.imatrix.gguf); they tell how often each expert is used and which inputs
//! matter. Busy experts get more bits. One pass makes every size asked for: an expert is stored once for each format
//! some size wants. Routed experts go to DIR/layer-NN.gguf (blk.N.ffn_{gate,up,down}_exps.FORMAT and the expert
//! numbers in blk.N.experts.FORMAT); all other tensors are kept as they are in DIR/rest-NNNNN.safetensors.
//! A stopped run goes on where it was. Needs `curl`.
use ojon_backend::core::resource::free_disk;
use ojon_backend::gguf::{ggml_type_block_info, ggml_type_name, inspect_gguf, inspect_gguf_tensors, GgufTensor};
use ojon_backend::quant::codebook::{decode_row, encode_row, Book};
use ojon_backend::quant::kquant::{dequantize_row, f16_to_f32, f32_to_f16, KQuant};
use ojon_backend::quant::pio::{read_exact_at, write_all_at};
use ojon_backend::quant::pooled::{decode_q3k, quantize_alone, LowBit};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

const PARTS: [&str; 3] = ["gate", "up", "down"];
/// Files of the source that may be on disk together. A layer can lie in two of them.
const AT_ONCE: usize = 3;
/// Bytes left free on the disk, whatever happens.
const RESERVE: u64 = 12_000_000_000;
/// Uses that count as much as an expert's own statistics.
const BORROWED: f32 = 256.0;

#[derive(Clone, Copy, PartialEq)]
enum Format {
    Low(LowBit),
    Book(Book),
}

/// Name, bits a weight, and the part of an expert's output that is lost (measured on experts of Ling 3.3, very even).
const FORMATS: [(&str, Format, f64, f64); 4] = [
    ("q3_k", Format::Low(LowBit::Q3K), 3.4375, 0.0205),
    ("iq2_s", Format::Book(Book::Iq2S), 2.5625, 0.0540),
    ("iq2_xxs", Format::Book(Book::Iq2Xxs), 2.0625, 0.1000),
    ("iq1_s", Format::Book(Book::Iq1S), 1.5625, 0.1890),
];

impl Format {
    fn block_bytes(self) -> usize {
        match self {
            Self::Low(f) => f.block_bytes(),
            Self::Book(f) => f.block_bytes(),
        }
    }
    fn ggml_type(self) -> u32 {
        match self {
            Self::Low(f) => f.ggml_type(),
            Self::Book(f) => f.ggml_type(),
        }
    }
    fn encode(self, x: &[f32], heat: &[f32], out: &mut [u8]) {
        match self {
            Self::Low(f) => quantize_alone(f, x, heat, out),
            Self::Book(f) => encode_row(f, x, heat, out),
        }
    }
    fn decode(self, data: &[u8], out: &mut [f32]) {
        match self {
            Self::Low(_) => decode_q3k(data, out),
            Self::Book(f) => decode_row(f, data, out),
        }
    }
}

fn bad(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.into())
}

fn curl(args: &[&str]) -> io::Result<Vec<u8>> {
    let out = Command::new("curl").args(["-sSL", "--fail", "--retry", "5", "--retry-delay", "3"]).args(args).output()?;
    if out.status.success() {
        Ok(out.stdout)
    } else {
        Err(io::Error::other(String::from_utf8_lossy(&out.stderr).trim().to_owned()))
    }
}

fn read_json(path: &Path) -> io::Result<Value> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}

/// Written whole or not at all.
fn write_json(path: &Path, v: &Value) -> io::Result<()> {
    let part = path.with_extension("part");
    fs::write(&part, serde_json::to_vec(v)?)?;
    fs::rename(part, path)
}

#[derive(Clone)]
struct Tensor {
    shard: usize,
    kind: String,
    shape: Vec<usize>,
    at: u64,
    bytes: usize,
}

struct Shard {
    name: String,
    size: u64,
    sha: String,
}

/// The model on the hub: its files and where every tensor lies in them.
struct Source {
    url: String,
    shards: Vec<Shard>,
    tensors: BTreeMap<String, Tensor>,
}

impl Source {
    fn fetch(repo: &str) -> io::Result<Value> {
        let api = format!("https://huggingface.co/api/models/{repo}");
        let about: Value = serde_json::from_slice(&curl(&[&api])?)?;
        let revision = about["sha"].as_str().ok_or_else(|| bad("the hub names no revision"))?.to_owned();
        let url = format!("https://huggingface.co/{repo}/resolve/{revision}");
        let list: Value = serde_json::from_slice(&curl(&[&format!("{api}/tree/{revision}?recursive=true")])?)?;
        let mut files: Vec<&Value> = list.as_array().ok_or_else(|| bad("file list"))?.iter().collect();
        files.retain(|f| f["path"].as_str().is_some_and(|p| p.ends_with(".safetensors")));
        files.sort_by_key(|f| f["path"].as_str().map(str::to_owned));
        let mut shards = Vec::new();
        for f in files {
            let name = f["path"].as_str().unwrap_or_default();
            let at = format!("{url}/{name}");
            let n = u64::from_le_bytes(curl(&["-r", "0-7", &at])?.try_into().map_err(|_| bad("header size"))?);
            let head: Value = serde_json::from_slice(&curl(&["-r", &format!("8-{}", 7 + n), &at])?)?;
            println!("{name}: {} tensors", head.as_object().map_or(0, Map::len));
            shards.push(json!({"name": name, "size": f["size"], "sha256": f["lfs"]["oid"], "data": 8 + n, "head": head}));
        }
        Ok(json!({"repo": repo, "revision": revision, "url": url, "shards": shards}))
    }

    fn open(v: &Value) -> io::Result<Self> {
        let (mut shards, mut tensors) = (Vec::new(), BTreeMap::new());
        for (i, s) in v["shards"].as_array().ok_or_else(|| bad("shards"))?.iter().enumerate() {
            let text = |k: &str| s[k].as_str().map(str::to_owned).ok_or_else(|| bad(format!("shard {i}: no {k}")));
            let data = s["data"].as_u64().ok_or_else(|| bad("data offset"))?;
            shards.push(Shard { name: text("name")?, size: s["size"].as_u64().unwrap_or(0), sha: text("sha256")? });
            for (name, t) in s["head"].as_object().ok_or_else(|| bad("header"))? {
                if name == "__metadata__" {
                    continue;
                }
                let n = |v: &Value| v.as_u64().ok_or_else(|| bad(format!("{name}: number")));
                let (from, to) = (n(&t["data_offsets"][0])?, n(&t["data_offsets"][1])?);
                let shape = t["shape"].as_array().into_iter().flatten().map(|x| n(x).map(|x| x as usize));
                let tensor = Tensor {
                    shard: i,
                    kind: t["dtype"].as_str().unwrap_or_default().to_owned(),
                    shape: shape.collect::<io::Result<_>>()?,
                    at: data + from,
                    bytes: (to - from) as usize,
                };
                tensors.insert(name.clone(), tensor);
            }
        }
        Ok(Self { url: v["url"].as_str().unwrap_or_default().to_owned(), shards, tensors })
    }

    fn expert(&self, layer: usize, expert: usize, part: &str, what: &str) -> io::Result<&Tensor> {
        let name = format!("model.layers.{layer}.mlp.experts.{expert}.{part}_proj.{what}");
        self.tensors.get(&name).ok_or_else(|| bad(format!("no tensor {name}")))
    }

    /// Experts of every layer that has them, and the files each layer lies in.
    fn layers(&self) -> BTreeMap<usize, (usize, BTreeSet<usize>)> {
        let mut layers: BTreeMap<usize, (usize, BTreeSet<usize>)> = BTreeMap::new();
        for (name, t) in &self.tensors {
            if let Some((layer, expert)) = expert_of(name) {
                let l = layers.entry(layer).or_default();
                l.0 = l.0.max(expert + 1);
                l.1.insert(t.shard);
            }
        }
        layers
    }
}

fn expert_of(name: &str) -> Option<(usize, usize)> {
    let (layer, rest) = name.strip_prefix("model.layers.")?.split_once(".mlp.experts.")?;
    Some((layer.parse().ok()?, rest.split_once('.')?.0.parse().ok()?))
}

/// What the importance matrices say about one layer.
struct Habits {
    /// Share of the layer's work each expert does.
    share: Vec<f64>,
    /// Mean square of each input column, per part and expert.
    heat: [Vec<Vec<f32>>; 3],
}

fn matrices(dir: &Path) -> io::Result<Vec<PathBuf>> {
    let mut all: Vec<PathBuf> = fs::read_dir(dir.join("work"))?.filter_map(|e| Some(e.ok()?.path())).collect();
    all.retain(|p| p.to_string_lossy().ends_with(".imatrix.gguf"));
    all.sort();
    if all.is_empty() { Err(bad("no *.imatrix.gguf in work")) } else { Ok(all) }
}

fn habits(matrices: &[PathBuf], layer: usize, experts: usize) -> io::Result<Habits> {
    let (mut share, mut heat) = (vec![0.0; experts], [const { Vec::new() }; 3]);
    let mut open = Vec::new();
    for m in matrices {
        open.push((File::open(m)?, inspect_gguf(m)?.data_offset, inspect_gguf_tensors(m)?));
    }
    for (part, heat) in PARTS.iter().zip(&mut heat) {
        let (mut sums, mut uses) = (Vec::new(), vec![0.0f32; experts]);
        for (file, base, tensors) in &open {
            let read = |what: &str| -> io::Result<Vec<f32>> {
                let name = format!("blk.{layer}.ffn_{part}_exps.weight.{what}");
                let t = tensors.iter().find(|t| t.name == name).ok_or_else(|| bad(format!("no {name}")))?;
                let mut raw = vec![0; t.shape.iter().product::<u64>() as usize * 4];
                read_exact_at(file, &mut raw, base + t.relative_offset)?;
                Ok(raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
            };
            let (sum, count) = (read("in_sum2")?, read("counts")?);
            if count.len() != experts || !sum.len().is_multiple_of(experts) {
                return Err(bad(format!("layer {layer}: the matrix is for another model")));
            }
            let all: f64 = count.iter().map(|&c| f64::from(c)).sum();
            for ((s, u), c) in share.iter_mut().zip(&mut uses).zip(&count) {
                *s += f64::from(*c) / all / (matrices.len() * PARTS.len()) as f64;
                *u += c;
            }
            sums.resize(sum.len(), 0.0);
            sums.iter_mut().zip(&sum).for_each(|(a, b)| *a += b);
        }
        let n = sums.len() / experts;
        let all: f32 = uses.iter().sum();
        let common: Vec<f32> = (0..n).map(|j| (0..experts).map(|e| sums[e * n + j]).sum::<f32>() / all).collect();
        let floor = 1e-3 * common.iter().sum::<f32>() / n as f32;
        *heat = sums
            .chunks_exact(n)
            .zip(&uses)
            .map(|(s, u)| s.iter().zip(&common).map(|(s, c)| (s + BORROWED * c) / (u + BORROWED) + floor).collect())
            .collect();
    }
    Ok(Habits { share, heat })
}

/// Format of every expert so that all together take `bytes`, with the least loss where the work is done.
fn share_out(shares: &[f64], weights: f64, bytes: f64) -> Vec<usize> {
    let choose = |price: f64| -> Vec<usize> {
        let cost = |s: f64, f: usize| (s + 2e-5) * FORMATS[f].3 + price * FORMATS[f].2;
        let best = |s: &f64| (0..FORMATS.len()).min_by(|&a, &b| cost(*s, a).total_cmp(&cost(*s, b))).unwrap_or(0);
        shares.iter().map(best).collect()
    };
    let (mut low, mut high) = (0.0, 1.0);
    for _ in 0..60 {
        let price = (low + high) / 2.0;
        let size: f64 = choose(price).iter().map(|&f| FORMATS[f].2 / 8.0 * weights).sum();
        if size > bytes { low = price } else { high = price }
    }
    choose(high)
}

fn plan(repo: &str, dir: &Path, sizes: &[f64]) -> io::Result<()> {
    let at = dir.join("work/source.json");
    if !at.exists() {
        write_json(&at, &Source::fetch(repo)?)?;
    }
    let v = read_json(&at)?;
    if v["repo"] != repo {
        return Err(bad("this folder belongs to another model"));
    }
    let source = Source::open(&v)?;
    let rest = source.tensors.iter().filter(|(n, _)| expert_of(n).is_none()).map(|(_, t)| t.bytes as f64).sum();
    share(&source, rest, repo, dir, sizes)
}

/// Shares out the bits for every size asked for and writes plan.json. `rest`: bytes of everything that is no expert.
fn share(source: &Source, rest: f64, repo: &str, dir: &Path, sizes: &[f64]) -> io::Result<()> {
    let (layers, matrices) = (source.layers(), matrices(dir)?);
    let (mut shares, mut weights) = (Vec::new(), 0.0);
    for (&layer, &(experts, _)) in &layers {
        shares.extend(habits(&matrices, layer, experts)?.share);
        let size = |p| source.expert(layer, 0, p, "weight").map(|t| t.shape.iter().product::<usize>() as f64);
        weights = PARTS.iter().map(|p| size(p)).sum::<io::Result<f64>>()?;
    }
    println!("{} experts in {} layers; everything else {:.1} GB", shares.len(), layers.len(), rest / 1e9);
    let mut wanted = vec![BTreeSet::new(); shares.len()];
    let mut made = Map::new();
    for gb in sizes {
        let formats = share_out(&shares, weights, gb * 1e9 - rest);
        let loss: f64 = formats.iter().zip(&shares).map(|(&f, s)| FORMATS[f].3 * s).sum::<f64>() / layers.len() as f64;
        let size: f64 = formats.iter().map(|&f| FORMATS[f].2 / 8.0 * weights).sum::<f64>() + rest;
        let count = |k| formats.iter().filter(|&&f| f == k).count() * 100 / formats.len();
        let mix: Vec<String> = (0..FORMATS.len()).map(|k| format!("{} {}%", FORMATS[k].0, count(k))).collect();
        println!("{:.1} GB: loss by use {loss:.4}  {}", size / 1e9, mix.join("  "));
        wanted.iter_mut().zip(&formats).for_each(|(w, &f)| {
            w.insert(f);
        });
        made.insert(format!("{gb}"), formats.iter().map(|f| f.to_string()).collect::<String>().into());
    }
    let all: f64 = wanted.iter().flatten().map(|&f| FORMATS[f].2 / 8.0 * weights).sum::<f64>() + rest;
    println!("all sizes together on disk: {:.1} GB", all / 1e9);
    write_json(&dir.join("plan.json"), &json!({"repo": repo, "formats": FORMATS.map(|f| f.0), "sizes": made}))
}

/// Bytes of a tensor in a GGUF file.
fn stored(t: &GgufTensor) -> io::Result<u64> {
    let (block, bytes) = ggml_type_block_info(t.storage_type).ok_or_else(|| bad(format!("{}: unknown type", t.name)))?;
    Ok(t.elements / block * bytes)
}

/// The layer and part of a tensor that holds all experts of a layer.
fn pool_of(name: &str) -> Option<(usize, &'static str)> {
    let (layer, rest) = name.strip_prefix("blk.")?.split_once(".ffn_")?;
    let part = PARTS.into_iter().find(|p| rest.strip_prefix(p) == Some("_exps.weight"))?;
    Some((layer.parse().ok()?, part))
}

/// Plans from a GGUF on this computer. Layers without statistics stay as they are in the frame.
fn plan_local(model: &str, frame: &str, dir: &Path, sizes: &[f64]) -> io::Result<()> {
    let known: Vec<_> = inspect_gguf_tensors(&matrices(dir)?[0])?;
    let known = |l: usize| known.iter().any(|t| t.name == format!("blk.{l}.ffn_gate_exps.weight.counts"));
    let parts = usize::from(inspect_gguf(Path::new(model))?.split_count.unwrap_or(1).max(1));
    let mut shards = Vec::new();
    for i in 1..=parts {
        let path = model.replace(&format!("-00001-of-{parts:05}"), &format!("-{i:05}-of-{parts:05}"));
        let data = inspect_gguf(Path::new(&path))?.data_offset;
        let mut head = Map::new();
        for t in inspect_gguf_tensors(Path::new(&path))? {
            let Some((layer, part)) = pool_of(&t.name).filter(|(l, _)| known(*l)) else { continue };
            let one = stored(&t)? / t.shape[2];
            for e in 0..t.shape[2] {
                let at = t.relative_offset + e * one;
                let v = json!({"dtype": ggml_type_name(t.storage_type), "shape": [t.shape[1], t.shape[0]], "data_offsets": [at, at + one]});
                head.insert(format!("model.layers.{layer}.mlp.experts.{e}.{part}_proj.weight"), v);
            }
        }
        shards.push(json!({"name": path, "size": 0, "sha256": "", "data": data, "head": head}));
    }
    let v = json!({"repo": model, "local": true, "url": "", "shards": shards});
    write_json(&dir.join("work/source.json"), &v)?;
    let mut rest = 0;
    for t in inspect_gguf_tensors(Path::new(frame))? {
        if pool_of(&t.name).is_none_or(|(l, _)| !known(l)) {
            rest += stored(&t)?;
        }
    }
    share(&Source::open(&v)?, rest as f64, model, dir, sizes)
}

/// Bits of every expert, per size and layer, as plan.json has them.
fn planned(plan: &Value, layers: &BTreeMap<usize, (usize, BTreeSet<usize>)>) -> io::Result<Vec<(String, Vec<Vec<usize>>)>> {
    if plan["formats"] != json!(FORMATS.map(|f| f.0)) {
        return Err(bad("plan.json was made by another version"));
    }
    let mut sizes = Vec::new();
    for (name, all) in plan["sizes"].as_object().ok_or_else(|| bad("plan: sizes"))? {
        let mut digits = all.as_str().unwrap_or_default().bytes().map(|b| usize::from(b - b'0'));
        let per_layer: Vec<Vec<usize>> = layers.values().map(|(n, _)| digits.by_ref().take(*n).collect()).collect();
        if digits.next().is_some() || per_layer.iter().zip(layers.values()).any(|(p, (n, _))| p.len() != *n) {
            return Err(bad("plan.json does not fit the model"));
        }
        sizes.push((name.clone(), per_layer));
    }
    Ok(sizes)
}

/// The list of tensors as a GGUF header has it.
fn tensor_list(tensors: &[GgufTensor]) -> Vec<u8> {
    let mut h = Vec::new();
    for t in tensors {
        h.extend((t.name.len() as u64).to_le_bytes());
        h.extend(t.name.as_bytes());
        h.extend((t.shape.len() as u32).to_le_bytes());
        t.shape.iter().for_each(|d| h.extend(d.to_le_bytes()));
        h.extend(t.storage_type.to_le_bytes());
        h.extend(t.relative_offset.to_le_bytes());
    }
    h
}

/// Where the list of tensors starts in a header.
fn list_start(head: &[u8], list: &[u8]) -> io::Result<usize> {
    let at = (0..32).filter_map(|pad| head.len().checked_sub(list.len() + pad)).find(|&at| head[at..].starts_with(list));
    at.ok_or_else(|| bad("the frame's header is laid out in another way"))
}

fn copy(from: &File, start: u64, to: &File, there: u64, bytes: u64) -> io::Result<()> {
    let mut buf = vec![0; 1 << 24];
    for at in (0..bytes).step_by(buf.len()) {
        let piece = &mut buf[..(bytes - at).min(1 << 24) as usize];
        read_exact_at(from, piece, start + at)?;
        write_all_at(to, piece, there + at)?;
    }
    Ok(())
}

/// What a tensor of a packed model is made of: runs of bytes in other files, one after another.
type Pieces = Vec<(usize, u64, u64)>;

fn pack(dir: &Path, frame: &Path, size: &str, to: &Path) -> io::Result<()> {
    let layers = Source::open(&read_json(&dir.join("work/source.json"))?)?.layers();
    let sizes = planned(&read_json(&dir.join("plan.json"))?, &layers)?;
    let picks = &sizes.iter().find(|(n, _)| n == size).ok_or_else(|| bad("no such size in plan.json"))?.1;
    let (base, old) = (inspect_gguf(frame)?.data_offset, inspect_gguf_tensors(frame)?);
    let mut files = vec![File::open(frame)?];
    let mut head = vec![0; base as usize];
    read_exact_at(&files[0], &mut head, 0)?;
    head.truncate(list_start(&head, &tensor_list(&old))?);
    // A frame of the first layers makes a short model, good enough for a test.
    let framed = |layer: &usize| old.iter().any(|t| t.name.starts_with(&format!("blk.{layer}.")));
    let mut new: Vec<(GgufTensor, Pieces)> = Vec::new();
    for t in &old {
        if pool_of(&t.name).is_none_or(|(l, _)| !layers.contains_key(&l)) {
            new.push((t.clone(), vec![(0, base + t.relative_offset, stored(t)?)]));
        }
    }
    // The lists of experts. Pieces of them have no file.
    let mut numbers = Vec::new();
    for (&layer, picks) in layers.keys().zip(picks).filter(|(layer, _)| framed(layer)) {
        // DIR/pieces may point to another drive, for when one drive cannot hold everything.
        let name = format!("layer-{layer:02}.gguf");
        let path = [dir.join(&name), dir.join("pieces").join(&name)].into_iter().find(|p| p.exists()).unwrap_or_else(|| dir.join(&name));
        let (start, inside) = (inspect_gguf(&path)?.data_offset, inspect_gguf_tensors(&path)?);
        let file = files.len();
        files.push(File::open(&path)?);
        let find = |name: String| inside.iter().find(|t| t.name == name).ok_or_else(|| bad(format!("{}: no {name}", path.display())));
        for (f, format) in FORMATS.iter().enumerate() {
            if !picks.contains(&f) {
                continue;
            }
            let ids = find(format!("blk.{layer}.experts.{}", format.0))?;
            let mut raw = vec![0; 4 * ids.elements as usize];
            read_exact_at(&files[file], &mut raw, start + ids.relative_offset)?;
            let ids_there: Vec<u32> = raw.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect();
            let mine: Vec<usize> = (0..ids_there.len()).filter(|&i| picks.get(ids_there[i] as usize) == Some(&f)).collect();
            if mine.len() != picks.iter().filter(|&&p| p == f).count() {
                return Err(bad(format!("layer {layer}: experts in {} are missing", format.0)));
            }
            let count = mine.len() as u64;
            for part in PARTS {
                let t = find(format!("blk.{layer}.ffn_{part}_exps.{}", format.0))?;
                let one = stored(t)? / t.shape[2];
                let pieces = mine.iter().map(|&i| (file, start + t.relative_offset + i as u64 * one, one)).collect();
                let shape = vec![t.shape[0], t.shape[1], count];
                new.push((GgufTensor { elements: shape.iter().product(), shape, ..t.clone() }, pieces));
            }
            let at = numbers.len() as u64;
            mine.iter().for_each(|&i| numbers.extend(ids_there[i].to_le_bytes()));
            new.push((GgufTensor { elements: count, shape: vec![count], ..ids.clone() }, vec![(usize::MAX, at, 4 * count)]));
        }
    }
    let mut at = 0;
    for (t, _) in &mut new {
        t.relative_offset = at;
        at += stored(t)?.next_multiple_of(32);
    }
    let tensors: Vec<GgufTensor> = new.iter().map(|(t, _)| t.clone()).collect();
    head[8..16].copy_from_slice(&(tensors.len() as u64).to_le_bytes());
    head.extend(tensor_list(&tensors));
    head.resize(head.len().next_multiple_of(32), 0);
    let (start, total) = (head.len() as u64, head.len() as u64 + at);
    if free_disk(to.parent().unwrap_or(dir)).is_none_or(|free| free < total + RESERVE) {
        return Err(bad("not enough free space for the model"));
    }
    if to.exists() {
        return Err(bad(format!("{} is already there", to.display())));
    }
    // Whoever sees the name sees the whole model.
    let unfinished = to.with_extension("part");
    let out = File::create(&unfinished)?;
    out.set_len(total)?;
    write_all_at(&out, &head, 0)?;
    for (t, pieces) in &new {
        let mut there = start + t.relative_offset;
        for &(file, from, bytes) in pieces {
            match files.get(file) {
                Some(file) => copy(file, from, &out, there, bytes)?,
                None => write_all_at(&out, &numbers[from as usize..(from + bytes) as usize], there)?,
            }
            there += bytes;
        }
    }
    out.sync_all()?;
    drop(out);
    fs::rename(&unfinished, to)?;
    println!("{}: {:.2} GB in {} tensors", to.display(), total as f64 / 1e9, tensors.len());
    Ok(())
}

fn trial(dir: &Path, frame: &Path, size: &str, to: &Path, threads: usize) -> io::Result<()> {
    let layers = Source::open(&read_json(&dir.join("work/source.json"))?)?.layers();
    let sizes = planned(&read_json(&dir.join("plan.json"))?, &layers)?;
    let picks = &sizes.iter().find(|(n, _)| n == size).ok_or_else(|| bad("no such size in plan.json"))?.1;
    let (base, old) = (inspect_gguf(frame)?.data_offset, inspect_gguf_tensors(frame)?);
    let new: Vec<GgufTensor> = {
        let (mut at, mut new) = (0, old.clone());
        for t in &mut new {
            if pool_of(&t.name).is_some_and(|(l, _)| layers.contains_key(&l)) {
                t.storage_type = 8;
            }
            t.relative_offset = at;
            at += stored(t)?.next_multiple_of(32);
        }
        new
    };
    // Only types and places change, so the list of tensors keeps its length in the header.
    let (from, was) = (File::open(frame)?, tensor_list(&old));
    let mut head = vec![0; base as usize];
    read_exact_at(&from, &mut head, 0)?;
    let at = list_start(&head, &was)?;
    head[at..at + was.len()].copy_from_slice(&tensor_list(&new));
    let last = new.last().ok_or_else(|| bad("empty frame"))?;
    let total = base + last.relative_offset + stored(last)?.next_multiple_of(32);
    if free_disk(to.parent().unwrap_or(dir)).is_none_or(|free| free < total + RESERVE) {
        return Err(bad("not enough free space for the trial file"));
    }
    let out = OpenOptions::new().write(true).create_new(true).open(to)?;
    out.set_len(total)?;
    write_all_at(&out, &head, 0)?;
    for (old, new) in old.iter().zip(&new) {
        let Some((layer, part)) = pool_of(&new.name).filter(|(l, _)| layers.contains_key(l)) else {
            copy(&from, base + old.relative_offset, &out, base + new.relative_offset, stored(old)?)?;
            continue;
        };
        let path = dir.join(format!("layer-{layer:02}.gguf"));
        let (file, start, inside) = (File::open(&path)?, inspect_gguf(&path)?.data_offset, inspect_gguf_tensors(&path)?);
        let find = |name: String| inside.iter().find(|t| t.name == name).ok_or_else(|| bad(format!("{}: no {name}", path.display())));
        let mut places = BTreeMap::new();
        for (f, format) in FORMATS.iter().enumerate() {
            let Ok(ids) = find(format!("blk.{layer}.experts.{}", format.0)) else { continue };
            let mut raw = vec![0; 4 * ids.elements as usize];
            read_exact_at(&file, &mut raw, start + ids.relative_offset)?;
            let t = find(format!("blk.{layer}.ffn_{part}_exps.{}", format.0))?;
            let one = stored(t)? / t.shape[2];
            for (i, id) in raw.as_chunks::<4>().0.iter().enumerate() {
                places.insert((u32::from_le_bytes(*id) as usize, f), (start + t.relative_offset + i as u64 * one, one as usize));
            }
        }
        let pick = &picks[layers.keys().position(|&l| l == layer).unwrap_or(0)];
        let (next, failed) = (AtomicUsize::new(0), Mutex::new(None));
        let values = (new.shape[0] * new.shape[1]) as usize;
        let work = |e: usize| -> io::Result<()> {
            let &(at, n) = places.get(&(e, pick[e])).ok_or_else(|| bad(format!("layer {layer}: expert {e} is missing")))?;
            let (mut data, mut x, mut q) = (vec![0; n], vec![0.0; values], vec![0; values / 32 * 34]);
            read_exact_at(&file, &mut data, at)?;
            let (format, cols) = (FORMATS[pick[e]].1, new.shape[0] as usize);
            for (d, x) in data.chunks_exact(cols / 256 * format.block_bytes()).zip(x.chunks_exact_mut(cols)) {
                format.decode(d, x);
            }
            q8_0(&x, &mut q);
            write_all_at(&out, &q, base + new.relative_offset + (e * q.len()) as u64)
        };
        thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    while let Some(e) = Some(next.fetch_add(1, Ordering::Relaxed)).filter(|&e| e < pick.len()) {
                        if let Err(x) = work(e) {
                            failed.lock().unwrap().get_or_insert(x);
                        }
                    }
                });
            }
        });
        if let Some(e) = failed.into_inner().unwrap() {
            return Err(e);
        }
    }
    out.sync_all()?;
    println!("{}: {:.1} GB, experts of the {size} GB plan", to.display(), total as f64 / 1e9);
    Ok(())
}

/// SHA-256 of a file, as hex.
fn digest(path: &Path) -> io::Result<String> {
    let (mut file, mut sha, mut buf) = (File::open(path)?, Sha256::new(), vec![0; 1 << 22]);
    loop {
        match file.read(&mut buf)? {
            0 => return Ok(format!("{:x}", sha.finalize())),
            n => sha.update(&buf[..n]),
        }
    }
}

/// Fetches one file, going on with a part of it, and keeps it only if its SHA-256 is right.
fn download(source: &Source, shard: &Shard, tmp: &Path) -> io::Result<()> {
    let (done, part) = (tmp.join(&shard.name), tmp.join(format!("{}.part", shard.name)));
    for _ in 0..20 {
        if done.exists() {
            return Ok(());
        }
        let have = || fs::metadata(&part).map_or(0, |m| m.len());
        if have() < shard.size {
            let url = format!("{}/{}", source.url, shard.name);
            let part = part.to_string_lossy();
            if let Err(e) = curl(&["-C", "-", "--speed-limit", "20000", "--speed-time", "60", "-o", &part, &url]) {
                println!("{}: {e}; trying again", shard.name);
                thread::sleep(Duration::from_secs(10));
            }
        }
        if have() == shard.size {
            if digest(&part)? == shard.sha {
                fs::rename(&part, &done)?;
            } else {
                println!("{}: damaged, fetching it again", shard.name);
                fs::remove_file(&part)?;
            }
        } else if have() > shard.size {
            fs::remove_file(&part)?;
        }
    }
    if done.exists() { Ok(()) } else { Err(bad(format!("{} cannot be fetched", shard.name))) }
}

/// FP8 E4M3 (no infinities).
fn e4m3(b: u8) -> f32 {
    let (e, m) = (i32::from(b >> 3 & 15), f32::from(b & 7));
    let size = match b & 127 {
        127 => f32::NAN,
        _ if e == 0 => m * 2f32.powi(-9),
        _ => (1.0 + m / 8.0) * 2f32.powi(e - 7),
    };
    if b > 127 { -size } else { size }
}

fn iq4_xs(data: &[u8]) -> Vec<f32> {
    const LEVELS: [f32; 16] =
        [-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0];
    let mut x = Vec::with_capacity(data.len() / 136 * 256);
    for b in data.as_chunks::<136>().0 {
        let (d, high) = (f16_to_f32(u16::from_le_bytes([b[0], b[1]])), u16::from_le_bytes([b[2], b[3]]));
        for (i, codes) in b[8..].as_chunks::<16>().0.iter().enumerate() {
            let low = b[4 + i / 2] >> (4 * (i % 2)) & 15;
            let scale = d * f32::from(i16::from(low) + ((high >> (2 * i) & 3) << 4) as i16 - 32);
            // The low halves of the 16 bytes come first, then the high halves.
            let codes = codes.iter().map(|c| c & 15).chain(codes.iter().map(|c| c >> 4));
            x.extend(codes.map(|c| scale * LEVELS[usize::from(c)]));
        }
    }
    x
}

/// Q8_0: 32 numbers with one scale.
fn q8_0(x: &[f32], out: &mut [u8]) {
    for (x, out) in x.as_chunks::<32>().0.iter().zip(out.as_chunks_mut::<34>().0) {
        let scale = f16_to_f32(f32_to_f16(x.iter().fold(0.0f32, |m, x| m.max(x.abs())) / 127.0));
        out[..2].copy_from_slice(&f32_to_f16(scale).to_le_bytes());
        let over = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        out[2..].iter_mut().zip(x).for_each(|(o, x)| *o = (x * over).round().clamp(-127.0, 127.0) as i8 as u8);
    }
}

/// One expert matrix as numbers: FP8 with a scale for every tile, BF16, IQ4_XS or Q4_K.
fn weights(source: &Source, files: &BTreeMap<usize, File>, at: (usize, usize, &str), fp8: &[f32; 256]) -> io::Result<Vec<f32>> {
    let raw = |t: &Tensor| -> io::Result<Vec<u8>> {
        let mut raw = vec![0; t.bytes];
        read_exact_at(files.get(&t.shard).ok_or_else(|| bad("file not here"))?, &mut raw, t.at)?;
        Ok(raw)
    };
    let t = source.expert(at.0, at.1, at.2, "weight")?;
    let data = raw(t)?;
    let x: Vec<f32> = match t.kind.as_str() {
        "BF16" => data.as_chunks::<2>().0.iter().map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16)).collect(),
        "F8_E4M3" => {
            let s = source.expert(at.0, at.1, at.2, "weight_scale_inv")?;
            let scale: Vec<f32> = raw(s)?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            let (rows, cols) = (t.shape[0], t.shape[1]);
            let (high, wide) = (rows / s.shape[0], cols / s.shape[1]);
            let tile = |i: usize| scale[i / cols / high * s.shape[1] + i % cols / wide];
            data.iter().enumerate().map(|(i, &b)| fp8[usize::from(b)] * tile(i)).collect()
        }
        "IQ4_XS" => iq4_xs(&data),
        "Q4_K" => {
            let mut x = vec![0.0; t.shape[0] * t.shape[1]];
            dequantize_row(KQuant::Q4K, &data, &mut x);
            x
        }
        other => return Err(bad(format!("experts in {other} are not supported"))),
    };
    if x.iter().all(|x| x.is_finite()) { Ok(x) } else { Err(bad(format!("{at:?}: not a number in the source"))) }
}

/// The start of a GGUF file, padded, and where each tensor begins after it.
fn gguf_head(layer: usize, tensors: &[(String, Vec<usize>, u32, usize)]) -> (Vec<u8>, Vec<u64>) {
    let mut h = b"GGUF\x03\0\0\0".to_vec();
    let text = |h: &mut Vec<u8>, s: &str| {
        h.extend((s.len() as u64).to_le_bytes());
        h.extend(s.as_bytes());
    };
    h.extend((tensors.len() as u64).to_le_bytes());
    h.extend(2u64.to_le_bytes());
    for (key, value) in [("general.architecture", "expert-parts".to_owned()), ("expert_parts.layer", layer.to_string())] {
        text(&mut h, key);
        h.extend(8u32.to_le_bytes());
        text(&mut h, &value);
    }
    let (mut at, mut starts) = (0u64, Vec::new());
    for (name, shape, kind, bytes) in tensors {
        text(&mut h, name);
        h.extend((shape.len() as u32).to_le_bytes());
        shape.iter().for_each(|&d| h.extend((d as u64).to_le_bytes()));
        h.extend(kind.to_le_bytes());
        h.extend(at.to_le_bytes());
        starts.push(at);
        at += bytes.next_multiple_of(32) as u64;
    }
    h.resize(h.len().next_multiple_of(32), 0);
    let base = h.len() as u64;
    (h, starts.iter().map(|s| s + base).collect())
}

struct Job<'a> {
    dir: &'a Path,
    source: &'a Source,
    sizes: Vec<(String, Vec<Vec<usize>>)>,
    matrices: Vec<PathBuf>,
    threads: usize,
}

impl Job<'_> {
    fn squeeze(&self, layer: usize, index: usize, shards: &BTreeSet<usize>) -> io::Result<Value> {
        let start = Instant::now();
        let experts = self.sizes[0].1[index].len();
        let habits = habits(&self.matrices, layer, experts)?;
        let mut files = BTreeMap::new();
        for &s in shards {
            files.insert(s, File::open(self.dir.join("work").join(&self.source.shards[s].name))?);
        }
        // Which experts each format holds, in order.
        let mut holds = vec![Vec::new(); FORMATS.len()];
        for e in 0..experts {
            let wanted: BTreeSet<usize> = self.sizes.iter().map(|(_, l)| l[index][e]).collect();
            wanted.iter().for_each(|&f| holds[f].push(e));
        }
        let (mut tensors, mut slot) = (Vec::new(), BTreeMap::new());
        for (f, ids) in holds.iter().enumerate().filter(|(_, ids)| !ids.is_empty()) {
            let (name, format, ..) = FORMATS[f];
            for (p, part) in PARTS.iter().enumerate() {
                let shape = &self.source.expert(layer, 0, part, "weight")?.shape;
                let one = shape[0] * shape[1] / 256 * format.block_bytes();
                slot.insert((f, p), (tensors.len(), one));
                let dims = vec![shape[1], shape[0], ids.len()];
                tensors.push((format!("blk.{layer}.ffn_{part}_exps.{name}"), dims, format.ggml_type(), one * ids.len()));
            }
            tensors.push((format!("blk.{layer}.experts.{name}"), vec![ids.len()], 26, 4 * ids.len()));
        }
        let (head, starts) = gguf_head(layer, &tensors);
        let last = tensors.len() - 1;
        let size = starts[last] + tensors[last].3.next_multiple_of(32) as u64;
        let part = self.dir.join(format!("layer-{layer:02}.part"));
        let out = OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&part)?;
        out.set_len(size)?;
        write_all_at(&out, &head, 0)?;
        for ids in holds.iter().filter(|ids| !ids.is_empty()).enumerate() {
            let raw: Vec<u8> = ids.1.iter().flat_map(|&e| (e as i32).to_le_bytes()).collect();
            write_all_at(&out, &raw, starts[4 * ids.0 + 3])?;
        }
        let fp8: [f32; 256] = std::array::from_fn(|b| e4m3(b as u8));
        let (next, failed) = (AtomicUsize::new(0), Mutex::new(None));
        // Of every piece: where it is, its SHA-256, and what it lost.
        let pieces = Mutex::new(Vec::new());
        let work = |e: usize| -> io::Result<()> {
            for (p, part) in PARTS.iter().enumerate() {
                let x = weights(self.source, &files, (layer, e, part), &fp8)?;
                let heat = &habits.heat[p][e];
                let whole: f64 = x.chunks_exact(heat.len()).flat_map(|r| r.iter().zip(heat)).map(|(x, h)| f64::from(h * x * x)).sum();
                for (f, ids) in holds.iter().enumerate() {
                    let Ok(place) = ids.binary_search(&e) else { continue };
                    let (format, (tensor, one)) = (FORMATS[f].1, slot[&(f, p)]);
                    let (mut data, mut back, mut lost) = (vec![0; one], vec![0.0; heat.len()], 0.0f64);
                    let row = heat.len() / 256 * format.block_bytes();
                    for (x, out) in x.chunks_exact(heat.len()).zip(data.chunks_exact_mut(row)) {
                        format.encode(x, heat, out);
                        format.decode(out, &mut back);
                        lost += x.iter().zip(&back).zip(heat).map(|((x, y), h)| f64::from(h * (x - y) * (x - y))).sum::<f64>();
                    }
                    let loss = lost / whole.max(1e-30);
                    if !loss.is_finite() || (loss > 2.5 * FORMATS[f].3 && whole > 1e-20) {
                        return Err(bad(format!("layer {layer} expert {e} {part}: {} loses {loss:.3}", FORMATS[f].0)));
                    }
                    let at = starts[tensor] + (place * one) as u64;
                    write_all_at(&out, &data, at)?;
                    let sha: [u8; 32] = Sha256::digest(&data).into();
                    pieces.lock().unwrap().push((at, one, sha, f, e, loss));
                }
            }
            Ok(())
        };
        thread::scope(|s| {
            for _ in 0..self.threads {
                s.spawn(|| loop {
                    let e = next.fetch_add(1, Ordering::Relaxed);
                    if e >= experts || failed.lock().unwrap().is_some() {
                        return;
                    }
                    if let Err(x) = work(e) {
                        failed.lock().unwrap().get_or_insert(x);
                    }
                });
            }
        });
        if let Some(e) = failed.into_inner().unwrap() {
            return Err(e);
        }
        out.sync_all()?;
        let pieces = pieces.into_inner().unwrap();
        if pieces.len() != 3 * holds.iter().map(Vec::len).sum::<usize>() {
            return Err(bad(format!("layer {layer}: pieces are missing")));
        }
        let mut buf = Vec::new();
        for (at, n, sha, ..) in &pieces {
            buf.resize(*n, 0);
            read_exact_at(&out, &mut buf, *at)?;
            if Sha256::digest(&buf)[..] != sha[..] {
                return Err(bad(format!("layer {layer}: the disk gave back other bytes")));
            }
        }
        drop(out);
        let loss_of = |f: usize| {
            let l: Vec<f64> = pieces.iter().filter(|p| p.3 == f).map(|p| p.5).collect();
            json!([l.len() / 3, l.iter().sum::<f64>() / l.len().max(1) as f64, l.iter().fold(0.0f64, |m, x| m.max(*x))])
        };
        let by_format: Map<String, Value> = (0..FORMATS.len()).map(|f| (FORMATS[f].0.to_owned(), loss_of(f))).collect();
        let by_size = self.sizes.iter().map(|(name, l)| {
            let used = pieces.iter().filter(|p| l[index][p.4] == p.3).map(|p| p.5 / 3.0 * habits.share[p.4]);
            (name.clone(), json!(used.sum::<f64>()))
        });
        let by_size: Map<String, Value> = by_size.collect();
        let file = self.dir.join(format!("layer-{layer:02}.gguf"));
        let sha = digest(&part)?;
        fs::rename(&part, &file)?;
        let record = json!({"layer": layer, "bytes": size, "sha256": sha, "loss": by_size, "formats": by_format, "seconds": start.elapsed().as_secs()});
        write_json(&self.dir.join(format!("layer-{layer:02}.json")), &record)?;
        Ok(record)
    }

    /// Copies everything in a file that is not an expert, byte for byte.
    fn keep_rest(&self, shard: usize, to: &Path) -> io::Result<()> {
        let from = File::open(self.dir.join("work").join(&self.source.shards[shard].name))?;
        let mine: Vec<_> = self.source.tensors.iter().filter(|(n, t)| t.shard == shard && expert_of(n).is_none()).collect();
        let (mut head, mut at) = (Map::new(), 0);
        for (name, t) in &mine {
            head.insert((*name).clone(), json!({"dtype": t.kind, "shape": t.shape, "data_offsets": [at, at + t.bytes]}));
            at += t.bytes;
        }
        let mut text = serde_json::to_vec(&head)?;
        text.resize(text.len().next_multiple_of(8), b' ');
        let part = to.with_extension("part");
        let mut out = File::create(&part)?;
        out.write_all(&(text.len() as u64).to_le_bytes())?;
        out.write_all(&text)?;
        let mut sha = Sha256::new();
        for (_, t) in &mine {
            let mut raw = vec![0; t.bytes];
            read_exact_at(&from, &mut raw, t.at)?;
            sha.update(&raw);
            out.write_all(&raw)?;
        }
        out.sync_all()?;
        let (back, start) = (File::open(&part)?, 8 + text.len() as u64);
        let mut again = Sha256::new();
        let mut buf = vec![0; 1 << 22];
        for at in (0..at).step_by(buf.len()) {
            let n = buf.len().min(back.metadata()?.len() as usize - start as usize - at);
            read_exact_at(&back, &mut buf[..n], start + at as u64)?;
            again.update(&buf[..n]);
        }
        if sha.finalize() != again.finalize() {
            return Err(bad(format!("{}: the disk gave back other bytes", to.display())));
        }
        fs::rename(part, to)
    }
}

fn run(dir: &Path, threads: usize, most: usize) -> io::Result<()> {
    let lock = File::create(dir.join("work/running.lock"))?;
    lock.try_lock().map_err(|_| bad("already running for this folder"))?;
    let v = read_json(&dir.join("work/source.json"))?;
    let source = Source::open(&v)?;
    let plan = read_json(&dir.join("plan.json"))?;
    let layers = source.layers();
    let sizes = planned(&plan, &layers)?;
    let job = Job { dir, source: &source, sizes, matrices: matrices(dir)?, threads };
    let tmp = dir.join("work");
    let layer_done = |l: usize| dir.join(format!("layer-{l:02}.json")).exists();
    let rest = |s: usize| dir.join(format!("rest-{:05}.safetensors", s + 1));
    let finished = |s: usize| rest(s).exists() && layers.iter().all(|(&l, (_, at))| !at.contains(&s) || layer_done(l));
    if v["local"] == true {
        for (index, (&layer, (_, at))) in layers.iter().enumerate().filter(|(_, (&l, _))| !layer_done(l)).take(most) {
            let r = job.squeeze(layer, index, at)?;
            println!("layer {layer}: {:.2} GB in {} s, loss {} {}", r["bytes"].as_f64().unwrap_or(0.0) / 1e9, r["seconds"], r["loss"], r["formats"]);
        }
        return Ok(());
    }
    // Everything a started layer needs comes first, so a short run ends with whole layers.
    let todo: Vec<usize> = (0..source.shards.len()).filter(|&s| !finished(s)).take(most).collect();
    println!("{} of {} files to go", todo.len(), source.shards.len());
    let (stop, begin) = (AtomicBool::new(false), Instant::now());
    let here = |s: usize| tmp.join(&source.shards[s].name).exists();
    let (sent, got) = std::sync::mpsc::channel::<io::Result<usize>>();
    thread::scope(|scope| {
        scope.spawn(|| {
            let sent = sent;
            for &s in &todo {
                while !stop.load(Ordering::Relaxed) && (0..source.shards.len()).filter(|&s| here(s)).count() >= AT_ONCE {
                    thread::sleep(Duration::from_secs(2));
                }
                if stop.load(Ordering::Relaxed) {
                    return;
                }
                let room = free_disk(dir).ok_or_else(|| bad("free space is unknown")).and_then(|free| match free > RESERVE + source.shards[s].size {
                    true => Ok(()),
                    false => Err(bad(format!("only {:.0} GB free: stopped before the disk is full", free as f64 / 1e9))),
                });
                let start = Instant::now();
                let result = if here(s) { Ok(()) } else { room.and_then(|()| download(&source, &source.shards[s], &tmp)) };
                let failed = result.is_err();
                if !failed {
                    println!("fetched {} in {} s, SHA-256 right", source.shards[s].name, start.elapsed().as_secs());
                }
                if sent.send(result.map(|()| s)).is_err() || failed {
                    return;
                }
            }
        });
        let work = || -> io::Result<()> {
            for s in &got {
                let s = s?;
                for (index, (&layer, (_, at))) in layers.iter().enumerate() {
                    if at.contains(&s) && !layer_done(layer) && at.iter().all(|&s| here(s)) {
                        let r = job.squeeze(layer, index, at)?;
                        println!("layer {layer}: {:.2} GB in {} s, loss {} {}", r["bytes"].as_f64().unwrap_or(0.0) / 1e9, r["seconds"], r["loss"], r["formats"]);
                    }
                }
                if !rest(s).exists() {
                    job.keep_rest(s, &rest(s))?;
                }
                for s in (0..source.shards.len()).filter(|&s| here(s) && finished(s)) {
                    fs::remove_file(tmp.join(&source.shards[s].name))?;
                }
                let done = layers.keys().filter(|&&l| layer_done(l)).count();
                println!("{done} of {} layers done, {:.1} h", layers.len(), begin.elapsed().as_secs_f64() / 3600.0);
            }
            Ok(())
        };
        let result = work();
        stop.store(true, Ordering::Relaxed);
        drop(got);
        result
    })
}

fn check(dir: &Path) -> io::Result<()> {
    let mut wrong = 0;
    let mut files: Vec<PathBuf> = fs::read_dir(dir)?.filter_map(|e| Some(e.ok()?.path())).collect();
    files.retain(|p| p.extension().is_some_and(|e| e == "json") && p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("layer-")));
    files.sort();
    for f in &files {
        let right = digest(&f.with_extension("gguf")).is_ok_and(|d| read_json(f).is_ok_and(|r| r["sha256"] == d));
        if !right {
            println!("{} is damaged", f.with_extension("gguf").display());
            wrong += 1;
        }
    }
    println!("{} layers read, {wrong} damaged", files.len());
    if wrong == 0 { Ok(()) } else { Err(bad("damaged layers")) }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let text: Vec<&str> = args.iter().map(String::as_str).collect();
    let option = |name: &str, usual: usize| text.iter().position(|a| *a == name).and_then(|i| text.get(i + 1)?.parse().ok()).unwrap_or(usual);
    let result = match text.as_slice() {
        ["plan", repo, dir, sizes @ ..] if !sizes.is_empty() => match sizes.iter().map(|s| s.parse()).collect::<Result<Vec<f64>, _>>() {
            Ok(sizes) => plan(repo, Path::new(dir), &sizes),
            Err(e) => Err(bad(e.to_string())),
        },
        ["run", dir, ..] => run(Path::new(dir), option("--threads", 8), option("--shards", usize::MAX)),
        ["local", model, frame, dir, sizes @ ..] if !sizes.is_empty() => match sizes.iter().map(|s| s.parse()).collect::<Result<Vec<f64>, _>>() {
            Ok(sizes) => plan_local(model, frame, Path::new(dir), &sizes),
            Err(e) => Err(bad(e.to_string())),
        },
        ["trial", dir, frame, size, out, ..] => trial(Path::new(dir), Path::new(frame), size, Path::new(out), option("--threads", 8)),
        ["pack", dir, frame, size, out] => pack(Path::new(dir), Path::new(frame), size, Path::new(out)),
        ["check", dir] => check(Path::new(dir)),
        _ => Err(bad("usage: ojon_stream plan ORG/MODEL DIR GB... | run DIR [--threads N] [--shards N] | check DIR | local MODEL FRAME DIR GB... | trial DIR FRAME GB OUT | pack DIR FRAME GB OUT")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iq4_xs_lies_as_ggml_lays_it() {
        let mut b = [0u8; 136];
        b[..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        // Scales 33 for the first 32 numbers and 34 for the next, less 32.
        b[2..4].copy_from_slice(&0b1010u16.to_le_bytes());
        b[4] = 0x21;
        b[8] = 0xF0;
        b[24] = 0x8F;
        let x = iq4_xs(&b);
        assert_eq!((x.len(), x[0], x[1], x[16], x[32], x[48]), (256, -127.0, -127.0, 113.0, 226.0, 2.0));
    }

    #[test]
    fn q8_0_gives_the_numbers_back() {
        let x: [f32; 32] = std::array::from_fn(|i| (i as f32 - 11.0) * 0.01);
        let mut b = [0u8; 34];
        q8_0(&x, &mut b);
        let scale = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        assert!(x.iter().zip(&b[2..]).all(|(x, &q)| (x - scale * f32::from(q as i8)).abs() <= 0.51 * scale));
    }
}
