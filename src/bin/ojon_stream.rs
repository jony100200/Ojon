//! ojon_stream plan ORG/MODEL DIR GB [GB...]     read the headers of a model on Hugging Face and share out the bits
//! ojon_stream run DIR [--threads N] [--shards N] fetch, squeeze, check and delete, one file after another
//! ojon_stream check DIR                         read every finished layer again and compare it with its record
//!
//! Squeezes a mixture-of-experts model that is too large to keep: at no time are more than three of its files here.
//! DIR/work holds importance matrices (*.imatrix.gguf); they tell how often each expert is used and which inputs
//! matter. Busy experts get more bits. One pass makes every size asked for: an expert is stored once for each format
//! some size wants. Routed experts go to DIR/layer-NN.gguf (blk.N.ffn_{gate,up,down}_exps.FORMAT and the expert
//! numbers in blk.N.experts.FORMAT); all other tensors are kept as they are in DIR/rest-NNNNN.safetensors.
//! A stopped run goes on where it was. Needs `curl`.
use ojon_backend::core::resource::free_disk;
use ojon_backend::gguf::{inspect_gguf, inspect_gguf_tensors};
use ojon_backend::quant::codebook::{decode_row, encode_row, Book};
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
    let (source, matrices) = (Source::open(&v)?, matrices(dir)?);
    let layers = source.layers();
    let is_expert = |n: &str| expert_of(n).is_some();
    let rest: f64 = source.tensors.iter().filter(|(n, _)| !is_expert(n)).map(|(_, t)| t.bytes as f64).sum();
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

/// One expert matrix as numbers: FP8 with a scale for every tile, or plain BF16.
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
    let source = Source::open(&read_json(&dir.join("work/source.json"))?)?;
    let plan = read_json(&dir.join("plan.json"))?;
    if plan["formats"] != json!(FORMATS.map(|f| f.0)) {
        return Err(bad("plan.json was made by another version"));
    }
    let layers = source.layers();
    let mut sizes = Vec::new();
    for (name, all) in plan["sizes"].as_object().ok_or_else(|| bad("plan: sizes"))? {
        let mut digits = all.as_str().unwrap_or_default().bytes().map(|b| usize::from(b - b'0'));
        let per_layer: Vec<Vec<usize>> = layers.values().map(|(n, _)| digits.by_ref().take(*n).collect()).collect();
        if digits.next().is_some() || per_layer.iter().zip(layers.values()).any(|(p, (n, _))| p.len() != *n) {
            return Err(bad("plan.json does not fit the model"));
        }
        sizes.push((name.clone(), per_layer));
    }
    let job = Job { dir, source: &source, sizes, matrices: matrices(dir)?, threads };
    let tmp = dir.join("work");
    let layer_done = |l: usize| dir.join(format!("layer-{l:02}.json")).exists();
    let rest = |s: usize| dir.join(format!("rest-{:05}.safetensors", s + 1));
    let finished = |s: usize| rest(s).exists() && layers.iter().all(|(&l, (_, at))| !at.contains(&s) || layer_done(l));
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
        ["check", dir] => check(Path::new(dir)),
        _ => Err(bad("usage: ojon_stream plan ORG/MODEL DIR GB... | run DIR [--threads N] [--shards N] | check DIR")),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
