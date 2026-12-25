//! ojon_pooled_experts MODEL-00001-of-N.gguf RECORDINGS OUT_DIR q2|q3 FIRST-LAST [--experts N] [--threads N]
//!     [--check TOKENS] [--split-count N]
//! Rounds the routed experts (gate, up, down) of a latent mixture-of-experts model to Q2_K / Q3_K with statistics
//! pooled over the layer (quant::pooled) and writes one GGUF shard per layer. The model is only read.
//! RECORDINGS holds L<layer>.bin: records of {i32 tokens, i32 n, i32 k}, f16 x[tokens][n], u16 expert[tokens][k],
//! f32 weight[tokens][k]. The last --check tokens (2048) are kept out of the statistics and only used to report the
//! error of the layer's output. --experts N does the first N experts and writes nothing: a quick check.
use ojon_backend::gguf::{inspect_gguf, inspect_gguf_tensors};
use ojon_backend::quant::kquant::f16_to_f32;
use ojon_backend::quant::pooled::{dot, gram, quantize, Factor, LowBit, Pool};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

const KINDS: [&str; 3] = ["gate", "up", "down"];
/// Tokens passed through every expert for the shared statistics behind its nonlinearity.
const BORROWED: usize = 6144;

fn bad(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, m.into())
}

struct Tensor {
    file: PathBuf,
    at: u64,
    kind: u32,
    shape: Vec<u64>,
}

/// Tensor table of a split model, from the path of its first file.
fn open_model(first: &Path) -> io::Result<BTreeMap<String, Tensor>> {
    let name = first.file_name().and_then(|n| n.to_str()).ok_or_else(|| bad("model file name"))?;
    let parts: Vec<PathBuf> = match name.rsplit_once("-00001-of-") {
        Some((stem, rest)) => {
            let n: usize = rest.trim_end_matches(".gguf").parse().map_err(|_| bad("split count in file name"))?;
            (1..=n).map(|i| first.with_file_name(format!("{stem}-{i:05}-of-{rest}"))).collect()
        }
        None => vec![first.to_owned()],
    };
    let mut all = BTreeMap::new();
    for file in parts {
        let base = inspect_gguf(&file)?.data_offset;
        for t in inspect_gguf_tensors(&file)? {
            let mut shape = t.shape.to_vec();
            while shape.len() > 1 && shape.last() == Some(&1) {
                shape.pop();
            }
            all.insert(t.name.clone(), Tensor { file: file.clone(), at: base + t.relative_offset, kind: t.storage_type, shape });
        }
    }
    Ok(all)
}

impl Tensor {
    /// Matrix `e` along the last dimension of a 3-D tensor (or the whole 2-D tensor), decoded to f32.
    fn matrix(&self, e: usize) -> io::Result<Vec<f32>> {
        let values = (self.shape[0] * self.shape[1]) as usize;
        let bytes = match self.kind {
            0 => 4 * values,
            1 | 30 => 2 * values,
            8 => values / 32 * 34,
            t => return Err(bad(format!("source type {t} not supported (F32, F16, BF16, Q8_0)"))),
        };
        let mut raw = vec![0u8; bytes];
        let mut f = File::open(&self.file)?;
        f.seek(SeekFrom::Start(self.at + (e * bytes) as u64))?;
        f.read_exact(&mut raw)?;
        let u16s = |f: fn(u16) -> f32| raw.as_chunks::<2>().0.iter().map(|b| f(u16::from_le_bytes([b[0], b[1]]))).collect();
        Ok(match self.kind {
            0 => raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            1 => u16s(f16_to_f32),
            30 => u16s(|v| f32::from_bits(u32::from(v) << 16)),
            _ => raw
                .as_chunks::<34>().0.iter()
                .flat_map(|b| {
                    let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
                    b[2..].iter().map(move |&v| f32::from(v as i8) * d)
                })
                .collect(),
        })
    }
}

struct Recording {
    n: usize,
    x: Vec<f32>,
    /// Per expert: (token, routing weight).
    seen: Vec<Vec<(u32, f32)>>,
}

fn read_recording(path: &Path, experts: usize) -> io::Result<Recording> {
    let raw = fs::read(path)?;
    let (mut p, mut out) = (0, Recording { n: 0, x: Vec::new(), seen: vec![Vec::new(); experts] });
    while p < raw.len() {
        let mut take = |len: usize| {
            p += len;
            raw.get(p - len..p).ok_or_else(|| bad("recording is cut off"))
        };
        let head: Vec<usize> = take(12)?.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize).collect();
        let (count, k) = (head[0], head[2]);
        let first = out.x.len().checked_div(out.n).unwrap_or(0);
        out.n = head[1];
        out.x.extend(take(2 * count * out.n)?.as_chunks::<2>().0.iter().map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))));
        let ids = take(2 * count * k)?;
        for (i, (id, w)) in ids.as_chunks::<2>().0.iter().zip(take(4 * count * k)?.as_chunks::<4>().0.iter()).enumerate() {
            let e = usize::from(u16::from_le_bytes([id[0], id[1]]));
            let w = f32::from_le_bytes([w[0], w[1], w[2], w[3]]);
            out.seen.get_mut(e).ok_or_else(|| bad("expert id out of range"))?.push(((first + i / k) as u32, w));
        }
    }
    Ok(out)
}

/// The experts' clamped SwiGLU, `x` = tokens × n.
fn hidden(x: &[f32], gate: &[f32], up: &[f32], n: usize) -> Vec<f32> {
    let mut z = vec![0.0f32; x.len()];
    for (x, z) in x.chunks(32 * n).zip(z.chunks_mut(32 * n)) {
        for j in 0..n {
            for (x, z) in x.chunks_exact(n).zip(z.chunks_exact_mut(n)) {
                let g = dot(x, &gate[j * n..][..n]);
                z[j] = (g / (1.0 + (-g).exp())).min(10.0) * dot(x, &up[j * n..][..n]).clamp(-10.0, 10.0);
            }
        }
    }
    z
}

fn times(z: &[f32], m: &[f32], n: usize) -> Vec<f32> {
    z.chunks_exact(n).flat_map(|z| m.chunks_exact(n).map(move |m| dot(z, m))).collect()
}

fn gather(x: &[f32], n: usize, seen: &[(u32, f32)]) -> (Vec<f32>, Vec<f32>) {
    (seen.iter().flat_map(|(t, _)| x[*t as usize * n..][..n].iter().copied()).collect(), seen.iter().map(|s| s.1).collect())
}

/// Minimal GGUF v3 shard: split keys, then the tensors in order.
fn write_shard(path: &Path, arch: &str, split: (u16, u16, i32), tensors: &[(String, Vec<u64>, u32, Vec<u8>)]) -> io::Result<()> {
    let mut head = b"GGUF".to_vec();
    head.extend(3u32.to_le_bytes());
    head.extend((tensors.len() as u64).to_le_bytes());
    head.extend(4u64.to_le_bytes());
    let text = |h: &mut Vec<u8>, s: &str| {
        h.extend((s.len() as u64).to_le_bytes());
        h.extend(s.as_bytes());
    };
    let mut key = |name: &str, kind: u32, value: &dyn Fn(&mut Vec<u8>)| {
        text(&mut head, name);
        head.extend(kind.to_le_bytes());
        value(&mut head);
    };
    key("general.architecture", 8, &|h| text(h, arch));
    key("split.no", 2, &|h| h.extend(split.0.to_le_bytes()));
    key("split.count", 2, &|h| h.extend(split.1.to_le_bytes()));
    key("split.tensors.count", 5, &|h| h.extend(split.2.to_le_bytes()));
    let mut at = 0u64;
    for (name, shape, kind, data) in tensors {
        text(&mut head, name);
        head.extend((shape.len() as u32).to_le_bytes());
        shape.iter().for_each(|d| head.extend(d.to_le_bytes()));
        head.extend(kind.to_le_bytes());
        head.extend(at.to_le_bytes());
        at += (data.len() as u64).next_multiple_of(32);
    }
    head.resize(head.len().next_multiple_of(32), 0);
    let part = path.with_extension("part");
    let mut w = BufWriter::new(File::create(&part)?);
    w.write_all(&head)?;
    for (.., data) in tensors {
        w.write_all(data)?;
        w.write_all(&[0u8; 32][..data.len().next_multiple_of(32) - data.len()])?;
    }
    w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
    fs::rename(part, path)
}

struct Job {
    kind: LowBit,
    limit: usize,
    threads: usize,
    check: usize,
    split_count: u16,
    architecture: String,
}

fn layer(model: &BTreeMap<String, Tensor>, rec: &Path, out: &Path, il: usize, job: &Job) -> io::Result<()> {
    let start = Instant::now();
    let find = |name: String| model.get(&name).ok_or_else(|| bad(format!("{name} is not in the model")));
    let t = KINDS.iter().map(|k| find(format!("blk.{il}.ffn_{k}_exps.weight"))).collect::<io::Result<Vec<_>>>()?;
    let (n, experts) = (t[0].shape[0] as usize, t[0].shape[2] as usize);
    let back = find(format!("blk.{il}.ffn_routed_up.weight"))?;
    if t.iter().any(|x| x.shape != t[0].shape) || t[0].shape[1] as usize != n || back.shape[0] as usize != n {
        return Err(bad("only square expert matrices with a shared output matrix are supported"));
    }
    let r = read_recording(&rec.join(format!("L{il}.bin")), experts)?;
    let tokens = r.x.len() / n;
    if r.n != n || tokens <= job.check {
        return Err(bad("the recording does not fit this model"));
    }
    let train = tokens - job.check;
    let shared = gram(&r.x[..train * n], n, &[]);
    let borrowed: Vec<f32> = (0..BORROWED.min(train)).flat_map(|i| r.x[i * train / BORROWED.min(train) * n..][..n].iter().copied()).collect();
    let bytes = n * n / 256 * job.kind.block_bytes();
    let count = job.limit.min(experts);
    let data: Vec<Mutex<Vec<u8>>> = KINDS.iter().map(|_| Mutex::new(vec![0u8; bytes * count])).collect();
    let sums = Mutex::new((vec![0.0f32; job.check * n], vec![0.0f32; job.check * n]));
    let next = AtomicUsize::new(0);
    let work = || -> io::Result<()> {
        loop {
            let e = next.fetch_add(1, Ordering::Relaxed);
            if e >= count {
                return Ok(());
            }
            let (mut w, u, d) = (t[0].matrix(e)?, t[1].matrix(e)?, t[2].matrix(e)?);
            w.extend(&u);
            let (own, test): (Vec<_>, Vec<_>) = r.seen[e].iter().partition(|s| (s.0 as usize) < train);
            let (x, weight) = gather(&r.x, n, &own);
            let f = Factor::new(&Pool::INPUT.blend(&shared, &gram(&x, n, &weight), own.len(), n), n);
            let mut q = vec![0u8; 2 * bytes];
            let wq = quantize(job.kind, &w, &f, &mut q);
            let (g, u) = w.split_at(n * n);
            let hb = gram(&hidden(&borrowed, g, u, n), n, &[]);
            let f = Factor::new(&Pool::HIDDEN.blend(&hb, &gram(&hidden(&x, g, u, n), n, &weight), own.len(), n), n);
            let mut qd = vec![0u8; bytes];
            let dq = quantize(job.kind, &d, &f, &mut qd);
            for (all, part) in data.iter().zip([&q[..bytes], &q[bytes..], &qd]) {
                all.lock().expect("lock")[e * bytes..][..bytes].copy_from_slice(part);
            }
            let (x, _) = gather(&r.x, n, &test);
            let (y, yq) = (times(&hidden(&x, g, u, n), &d, n), times(&hidden(&x, &wq[..n * n], &wq[n * n..], n), &dq, n));
            let mut s = sums.lock().expect("lock");
            for (i, (token, weight)) in test.iter().enumerate() {
                let at = (*token as usize - train) * n;
                s.0[at..at + n].iter_mut().zip(&y[i * n..]).for_each(|(s, y)| *s += weight * y);
                s.1[at..at + n].iter_mut().zip(&yq[i * n..]).for_each(|(s, y)| *s += weight * y);
            }
        }
    };
    std::thread::scope(|s| {
        let all: Vec<_> = (0..job.threads).map(|_| s.spawn(work)).collect();
        all.into_iter().try_for_each(|h| h.join().map_err(|_| io::Error::other("a worker stopped"))?)
    })?;
    let (y, yq) = sums.into_inner().expect("lock");
    let p = back.matrix(0)?;
    let (y, yq) = (times(&y, &p, n), times(&yq, &p, n));
    let error = y.iter().zip(&yq).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>() / y.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>();
    println!("L{il} pooled {:?}: layer output error {error:.4}, {count} experts, {:.0} s", job.kind, start.elapsed().as_secs_f32());
    if count == experts {
        let tensors: Vec<_> = KINDS.iter().zip(data).map(|(k, d)| (format!("blk.{il}.ffn_{k}_exps.weight"), t[0].shape.clone(), job.kind.ggml_type(), d.into_inner().expect("lock"))).collect();
        write_shard(&out.join(format!("experts_L{il}.gguf")), &job.architecture, (il as u16 + 1, job.split_count, model.len() as i32), &tensors)?;
    }
    Ok(())
}

fn run() -> io::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let usage = || bad("usage: MODEL-00001-of-N.gguf RECORDINGS OUT_DIR q2|q3 FIRST-LAST [--experts N] [--threads N] [--check TOKENS] [--split-count N]");
    if a.len() < 5 {
        return Err(usage());
    }
    let option = |name: &str, default: usize| -> io::Result<usize> {
        a.iter().position(|x| x == name).map_or(Ok(default), |i| a.get(i + 1).and_then(|v| v.parse().ok()).ok_or_else(usage))
    };
    let kind = match a[3].as_str() {
        "q2" => LowBit::Q2K,
        "q3" => LowBit::Q3K,
        _ => return Err(usage()),
    };
    let (first, last) = a[4].split_once('-').and_then(|(a, b)| Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?))).ok_or_else(usage)?;
    let cores = std::thread::available_parallelism().map_or(4, |c| c.get());
    let architecture = inspect_gguf(Path::new(&a[0]))?.architecture.ok_or_else(|| bad("the first file names no architecture"))?;
    let job = Job { kind, limit: option("--experts", usize::MAX)?, threads: option("--threads", cores.div_ceil(2))?, check: option("--check", 2048)?, split_count: option("--split-count", last + 4)? as u16, architecture };
    let model = open_model(Path::new(&a[0]))?;
    let out = Path::new(&a[2]);
    fs::create_dir_all(out)?;
    for il in first..=last {
        if !out.join(format!("experts_L{il}.gguf")).exists() {
            layer(&model, Path::new(&a[1]), out, il, &job)?;
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ojon_pooled_experts: {e}");
            ExitCode::FAILURE
        }
    }
}
