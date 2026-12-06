//! Native streaming BF16 embedding compression for ComfyUI's INT8 row lookup.
//! Explicit tensor names only; retain all other tensors and metadata exactly.
use serde_json::{json, Map, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    env,
    fs::{self, File, OpenOptions},
    io::{self, BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn fail<T>(s: &str) -> Result<T> {
    Err(io::Error::new(io::ErrorKind::InvalidData, s).into())
}
#[derive(Clone)]
struct Entry {
    name: String,
    value: Value,
    start: u64,
    end: u64,
}
fn add(
    h: &mut Map<String, Value>,
    name: &str,
    dtype: &str,
    shape: Value,
    bytes: u64,
    pos: &mut u64,
) -> Result<()> {
    let end = pos.checked_add(bytes).ok_or("output length overflow")?;
    if h.insert(
        name.into(),
        json!({"dtype":dtype,"shape":shape,"data_offsets":[*pos,end]}),
    )
    .is_some()
    {
        return fail("output tensor name collision");
    }
    *pos = end;
    Ok(())
}
fn quant_row(raw: &[u8], packed: &mut [u8]) -> Result<(f32, f64, f64, f64)> {
    if raw.len() != packed.len() * 2 {
        return fail("row length mismatch");
    }
    let mut max = 0.0f32;
    for pair in raw.as_chunks::<2>().0 {
        let x = f32::from_bits((u16::from_le_bytes([pair[0], pair[1]]) as u32) << 16);
        if !x.is_finite() {
            return fail("nonfinite BF16 source");
        }
        max = max.max(x.abs());
    }
    let scale = if max == 0.0 {
        1.0
    } else {
        (max / 127.0).max(f32::MIN_POSITIVE)
    };
    let (mut norm, mut error, mut worst) = (0.0f64, 0.0f64, 0.0f64);
    for (pair, q) in raw.as_chunks::<2>().0.iter().zip(packed) {
        let x = f32::from_bits((u16::from_le_bytes([pair[0], pair[1]]) as u32) << 16);
        let code = (x / scale).round().clamp(-127.0, 127.0) as i8;
        *q = code as u8;
        let d = f64::from(x) - f64::from(code) * f64::from(scale);
        norm += f64::from(x) * f64::from(x);
        error += d * d;
        worst = worst.max(d.abs());
    }
    Ok((scale, norm, error, worst))
}
fn run(source: &Path, dest: &Path, names: &BTreeSet<String>) -> Result<Value> {
    if dest.exists() {
        return fail("destination exists");
    }
    let tmp = dest.with_extension("safetensors.partial");
    if tmp.exists() {
        return fail("partial output exists");
    }
    let mut src = File::open(source)?;
    let total = src.metadata()?.len();
    let mut l = [0u8; 8];
    src.read_exact(&mut l)?;
    let hl = u64::from_le_bytes(l);
    if !(2..=16 * 1024 * 1024).contains(&hl) || hl > total.saturating_sub(8) {
        return fail("bad header length");
    }
    let mut raw = vec![0; hl as usize];
    src.read_exact(&mut raw)?;
    let base = 8 + hl;
    let mut header: Map<String, Value> = serde_json::from_slice(&raw)?;
    let metadata = header.remove("__metadata__");
    let mut entries = Vec::new();
    for (name, value) in header {
        let offsets = value["data_offsets"].as_array().ok_or("invalid offsets")?;
        if offsets.len() != 2 {
            return fail("bad offsets");
        }
        let start = offsets[0].as_u64().ok_or("invalid start")?;
        let end = offsets[1].as_u64().ok_or("invalid end")?;
        if start > end || end > total - base {
            return fail("range outside file");
        }
        entries.push(Entry {
            name,
            value,
            start,
            end,
        });
    }
    entries.sort_by_key(|e| e.start);
    let mut last = 0;
    for e in &entries {
        if e.start != last {
            return fail("non-contiguous source ranges");
        }
        last = e.end;
    }
    if last != total - base {
        return fail("unaccounted source bytes");
    }
    let existing: BTreeSet<String> = entries.iter().map(|e| e.name.clone()).collect();
    if names.is_empty() || !names.is_subset(&existing) {
        return fail("selected tensor absent");
    }
    let marker = br#"{"format":"int8_tensorwise","convrot":false}"#;
    let mut h = Map::new();
    if let Some(m) = metadata {
        h.insert("__metadata__".into(), m);
    }
    let mut pos = 0u64;
    let mut shapes = BTreeMap::new();
    for e in &entries {
        if names.contains(&e.name) {
            let shape = e.value["shape"].as_array().ok_or("invalid shape")?;
            if shape.len() != 2
                || e.value["dtype"] != "BF16"
                || !e.name.ends_with(".embed_tokens.weight")
            {
                return fail("only explicit BF16 token embedding matrices admitted");
            }
            let n = shape[0].as_u64().ok_or("rows")?;
            let k = shape[1].as_u64().ok_or("width")?;
            if n == 0
                || n > 1_000_000
                || k == 0
                || k > 32768
                || n.checked_mul(k).and_then(|x| x.checked_mul(2)) != Some(e.end - e.start)
            {
                return fail("invalid BF16 geometry");
            }
            let prefix = e.name.strip_suffix(".weight").ok_or("bad name")?;
            for suffix in [".weight_scale", ".comfy_quant"] {
                if existing.contains(&format!("{prefix}{suffix}")) {
                    return fail("source already has quant data");
                }
            }
            add(&mut h, &e.name, "I8", json!([n, k]), n * k, &mut pos)?;
            add(
                &mut h,
                &format!("{prefix}.weight_scale"),
                "F32",
                json!([n, 1]),
                n * 4,
                &mut pos,
            )?;
            add(
                &mut h,
                &format!("{prefix}.comfy_quant"),
                "U8",
                json!([marker.len()]),
                marker.len() as u64,
                &mut pos,
            )?;
            shapes.insert(e.name.clone(), (n as usize, k as usize));
        } else {
            let mut v = e.value.clone();
            let end = pos
                .checked_add(e.end - e.start)
                .ok_or("output length overflow")?;
            v["data_offsets"] = json!([pos, end]);
            pos = end;
            if h.insert(e.name.clone(), v).is_some() {
                return fail("duplicate output tensor");
            }
        }
    }
    let mut out_header = serde_json::to_vec(&h)?;
    while out_header.len() % 8 != 0 {
        out_header.push(b' ');
    }
    let expected = (8 + out_header.len() as u64)
        .checked_add(pos)
        .ok_or("output length overflow")?;
    let f = OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    let result = (|| -> Result<Value> {
        let mut out = BufWriter::with_capacity(1024 * 1024, f);
        out.write_all(&(out_header.len() as u64).to_le_bytes())?;
        out.write_all(&out_header)?;
        let mut receipt = Vec::new();
        let mut copy_buf = vec![0u8; 1024 * 1024];
        for e in &entries {
            src.seek(SeekFrom::Start(base + e.start))?;
            if let Some(&(n, k)) = shapes.get(&e.name) {
                let mut row = vec![0u8; k * 2];
                let mut packed = vec![0u8; k];
                let mut scales = Vec::with_capacity(n);
                let (mut norm, mut error, mut worst) = (0.0f64, 0.0f64, 0.0f64);
                for _ in 0..n {
                    src.read_exact(&mut row)?;
                    let (s, a, b, c) = quant_row(&row, &mut packed)?;
                    out.write_all(&packed)?;
                    scales.push(s);
                    norm += a;
                    error += b;
                    worst = worst.max(c);
                }
                let rel = if norm == 0.0 {
                    0.0
                } else {
                    (error / norm).sqrt()
                };
                if !rel.is_finite() || rel > 0.02 {
                    return fail("embedding weight relative L2 gate failed");
                }
                for s in scales {
                    out.write_all(&s.to_le_bytes())?;
                }
                out.write_all(marker)?;
                receipt.push(
                    json!({"tensor":e.name,"rows":n,"width":k,"relative_l2":rel,"max_abs":worst}),
                );
            } else {
                let mut left = e.end - e.start;
                while left > 0 {
                    let n = left.min(copy_buf.len() as u64) as usize;
                    src.read_exact(&mut copy_buf[..n])?;
                    out.write_all(&copy_buf[..n])?;
                    left -= n as u64;
                }
            }
        }
        out.flush()?;
        out.get_ref().sync_all()?;
        if out.get_ref().metadata()?.len() != expected {
            return fail("output size mismatch");
        }
        drop(out);
        // No-overwrite publication. MoveFileW does not replace an existing target.
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            #[link(name = "kernel32")]
            extern "system" {
                fn MoveFileW(old: *const u16, new: *const u16) -> i32;
            }
            let old: Vec<u16> = tmp
                .as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            let new: Vec<u16> = dest
                .as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            if unsafe { MoveFileW(old.as_ptr(), new.as_ptr()) } == 0 {
                return Err(io::Error::last_os_error().into());
            }
        }
        #[cfg(not(windows))]
        {
            fs::hard_link(&tmp, dest)?;
            fs::remove_file(&tmp)?;
        }
        Ok(
            json!({"schema":"ojon.encoder_embedding_int8.v1","source":source,"output":dest,"source_bytes":total,
    "output_bytes":expected,"tensors":receipt,"runtime_verified":false,"scope":"weight reconstruction only; all other tensors copied"}),
        )
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}
fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() != 5 || args[4] != "--confirm" {
        eprintln!("Usage: ojon_encoder_int8 <source> <new-output> <comma-separated-embedding-weight-names> --confirm");
        std::process::exit(2)
    }
    let names = args[3].split(',').map(str::to_owned).collect();
    match run(Path::new(&args[1]), Path::new(&args[2]), &names) {
        Ok(r) => println!("{}", serde_json::to_string_pretty(&r).unwrap()),
        Err(e) => {
            eprintln!("Encoder INT8: {e}");
            std::process::exit(1)
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    const EMB: &str = "text.embed_tokens.weight";

    struct Fixture(std::path::PathBuf);
    impl Fixture {
        fn new() -> Self {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "ojon-encoder-int8-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn checkpoint(path: &Path, nonfinite: bool) -> Vec<u8> {
        let (n, k) = (32usize, 256usize);
        let embedding: Vec<u8> = (0..n * k)
            .flat_map(|i| {
                let v = if nonfinite && i == n * k - 1 {
                    f32::NAN
                } else {
                    ((i * 37 % 257) as f32 - 128.0) / 128.0
                };
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        let header = json!({
            "__metadata__":{"format":"pt","fixture":"retained"},
            EMB: {"dtype":"BF16","shape":[n,k],"data_offsets":[0,embedding.len()]},
            "other.weight":{"dtype":"F32","shape":[2],"data_offsets":[embedding.len(),embedding.len()+8]}
        });
        let mut h = serde_json::to_vec(&header).unwrap();
        while !h.len().is_multiple_of(8) {
            h.push(b' ');
        }
        let mut bytes = (h.len() as u64).to_le_bytes().to_vec();
        bytes.extend(h);
        bytes.extend(embedding);
        bytes.extend([0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0xc0]);
        fs::write(path, &bytes).unwrap();
        bytes
    }
    fn parse(bytes: &[u8]) -> (Value, &[u8]) {
        let end = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        (
            serde_json::from_slice(&bytes[8..end]).unwrap(),
            &bytes[end..],
        )
    }
    fn tensor<'a>(header: &Value, data: &'a [u8], name: &str) -> &'a [u8] {
        let range = &header[name]["data_offsets"];
        &data[range[0].as_u64().unwrap() as usize..range[1].as_u64().unwrap() as usize]
    }

    #[test]
    fn complete_checkpoint_preserves_unselected_data_and_decodes() {
        let f = Fixture::new();
        let src = f.0.join("source.safetensors");
        let dst = f.0.join("candidate.safetensors");
        let original = checkpoint(&src, false);
        let names = BTreeSet::from([EMB.to_owned()]);
        let receipt = run(&src, &dst, &names).unwrap();
        let packed = fs::read(&dst).unwrap();
        assert!(packed.len() < original.len());
        assert_eq!(receipt["output_bytes"].as_u64(), Some(packed.len() as u64));
        assert_eq!(receipt["runtime_verified"], false);
        let (a, ad) = parse(&original);
        let (b, bd) = parse(&packed);
        assert_eq!(a["__metadata__"], b["__metadata__"]);
        assert_eq!(b[EMB]["dtype"], "I8");
        assert_eq!(b[EMB]["shape"], a[EMB]["shape"]);
        assert_eq!(
            tensor(&a, ad, "other.weight"),
            tensor(&b, bd, "other.weight")
        );
        let codes = tensor(&b, bd, EMB);
        let scales = tensor(&b, bd, "text.embed_tokens.weight_scale");
        let marker: Value =
            serde_json::from_slice(tensor(&b, bd, "text.embed_tokens.comfy_quant")).unwrap();
        assert_eq!(marker, json!({"format":"int8_tensorwise","convrot":false}));
        let weights = tensor(&a, ad, EMB);
        let (mut energy, mut error) = (0.0f64, 0.0f64);
        for (i, (raw, &code)) in weights.as_chunks::<2>().0.iter().zip(codes).enumerate() {
            let scale = f32::from_le_bytes(scales.as_chunks::<4>().0[i / 256]);
            let x = f64::from(f32::from_bits(u32::from(u16::from_le_bytes(*raw)) << 16));
            let y = f64::from(code as i8) * f64::from(scale);
            energy += x * x;
            error += (x - y).powi(2);
        }
        assert!((error / energy).sqrt() < 0.01);
        assert_eq!(fs::read(&src).unwrap(), original);
        assert!(run(&src, &dst, &names).is_err());
        assert_eq!(fs::read(&dst).unwrap(), packed);
        assert!(!dst.with_extension("safetensors.partial").exists());
    }

    #[test]
    fn failed_checkpoint_conversion_never_publishes() {
        let f = Fixture::new();
        let src = f.0.join("source.safetensors");
        let dst = f.0.join("candidate.safetensors");
        let original = checkpoint(&src, true);
        let names = BTreeSet::from([EMB.to_owned()]);
        assert!(run(&src, &dst, &names).is_err());
        assert!(!dst.exists());
        assert!(!dst.with_extension("safetensors.partial").exists());
        assert_eq!(fs::read(&src).unwrap(), original);
        assert!(run(&src, &dst, &BTreeSet::from(["other.weight".to_owned()])).is_err());
        assert!(!dst.exists());
    }

    #[test]
    fn row_accuracy() {
        let raw: Vec<u8> = [0.0f32, -1., 0.5, 0.25]
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let mut out = [0; 4];
        let (s, n, e, _) = quant_row(&raw, &mut out).unwrap();
        assert_eq!(out[1] as i8, -127);
        assert!((s - 1. / 127.).abs() < 1e-7);
        assert!((e / n).sqrt() < 0.01);
    }
    #[test]
    fn zero_and_nan() {
        let mut out = [0; 2];
        assert_eq!(quant_row(&[0; 4], &mut out).unwrap().1, 0.);
        assert!(quant_row(&[0xc0, 0x7f, 0, 0], &mut out).is_err());
    }
}
