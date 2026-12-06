//! Experimental INT8 codec with independently readable 4/6/8-bit
//! prefixes. Offset-binary coding keeps all signed INT8 values lossless at 8.
//! Lower precisions use centroids fitted only on training rows. This is a
//! weight-domain prototype, not a trained multi-precision model or runtime format.
use super::{int8_source::Int8Source, stream::ErrorStats};
use crate::models::weight_patch::read_safetensors_header;
use serde_json::{json, Value};
use std::{fs::File, io, path::Path};

fn invalid(m: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, m.into())
}

#[derive(Clone, Copy, Debug)]
pub enum Precision {
    Four,
    Six,
    Eight,
}
impl Precision {
    fn bits(self) -> usize {
        match self {
            Self::Four => 4,
            Self::Six => 6,
            Self::Eight => 8,
        }
    }
}
/// Prefix size for one row: 4-bit plane, 2-bit refinement, 2-bit refinement.
pub fn prefix_bytes(n: usize, bits: Precision) -> io::Result<usize> {
    if n == 0 || !n.is_multiple_of(4) {
        return Err(invalid("nested width must be divisible by four"));
    }
    n.checked_mul(bits.bits())
        .map(|x| x / 8)
        .ok_or_else(|| invalid("nested size overflow"))
}
pub fn pack(codes: &[u8], out: &mut [u8]) -> io::Result<()> {
    let n = codes.len();
    if prefix_bytes(n, Precision::Eight)? != out.len() {
        return Err(invalid("nested output size"));
    }
    for (i, p) in codes.as_chunks::<4>().0.iter().enumerate() {
        let v = [p[0] ^ 128, p[1] ^ 128, p[2] ^ 128, p[3] ^ 128];
        out[2 * i] = (v[0] >> 4) | ((v[1] >> 4) << 4);
        out[2 * i + 1] = (v[2] >> 4) | ((v[3] >> 4) << 4);
        out[n / 2 + i] = ((v[0] >> 2) & 3)
            | (((v[1] >> 2) & 3) << 2)
            | (((v[2] >> 2) & 3) << 4)
            | (((v[3] >> 2) & 3) << 6);
        out[3 * n / 4 + i] = (v[0] & 3) | ((v[1] & 3) << 2) | ((v[2] & 3) << 4) | ((v[3] & 3) << 6);
    }
    Ok(())
}
/// Decode exactly the supplied prefix; lower precision never reads omitted
/// planes. Output is unsigned bin indices (4/6) or original signed-byte bits (8).
pub fn unpack(prefix: &[u8], precision: Precision, out: &mut [u8]) -> io::Result<()> {
    let n = out.len();
    if prefix.len() != prefix_bytes(n, precision)? {
        return Err(invalid("nested prefix size"));
    }
    for (i, v) in out.iter_mut().enumerate() {
        let high = (prefix[i / 2] >> (4 * (i % 2))) & 15;
        *v = match precision {
            Precision::Four => high,
            Precision::Six => (high << 2) | ((prefix[n / 2 + i / 4] >> (2 * (i % 4))) & 3),
            Precision::Eight => {
                ((high << 4)
                    | (((prefix[n / 2 + i / 4] >> (2 * (i % 4))) & 3) << 2)
                    | ((prefix[3 * n / 4 + i / 4] >> (2 * (i % 4))) & 3))
                    ^ 128
            }
        };
    }
    Ok(())
}
#[derive(Clone)]
struct Centroids<const N: usize> {
    sum: [f64; N],
    weight: [f64; N],
}
impl<const N: usize> Centroids<N> {
    fn new() -> Self {
        Self {
            sum: [0.; N],
            weight: [0.; N],
        }
    }
    fn add(&mut self, bin: usize, q: i8, scale: f32) {
        let w = f64::from(scale).powi(2);
        self.sum[bin] += f64::from(q) * w;
        self.weight[bin] += w;
    }
    fn fit(&self) -> [f32; N] {
        std::array::from_fn(|i| {
            if self.weight[i] > 0. {
                (self.sum[i] / self.weight[i]) as f32
            } else {
                midpoint(i, N)
            }
        })
    }
}
fn midpoint(bin: usize, n: usize) -> f32 {
    let width = 256 / n;
    (bin * width) as f32 - 128. + (width - 1) as f32 / 2.
}
/// Sample evenly spaced rows from a real native INT8 tensor. Alternating rows
/// train the two small LUTs; disjoint held-out rows measure their errors.
pub fn probe(source: &Path, name: &str, rows: usize) -> io::Result<Value> {
    if !(2..=128).contains(&rows) {
        return Err(invalid("nested probe needs 2..128 rows"));
    }
    let cat = read_safetensors_header(source)?;
    let t = cat.get(name).ok_or_else(|| invalid("unknown tensor"))?;
    let mut src = File::open(source)?;
    let spec = Int8Source::inspect(&mut src, name, t, &cat)?;
    let (n, k) = (t.shape[0], t.shape[1]);
    let samples = rows.min(n);
    if samples < 2 {
        return Err(invalid("nested probe needs two distinct rows"));
    }
    prefix_bytes(k, Precision::Eight)?;
    let mut reader = spec.rows(&mut src, t)?;
    let sample = |i: usize| i * (n - 1) / (samples - 1);
    let mut c4 = Centroids::<16>::new();
    let mut c6 = Centroids::<64>::new();
    for i in (0..samples).step_by(2) {
        let (raw, scales) = reader.codes(sample(i), 1)?;
        for &q in raw {
            let code = q ^ 128;
            c4.add((code >> 4) as usize, q as i8, scales[0]);
            c6.add((code >> 2) as usize, q as i8, scales[0]);
        }
    }
    let lut4 = c4.fit();
    let lut6 = c6.fit();
    let mut packed = vec![0; k];
    let mut decoded = vec![0; k];
    let mut a4 = ErrorStats::default();
    let mut a6 = ErrorStats::default();
    let mut b4 = ErrorStats::default();
    let mut b6 = ErrorStats::default();
    let mut e8 = ErrorStats::default();
    for i in (1..samples).step_by(2) {
        let (raw, scales) = reader.codes(sample(i), 1)?;
        let s = scales[0];
        pack(raw, &mut packed)?;
        for mode in [Precision::Four, Precision::Six, Precision::Eight] {
            unpack(&packed[..prefix_bytes(k, mode)?], mode, &mut decoded)?;
            for (&q, &v) in raw.iter().zip(&decoded) {
                let reference = (q as i8) as f32 * s;
                match mode {
                    Precision::Four => {
                        a4.add(reference, midpoint(v as usize, 16) * s)?;
                        b4.add(reference, lut4[v as usize] * s)?;
                    }
                    Precision::Six => {
                        a6.add(reference, midpoint(v as usize, 64) * s)?;
                        b6.add(reference, lut6[v as usize] * s)?;
                    }
                    Precision::Eight => {
                        if q != v {
                            return Err(invalid("8-bit nested round trip failed"));
                        }
                        e8.add(reference, (v as i8) as f32 * s)?;
                    }
                }
            }
        }
    }
    let total = t.bytes;
    // Shared source row scales are retained at each precision. LUT storage
    // is 320 bytes per tensor, not a second copy of its weights.
    let scale_bytes = (n as u64) * 4;
    Ok(
        json!({"schema":"ojon.nested_int8_probe.v1","status":"RESEARCH_PROTOTYPE_ONLY",
        "source":source,"tensor":name,"rows":n,"columns":k,"rotation_group":spec.rotation_group(),
        "training_rows":samples.div_ceil(2),"held_out_rows":samples/2,
        "midpoint_4":a4.json(),"centroid_4":b4.json(),"midpoint_6":a6.json(),"centroid_6":b6.json(),"exact_8":e8.json(),
        "centroid_lut_4":lut4.to_vec(),"centroid_lut_6":lut6.to_vec(),
        "storage":{"nested_weight_bytes":total,"prefix_4_weight_bytes":total/2,"prefix_6_weight_bytes":total*3/4,
          "shared_scale_bytes":scale_bytes,"centroid_lut_bytes":320,"separate_4_6_8_weight_bytes":total*9/4},
        "scope":"Held-out row weight error in native rotated coordinates; squared L2 is invariant to orthonormal rotation. Max absolute error is in rotated coordinates.",
        "model_checkpoint_written":false,"runtime_verified":false,"video_quality_verified":false}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_codes_round_trip_and_prefixes_do_not_need_refinements() {
        let original: Vec<u8> = (0..=255).collect();
        let mut packed = vec![0; 256];
        pack(&original, &mut packed).unwrap();
        let mut decoded = vec![0; 256];
        for mode in [Precision::Four, Precision::Six, Precision::Eight] {
            let prefix = prefix_bytes(256, mode).unwrap();
            unpack(&packed[..prefix], mode, &mut decoded).unwrap();
            for (&a, &b) in original.iter().zip(&decoded) {
                assert_eq!(
                    b,
                    match mode {
                        Precision::Four => (a ^ 128) >> 4,
                        Precision::Six => (a ^ 128) >> 2,
                        Precision::Eight => a,
                    }
                );
            }
        }
        assert!(unpack(&packed[..127], Precision::Four, &mut decoded).is_err());
        assert!(pack(&[0; 3], &mut [0; 3]).is_err());
    }
    #[test]
    fn weighted_centroids_minimize_training_squared_error() {
        let mut c = Centroids::<16>::new();
        c.add(8, 1, 1.);
        c.add(8, 5, 2.);
        let lut = c.fit();
        assert!((lut[8] - 4.2).abs() < 1e-6);
        assert_eq!(lut[0], -120.5);
    }
    #[test]
    fn probe_real_format_fixture_has_lossless_parent_and_heldout_rows() {
        use super::super::st_writer::{header, Entry};
        use std::{
            fs,
            time::{SystemTime, UNIX_EPOCH},
        };
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p = std::env::temp_dir().join(format!("nested-{stamp}.safetensors"));
        struct Clean(std::path::PathBuf);
        impl Drop for Clean {
            fn drop(&mut self) {
                let _ = fs::remove_file(&self.0);
            }
        }
        let _clean = Clean(p.clone());
        let name = "blocks.0.self_attn.q.weight";
        let raw: Vec<u8> = (0..2048).map(|i| (i * 37 % 255) as u8).collect();
        let scales: Vec<u8> = (0..8)
            .flat_map(|i| (0.01f32 * (i + 1) as f32).to_le_bytes())
            .collect();
        let conf = br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256}"#;
        let entries = [
            Entry {
                name: name.into(),
                dtype: "I8",
                shape: vec![8, 256],
                bytes: raw.len() as u64,
            },
            Entry {
                name: "blocks.0.self_attn.q.weight_scale".into(),
                dtype: "F32",
                shape: vec![8, 1],
                bytes: scales.len() as u64,
            },
            Entry {
                name: "blocks.0.self_attn.q.comfy_quant".into(),
                dtype: "U8",
                shape: vec![conf.len()],
                bytes: conf.len() as u64,
            },
        ];
        let mut bytes = header(&entries, &Default::default());
        bytes.extend(raw);
        bytes.extend(scales);
        bytes.extend(conf);
        fs::write(&p, &bytes).unwrap();
        let r = probe(&p, name, 8).unwrap();
        assert_eq!(r["training_rows"], 4);
        assert_eq!(r["held_out_rows"], 4);
        assert_eq!(r["exact_8"]["relative_l2"], 0.);
        assert_eq!(r["exact_8"]["elements"], 1024);
        assert_eq!(r["storage"]["nested_weight_bytes"], 2048);
        assert_eq!(fs::read(&p).unwrap(), bytes);
    }
}
