//! Local linear-output calibration against supplied input activations.
//! Compares floating source W*x to reconstructed packed Wq*x, without claiming
//! activation quantization, attention, denoiser, or end-to-end runtime parity.
use super::{
    convert::{self, Request},
    int8_source::Int8Source,
    quantize::Bits,
    stream,
};
use crate::models::weight_patch::{read_safetensors_header, sha256_file};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, Read},
    path::Path,
};

const MAX_JSON: u64 = 1024 * 1024 * 1024;
const MAX_VALUES: usize = 4 * 1024 * 1024;
const MAX_SAMPLES_PER_LAYER: usize = 128;
const MAX_GROUPS: usize = 32;
fn invalid(s: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, s.into())
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Trace {
    pub schema: String,
    /// Hash of the source checkpoint used to capture these inputs (float or INT8).
    pub source_sha256: String,
    pub provenance: String,
    pub layers: BTreeMap<String, Layer>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub samples: Vec<Sample>,
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    /// Explicit user/runtime label, e.g. high-noise / low-noise / audio.
    pub group: String,
    pub input: Vec<f32>,
}
pub fn read_trace(path: &Path) -> io::Result<Trace> {
    let f = File::open(path)?;
    if f.metadata()?.len() > MAX_JSON {
        return Err(invalid("calibration trace exceeds 1024 MiB"));
    }
    let reader = std::io::BufReader::with_capacity(1 << 20, f.take(MAX_JSON));
    Ok(serde_json::from_reader(reader)?)
}
#[derive(Default)]
struct Stats {
    count: u64,
    reference_sq: f64,
    error_sq: f64,
    max_abs: f64,
}
impl Stats {
    fn add(&mut self, a: f64, b: f64) -> io::Result<()> {
        let e = b - a;
        if !a.is_finite() || !b.is_finite() || !e.is_finite() {
            return Err(invalid("nonfinite linear output"));
        }
        self.count += 1;
        self.reference_sq += a * a;
        self.error_sq += e * e;
        self.max_abs = self.max_abs.max(e.abs());
        Ok(())
    }
    fn relative(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else if self.reference_sq > 0. {
            Some((self.error_sq / self.reference_sq).sqrt())
        } else if self.error_sq == 0. {
            Some(0.)
        } else {
            None
        }
    }
    fn json(&self) -> Value {
        json!({"outputs":self.count,"reference_l2_squared":self.reference_sq,"error_l2_squared":self.error_sq,
        "relative_l2":self.relative(),"rmse":if self.count>0{Some((self.error_sq/self.count as f64).sqrt())}else{None},"max_abs":self.max_abs})
    }
}
/// Identical conditioning can legitimately repeat across clips, but repeated
/// vectors are not independent evidence of generalization.
fn input_evidence(layer: &Layer) -> Value {
    let mut seen = BTreeMap::<[u8; 32], &str>::new();
    let mut shared = std::collections::BTreeSet::new();
    for sample in &layer.samples {
        let mut hash = Sha256::new();
        for &x in &sample.input {
            hash.update(if x == 0. { 0u32 } else { x.to_bits() }.to_le_bytes());
        }
        let digest: [u8; 32] = hash.finalize().into();
        if let Some(first) = seen.get(&digest) {
            if *first != sample.group {
                shared.insert(digest);
            }
        } else {
            seen.insert(digest, &sample.group);
        }
    }
    json!({"samples":layer.samples.len(),"distinct_input_vectors":seen.len(),
        "vectors_shared_across_groups":shared.len(),
        "groups_are_independent":false,
        "note":"Distinct input vectors alone do not prove statistically independent validation."})
}
struct OutputStats {
    total: Stats,
    names: Vec<String>,
    sample_groups: Vec<usize>,
    groups: Vec<Stats>,
}
impl OutputStats {
    fn new(layer: &Layer) -> Self {
        let mut indices = BTreeMap::<&str, usize>::new();
        let mut names = Vec::new();
        let sample_groups = layer
            .samples
            .iter()
            .map(|sample| {
                *indices.entry(sample.group.as_str()).or_insert_with(|| {
                    let i = names.len();
                    names.push(sample.group.clone());
                    i
                })
            })
            .collect();
        let groups = (0..names.len()).map(|_| Stats::default()).collect();
        Self {
            total: Stats::default(),
            names,
            sample_groups,
            groups,
        }
    }
    fn observe(&mut self, layer: &Layer, a: &[f32], b: &[f32]) -> io::Result<()> {
        for (sample, &group) in layer.samples.iter().zip(&self.sample_groups) {
            let (mut x, mut y) = (0f64, 0f64);
            for ((&w, &q), &v) in a.iter().zip(b).zip(&sample.input) {
                x += f64::from(w) * f64::from(v);
                y += f64::from(q) * f64::from(v);
            }
            self.total.add(x, y)?;
            self.groups[group].add(x, y)?;
        }
        Ok(())
    }
    fn passes(&self, limit: f64) -> bool {
        // Zero reference energy is not useful calibration evidence, even if the error is zero.
        self.total.reference_sq > 0.
            && self.total.relative().is_some_and(|x| x <= limit)
            && !self.groups.is_empty()
            && self
                .groups
                .iter()
                .all(|g| g.reference_sq > 0. && g.relative().is_some_and(|x| x <= limit))
    }
    fn json(&self) -> Value {
        let worst = self.groups.iter().try_fold(0f64, |max, g| {
            (g.reference_sq > 0.)
                .then(|| g.relative())
                .flatten()
                .map(|v| max.max(v))
        });
        json!({"aggregate":self.total.json(),"worst_group_relative_l2":worst,
            "groups":self.names.iter().zip(&self.groups).map(|(k,v)|(k.clone(),v.json())).collect::<BTreeMap<_,_>>()})
    }
}
pub fn calibrate(
    req: &Request,
    trace: &Trace,
    max_l2: f64,
    refine: bool,
    mut progress: impl FnMut(&str),
) -> io::Result<Value> {
    if !max_l2.is_finite() || !(0. ..=1.).contains(&max_l2) {
        return Err(invalid("max output relative L2 must be in [0,1]"));
    }
    if trace.schema != "ojon.linear_activation_trace.v1"
        || trace.provenance.trim().is_empty()
        || trace.provenance.len() > 4096
        || trace.source_sha256.len() != 64
        || !trace.source_sha256.bytes().all(|b| b.is_ascii_hexdigit())
        || trace.layers.is_empty()
    {
        return Err(invalid(
            "invalid trace schema, provenance, source hash or empty layers",
        ));
    }
    let catalog = read_safetensors_header(&req.source)?;
    let selected = convert::selected_names(req)?;
    let mut values = 0usize;
    let mut src = File::open(&req.source)?;
    for (name, layer) in &trace.layers {
        if !selected.contains(name) {
            return Err(invalid(format!("trace tensor not selected: {name}")));
        }
        let t = &catalog[name];
        let logical_cols = if t.dtype == "I8" {
            Int8Source::inspect(&mut src, name, t, &catalog)?.logical_cols()
        } else {
            t.shape[1]
        };
        if layer.samples.is_empty() || layer.samples.len() > MAX_SAMPLES_PER_LAYER {
            return Err(invalid(format!(
                "{name}: expected 1–128 activation samples"
            )));
        }
        let mut groups = std::collections::BTreeSet::new();
        for s in &layer.samples {
            if s.group.trim().is_empty()
                || s.group.len() > 128
                || s.input.len() != logical_cols
                || s.input.iter().any(|x| !x.is_finite())
                || !s.input.iter().any(|x| *x != 0.)
            {
                return Err(invalid(format!("{name}: invalid group or input vector")));
            }
            groups.insert(&s.group);
            values = values
                .checked_add(s.input.len())
                .ok_or_else(|| invalid("trace size overflow"))?;
            if values > MAX_VALUES {
                return Err(invalid("trace exceeds 4M activation values"));
            }
        }
        if groups.len() > MAX_GROUPS {
            return Err(invalid("too many activation groups"));
        }
    }
    let hash = sha256_file(&req.source)?;
    if !hash.eq_ignore_ascii_case(&trace.source_sha256) {
        return Err(invalid("activation trace source SHA256 mismatch"));
    }
    let mut reports = BTreeMap::new();
    let mut policy = BTreeMap::new();
    let mut counts = BTreeMap::<String, usize>::new();
    let mut missing = Vec::new();
    for name in selected {
        let Some(layer) = trace.layers.get(&name) else {
            policy.insert(name.clone(), "source");
            missing.push(name);
            *counts.entry("source".into()).or_default() += 1;
            continue;
        };
        let t = &catalog[&name];
        let mut results = Vec::new();
        for bits in [Bits::Four, Bits::Six] {
            let mut out = OutputStats::new(layer);
            let (_, weights) = if t.dtype == "I8" {
                let spec = Int8Source::inspect(&mut src, &name, t, &catalog)?;
                stream::write_int8_matrix(
                    &mut src,
                    &mut convert::AuditSink::default(),
                    t,
                    &spec,
                    super::matrix::Options { bits, threads: req.threads, refine },
                    Some(&mut |a, b| out.observe(layer, a, b)),
                )?
            } else {
                stream::observe_matrix(
                    &mut src,
                    &mut convert::AuditSink::default(),
                    t,
                    bits,
                    req.threads,
                    refine,
                    |a, b| out.observe(layer, a, b),
                )?
            };
            results.push((
                out.passes(max_l2),
                json!({"linear_output":out.json(),"weight_reconstruction":weights.json()}),
            ));
        }
        let chosen = if results[0].0 {
            "w4a8"
        } else if results[1].0 {
            "w6a8"
        } else {
            "source"
        };
        policy.insert(name.clone(), chosen);
        *counts.entry(chosen.into()).or_default() += 1;
        reports.insert(
            name.clone(),
            json!({"samples":layer.samples.len(),"input_evidence":input_evidence(layer),
            "w4a8":results[0].1,"w6a8":results[1].1,"chosen":chosen}),
        );
        progress(&format!("{name}: {chosen}"));
    }
    let source_bytes = std::fs::metadata(&req.source)?.len();
    let converted = policy.values().any(|&p| p != "source");
    let estimated_output_bytes = if converted {
        let map: convert::PrecisionMap = serde_json::from_value(serde_json::to_value(&policy)?)?;
        convert::describe_plan_with_refinement(req, &map, refine)?["estimated_output_bytes"]
            .as_u64()
            .ok_or_else(|| invalid("missing planned output size"))?
    } else {
        source_bytes
    };
    if sha256_file(&req.source)? != hash {
        return Err(invalid("source checkpoint changed during calibration"));
    }
    Ok(
        json!({"schema":"ojon.linear_output_calibration.v1","source":req.source,"source_sha256":hash,
        "trace_provenance":trace.provenance,"max_output_relative_l2":max_l2,"grid_refinement":refine,
        "source_bytes":source_bytes,"estimated_output_bytes":estimated_output_bytes,
        "estimated_saving_bytes":source_bytes.saturating_sub(estimated_output_bytes),
        "storage_saving_predicted":estimated_output_bytes<source_bytes,
        "recommended_precision_map":policy,"precision_counts":counts,"untraced_preserved":missing,
        "tensor_reports":reports,"scope":"isolated linear weight-only output error on supplied activations; no bias, activation quantization or runtime execution",
        "activation_capture_verified":false,"runtime_verified":false,"video_quality_verified":false,"status":"CALIBRATION_ONLY"}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn calibration_preserves_untraced_and_rejects_wrong_hash() {
        use crate::quant::w4a8::{
            h3_default_layers,
            st_writer::{header, Entry},
        };
        use std::io::Write;
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("ojon-o10-{}-{stamp}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        struct Cleanup(std::path::PathBuf);
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let _cleanup = Cleanup(dir.clone());
        let source = dir.join("source.safetensors");
        let names = ["blocks.0.mlp.fc1.weight", "blocks.1.mlp.fc1.weight"];
        let entries: Vec<_> = names
            .iter()
            .map(|n| Entry {
                name: (*n).into(),
                dtype: "F32",
                shape: vec![2, 256],
                bytes: 2048,
            })
            .collect();
        let mut file = File::create(&source).unwrap();
        file.write_all(&header(&entries, &Default::default()))
            .unwrap();
        for _ in &names {
            for i in 0..512 {
                file.write_all(&(((i * 73 % 997) as f32 - 498.) / 498.).to_le_bytes())
                    .unwrap();
            }
        }
        drop(file);
        let req = Request {
            source: source.clone(),
            output: dir.join("output.safetensors"),
            bits: Bits::Four,
            layers: h3_default_layers(),
            threads: 2,
        };
        let mut trace = Trace {
            schema: "ojon.linear_activation_trace.v1".into(),
            source_sha256: sha256_file(&source).unwrap(),
            provenance: "synthetic fixture".into(),
            layers: BTreeMap::from([(
                names[0].into(),
                Layer {
                    samples: vec![
                        Sample {
                            group: "early".into(),
                            input: vec![1.; 256],
                        },
                        Sample {
                            group: "late".into(),
                            input: (0..256)
                                .map(|i| if i % 2 == 0 { 1. } else { -1. })
                                .collect(),
                        },
                    ],
                },
            )]),
        };
        let r = calibrate(&req, &trace, 1., true, |_| {}).unwrap();
        assert_eq!(r["recommended_precision_map"][names[1]], "source");
        assert_eq!(r["untraced_preserved"], json!([names[1]]));
        assert_eq!(
            r["tensor_reports"][names[0]]["w4a8"]["linear_output"]["aggregate"]["outputs"],
            4
        );
        let strict = calibrate(&req, &trace, 0., true, |_| {}).unwrap();
        assert_eq!(strict["recommended_precision_map"][names[0]], "source");
        assert_eq!(strict["estimated_output_bytes"], strict["source_bytes"]);
        assert_eq!(strict["estimated_saving_bytes"], 0);
        assert!(r["estimated_saving_bytes"].as_u64().unwrap() > 0);
        assert!(!req.output.exists());
        trace.source_sha256 = "0".repeat(64);
        assert!(calibrate(&req, &trace, 1., true, |_| {}).is_err());
    }

    #[test]
    fn output_error_depends_on_input_direction_and_worst_group() {
        let layer = Layer {
            samples: vec![
                Sample {
                    group: "safe".into(),
                    input: vec![1., 0.],
                },
                Sample {
                    group: "sensitive".into(),
                    input: vec![0., 1.],
                },
            ],
        };
        let mut s = OutputStats::new(&layer);
        s.observe(&layer, &[10., 1.], &[10., 2.]).unwrap();
        assert!(s.total.relative().unwrap() < 0.1);
        assert!(!s.passes(0.1));
        assert!(s.passes(1.));
        let zero = Layer {
            samples: vec![Sample {
                group: "zero".into(),
                input: vec![1., -1.],
            }],
        };
        let mut z = OutputStats::new(&zero);
        z.observe(&zero, &[1., 1.], &[1., 1.]).unwrap();
        assert!(!z.passes(1.));
    }
}

#[cfg(test)]
mod group_storage_tests {
    use super::*;
    #[test]
    fn indexed_groups_match_reference_statistics() {
        let layer = Layer {
            samples: (0..8)
                .map(|i| Sample {
                    group: format!("scene-{}", i % 3),
                    input: (0..256)
                        .map(|j| ((i * 31 + j * 13) % 97) as f32 / 48. - 1.)
                        .collect(),
                })
                .collect(),
        };
        let mut fast = OutputStats::new(&layer);
        let mut total = Stats::default();
        let mut groups = BTreeMap::<String, Stats>::new();
        for r in 0..32 {
            let a: Vec<f32> = (0..256)
                .map(|i| ((r * 19 + i * 7) % 199) as f32 / 99. - 1.)
                .collect();
            let b: Vec<f32> = a.iter().map(|x| (x * 16.).round() / 16.).collect();
            fast.observe(&layer, &a, &b).unwrap();
            for sample in &layer.samples {
                let (mut x, mut y) = (0f64, 0f64);
                for ((&w, &q), &v) in a.iter().zip(&b).zip(&sample.input) {
                    x += f64::from(w) * f64::from(v);
                    y += f64::from(q) * f64::from(v);
                }
                total.add(x, y).unwrap();
                groups
                    .entry(sample.group.clone())
                    .or_default()
                    .add(x, y)
                    .unwrap();
            }
        }
        let expected = json!({"aggregate":total.json(),"groups":groups.iter().map(|(k,v)|(k.clone(),v.json())).collect::<BTreeMap<_,_>>()});
        assert_eq!(fast.json()["aggregate"], expected["aggregate"]);
        assert_eq!(fast.json()["groups"], expected["groups"]);
    }
}

#[cfg(test)]
mod evidence_tests {
    use super::*;
    #[test]
    fn duplicate_cross_group_inputs_are_reported() {
        let layer = Layer {
            samples: vec![
                Sample {
                    group: "a".into(),
                    input: vec![0., 1.],
                },
                Sample {
                    group: "b".into(),
                    input: vec![-0., 1.],
                },
                Sample {
                    group: "b".into(),
                    input: vec![1., 0.],
                },
            ],
        };
        let evidence = input_evidence(&layer);
        assert_eq!(evidence["distinct_input_vectors"], 2);
        assert_eq!(evidence["vectors_shared_across_groups"], 1);
        assert_eq!(evidence["groups_are_independent"], false);
    }
}
