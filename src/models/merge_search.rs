//! O11 bounded deterministic grid search; no candidate checkpoint is written.
use super::*;
use std::cmp::Ordering;
const MAX_SPEC: u64 = 64 * 1024 * 1024;
const MAX_VALUES: usize = 4 * 1024 * 1024;
const MAX_CANDIDATES: usize = 32;
const MAX_SCAN: u64 = 128 * 1024 * 1024 * 1024;
const MAX_MACS: u64 = 2_000_000_000;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Search {
    pub schema: String,
    pub provenance: String,
    pub recipe: Recipe,
    pub weight_grid: Vec<Vec<f64>>,
    #[serde(default)]
    pub rank_grid: Vec<usize>,
    #[serde(default)]
    pub residual_grid: Vec<f64>,
    #[serde(default)]
    pub density_grid: Vec<f64>,
    #[serde(default)]
    pub scale_grid: Vec<f64>,
    pub targets: BTreeMap<String, Target>,
    pub max_candidates: usize,
    pub max_scan_bytes: u64,
    pub max_macs: u64,
    pub max_fit_l2: f64,
    pub max_holdout_l2: f64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Target {
    pub samples: Vec<Sample>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub split: Split,
    pub group: String,
    pub input: Vec<f32>,
    pub expected: Vec<f32>,
}
#[derive(Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Split {
    Fit,
    Holdout,
}

pub fn read(path: &Path) -> io::Result<Search> {
    let mut raw = Vec::new();
    File::open(path)?.take(MAX_SPEC + 1).read_to_end(&mut raw)?;
    if raw.len() as u64 > MAX_SPEC {
        return Err(invalid("search spec exceeds 64 MiB"));
    }
    let mut s: Search = serde_json::from_slice(&raw)?;
    let dir = path
        .canonicalize()?
        .parent()
        .ok_or_else(|| invalid("missing spec directory"))?
        .to_path_buf();
    s.recipe.anchor = dir.join(&s.recipe.anchor);
    if let Some(base) = &mut s.recipe.base {
        *base = dir.join(&*base);
    }
    for d in &mut s.recipe.donors {
        d.path = dir.join(&d.path);
    }
    Ok(s)
}
fn axis<T: Copy>(grid: &[T], default: Option<T>) -> Vec<Option<T>> {
    if grid.is_empty() {
        vec![default]
    } else {
        grid.iter().map(|&x| Some(x)).collect()
    }
}
fn candidates(s: &Search) -> io::Result<Vec<Recipe>> {
    if s.schema != "ojon.merge_search.v1"
        || s.provenance.trim().is_empty()
        || s.provenance.len() > 4096
        || s.max_candidates == 0
        || s.max_candidates > MAX_CANDIDATES
        || s.max_scan_bytes == 0
        || s.max_scan_bytes > MAX_SCAN
        || s.max_macs == 0
        || s.max_macs > MAX_MACS
        || s.targets.is_empty()
        || !s.max_fit_l2.is_finite()
        || !(0. ..=1.).contains(&s.max_fit_l2)
        || !s.max_holdout_l2.is_finite()
        || !(0. ..=1.).contains(&s.max_holdout_l2)
    {
        return Err(invalid(
            "invalid search schema, targets, limits or provenance",
        ));
    }
    if s.weight_grid.is_empty() || !s.recipe.tensor_weights.is_empty() {
        return Err(invalid(
            "search requires weight_grid and no template tensor overrides",
        ));
    }
    if s.recipe.method != Method::Spectral
        && (!s.rank_grid.is_empty() || !s.residual_grid.is_empty())
    {
        return Err(invalid("spectral axes require spectral method"));
    }
    if s.recipe.method != Method::Ties && (!s.density_grid.is_empty() || !s.scale_grid.is_empty()) {
        return Err(invalid("density/scale axes require TIES"));
    }
    let ranks = axis(&s.rank_grid, s.recipe.rank);
    let residuals = axis(&s.residual_grid, s.recipe.residual_scale);
    let densities = axis(&s.density_grid, s.recipe.density);
    let scales = axis(&s.scale_grid, s.recipe.scale);
    let n = [
        s.weight_grid.len(),
        ranks.len(),
        residuals.len(),
        densities.len(),
        scales.len(),
    ]
    .into_iter()
    .try_fold(1usize, |a, b| a.checked_mul(b))
    .ok_or_else(|| invalid("candidate grid overflow"))?;
    if n > s.max_candidates {
        return Err(invalid(format!(
            "grid contains {n} candidates, exceeds explicit cap"
        )));
    }
    let mut out = Vec::with_capacity(n);
    for weights in &s.weight_grid {
        check_weights(s.recipe.method, weights, s.recipe.donors.len())?;
        for &rank in &ranks {
            for &residual in &residuals {
                for &density in &densities {
                    for &scale in &scales {
                        let mut r = s.recipe.clone();
                        for (d, &w) in r.donors.iter_mut().zip(weights) {
                            d.weight = w;
                        }
                        r.rank = rank;
                        r.residual_scale = residual;
                        r.density = density;
                        r.scale = scale;
                        out.push(r);
                    }
                }
            }
        }
    }
    Ok(out)
}
#[derive(Default)]
struct Error {
    ref_sq: f64,
    err_sq: f64,
    count: u64,
}
impl Error {
    fn add(&mut self, target: f64, pred: f64) -> io::Result<()> {
        if !pred.is_finite() {
            return Err(bad("nonfinite search output"));
        }
        self.ref_sq += target * target;
        self.err_sq += (target - pred).powi(2);
        self.count += 1;
        Ok(())
    }
    fn l2(&self) -> io::Result<f64> {
        if self.ref_sq <= 0.
            || self.count == 0
            || !self.ref_sq.is_finite()
            || !self.err_sq.is_finite()
        {
            return Err(invalid("zero or invalid reference group energy"));
        }
        Ok((self.err_sq / self.ref_sq).sqrt())
    }
}
struct LayerEval<'a> {
    target: &'a Target,
    cols: usize,
    rows: usize,
    pos: usize,
    dots: Vec<f64>,
    fit: BTreeMap<String, Error>,
    holdout: BTreeMap<String, Error>,
}
impl<'a> LayerEval<'a> {
    fn new(target: &'a Target, rows: usize, cols: usize) -> Self {
        Self {
            target,
            cols,
            rows,
            pos: 0,
            dots: vec![0.; target.samples.len()],
            fit: BTreeMap::new(),
            holdout: BTreeMap::new(),
        }
    }
    fn add(&mut self, e: &Entry, bytes: &[u8]) -> io::Result<()> {
        let width = dtype(e.dtype)?.1;
        for b in bytes.chunks_exact(width) {
            let x = f64::from(decode_float(b, e.dtype)?);
            let (row, col) = (self.pos / self.cols, self.pos % self.cols);
            if row >= self.rows {
                return Err(bad("too many candidate elements"));
            }
            for (i, s) in self.target.samples.iter().enumerate() {
                self.dots[i] += x * f64::from(s.input[col]);
            }
            self.pos += 1;
            if col + 1 == self.cols {
                for (i, s) in self.target.samples.iter().enumerate() {
                    let group = if s.split == Split::Fit {
                        &mut self.fit
                    } else {
                        &mut self.holdout
                    };
                    group
                        .entry(s.group.clone())
                        .or_default()
                        .add(f64::from(s.expected[row]), self.dots[i])?;
                    self.dots[i] = 0.;
                }
            }
        }
        Ok(())
    }
}
struct Scores {
    fit: f64,
    holdout: f64,
    groups: Value,
    digests: Value,
}
fn evaluate(
    r: &Recipe,
    p: &Prepared,
    targets: &BTreeMap<String, Target>,
    names: &BTreeSet<String>,
) -> io::Result<Scores> {
    let mut layers = BTreeMap::new();
    for e in &p.entries {
        if let Some(t) = targets.get(&e.name) {
            layers.insert(e.name.clone(), LayerEval::new(t, e.shape[0], e.shape[1]));
        }
    }
    let receipt = merge_stream(
        r,
        p,
        &mut io::sink(),
        Some(names),
        |e, bytes| {
            layers
                .get_mut(&e.name)
                .ok_or_else(|| bad("unexpected tensor"))?
                .add(e, bytes)
        },
        |_| {},
    )?;
    let (mut fit, mut holdout) = (0f64, 0f64);
    let mut groups = BTreeMap::new();
    for (name, l) in layers {
        if l.pos != l.rows * l.cols {
            return Err(bad("incomplete candidate tensor"));
        }
        let mut a = BTreeMap::new();
        let mut b = BTreeMap::new();
        for (g, x) in l.fit {
            let v = x.l2()?;
            fit = fit.max(v);
            a.insert(g, v);
        }
        for (g, x) in l.holdout {
            let v = x.l2()?;
            holdout = holdout.max(v);
            b.insert(g, v);
        }
        groups.insert(name, json!({"fit":a,"holdout":b}));
    }
    Ok(Scores {
        fit,
        holdout,
        groups: json!(groups),
        digests: receipt["input_payload_sha256"].clone(),
    })
}
fn protect_untraced(r: &mut Recipe, entries: &[Entry], names: &BTreeSet<String>) {
    for e in entries {
        if !names.contains(&e.name) {
            r.tensor_weights
                .insert(e.name.clone(), vec![0.; r.donors.len()]);
        }
    }
}
fn checked_add(a: u64, b: u64) -> io::Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| invalid("search budget overflow"))
}
fn checked_mul(a: u64, b: u64) -> io::Result<u64> {
    a.checked_mul(b)
        .ok_or_else(|| invalid("search budget overflow"))
}

pub fn run(s: &Search, mut progress: impl FnMut(&str)) -> io::Result<Value> {
    let start = Instant::now();
    let mut recipes = candidates(s)?;
    let mut catalogue_recipe = s.recipe.clone();
    for d in &mut catalogue_recipe.donors {
        d.weight = 0.;
    }
    let p = prepare_internal(&catalogue_recipe, None)?;
    let names = s.targets.keys().cloned().collect::<BTreeSet<_>>();
    let mut values = 0usize;
    let mut selected_bytes = 0u64;
    let mut macs_per_candidate = 0u64;
    for (name, t) in &s.targets {
        let e = p
            .entries
            .iter()
            .find(|e| &e.name == name)
            .ok_or_else(|| invalid(format!("unknown target {name}")))?;
        let [rows, cols] = e.shape.as_slice() else {
            return Err(invalid("search targets must be 2D weights"));
        };
        if *rows == 0 || *cols == 0 || t.samples.len() < 2 || t.samples.len() > 128 {
            return Err(invalid(
                "expected nonempty matrix and 2–128 samples per target",
            ));
        }
        let mut energies = BTreeMap::<(u8, String), f64>::new();
        for x in &t.samples {
            if x.group.trim().is_empty()
                || x.group.len() > 128
                || x.input.len() != *cols
                || x.expected.len() != *rows
                || x.input.iter().chain(&x.expected).any(|v| !v.is_finite())
                || !x.input.iter().any(|v| *v != 0.)
            {
                return Err(invalid(format!("invalid input/expected vector for {name}")));
            }
            let split = if x.split == Split::Fit { 0 } else { 1 };
            *energies.entry((split, x.group.clone())).or_default() += x
                .expected
                .iter()
                .map(|v| f64::from(*v).powi(2))
                .sum::<f64>();
            values = values
                .checked_add(x.input.len())
                .and_then(|v| v.checked_add(x.expected.len()))
                .ok_or_else(|| invalid("trace size overflow"))?;
            if values > MAX_VALUES {
                return Err(invalid("search trace exceeds 4M values"));
            }
        }
        if !energies.keys().any(|(s, _)| *s == 0)
            || !energies.keys().any(|(s, _)| *s == 1)
            || energies.values().any(|v| *v <= 0. || !v.is_finite())
        {
            return Err(invalid(
                "each target needs nonzero-energy fit and holdout groups",
            ));
        }
        selected_bytes = checked_add(selected_bytes, e.bytes)?;
        macs_per_candidate = checked_add(
            macs_per_candidate,
            checked_mul(
                checked_mul(*rows as u64, *cols as u64)?,
                t.samples.len() as u64,
            )?,
        )?;
    }
    let mut baseline = s.recipe.clone();
    baseline.method = if baseline.base.is_some() {
        Method::Delta
    } else {
        Method::Linear
    };
    baseline.rank = None;
    baseline.oversample = None;
    baseline.residual_scale = None;
    baseline.seed = None;
    baseline.density = None;
    baseline.scale = None;
    for d in &mut baseline.donors {
        d.weight = 0.;
    }
    protect_untraced(&mut baseline, &p.entries, &names);
    let pb = prepare_internal(&baseline, None)?;
    let scans_per_pass = checked_mul(selected_bytes, p.sources.len() as u64)?;
    let mut scan_estimate = scans_per_pass;
    for r in &mut recipes {
        protect_untraced(r, &p.entries, &names);
        let prep = prepare_internal(r, None)?;
        let passes = plan_json(r, &prep)["additional_payload_passes"]
            .as_u64()
            .ok_or_else(|| bad("missing scan estimate"))?
            + 1;
        scan_estimate = checked_add(scan_estimate, checked_mul(scans_per_pass, passes)?)?;
    }
    let macs = checked_mul(macs_per_candidate, (recipes.len() + 1) as u64)?;
    if scan_estimate > s.max_scan_bytes || macs > s.max_macs {
        return Err(invalid(format!(
            "search exceeds budget: estimated {scan_estimate} scan bytes and {macs} output MACs"
        )));
    }
    progress("anchor baseline");
    let base = evaluate(&baseline, &pb, &s.targets, &names)?;
    let mut ranked = Vec::new();
    let mut best: Option<(usize, Scores)> = None;
    for (i, r) in recipes.iter().enumerate() {
        progress(&format!("candidate {}/{}", i + 1, recipes.len()));
        let prep = prepare_internal(r, None)?;
        let score = evaluate(r, &prep, &s.targets, &names)?;
        if score.digests != base.digests {
            return Err(bad("selected source payloads changed during search"));
        }
        ranked.push(json!({"candidate":i,"fit_worst_group_l2":score.fit,"weights":r.donors.iter().map(|d|d.weight).collect::<Vec<_>>(),"rank":r.rank,"residual_scale":r.residual_scale,"density":r.density,"scale":r.scale}));
        if best.as_ref().is_none_or(|(_, b)| score.fit < b.fit) {
            best = Some((i, score));
        }
    }
    ranked.sort_by(|a, b| {
        a["fit_worst_group_l2"]
            .as_f64()
            .partial_cmp(&b["fit_worst_group_l2"].as_f64())
            .unwrap_or(Ordering::Equal)
    });
    let (winner, score) = best.ok_or_else(|| bad("no evaluated candidate"))?;
    let pass = score.fit <= s.max_fit_l2
        && score.holdout <= s.max_holdout_l2
        && score.fit < base.fit
        && score.holdout <= base.holdout;
    Ok(
        json!({"schema":"ojon.merge_search_receipt.v1","status":if pass{"CANDIDATE_FOR_FURTHER_EVALUATION"}else{"NO_RECOMMENDATION"},
        "provenance":s.provenance,"evaluated_candidates":recipes.len(),"selected_tensors":names,"untraced_preserved":p.entries.len()-names.len(),
        "estimated_scan_bytes":scan_estimate,"estimated_output_macs":macs,"scan_budget_bytes":s.max_scan_bytes,"mac_budget":s.max_macs,
        "ranked_fit_only":ranked,"winner":winner,"winner_fit_l2":score.fit,"winner_holdout_l2":score.holdout,"winner_groups":score.groups,
        "anchor_fit_l2":base.fit,"anchor_holdout_l2":base.holdout,"anchor_groups":base.groups,
        "recommended_recipe":if pass{Some(&recipes[winner])}else{None},"selected_source_payload_sha256":base.digests,
        "scope":"supplied isolated linear target outputs; holdout not used for ranking; no candidate checkpoint written",
        "trace_independence_verified":false,"runtime_verified":false,"video_quality_verified":false,"seconds":start.elapsed().as_secs_f64()}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Fixture(PathBuf);
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    impl Fixture {
        fn new() -> Self {
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let dir = std::env::temp_dir().join(format!("ojon-o11-{}-{stamp}", std::process::id()));
            fs::create_dir(&dir).unwrap();
            Self(dir)
        }
        fn model(&self, name: &str, v: [f32; 4], bias: f32) -> PathBuf {
            let path = self.0.join(name);
            let entries = [
                Entry {
                    name: "bias".into(),
                    dtype: "F32",
                    shape: vec![1],
                    bytes: 4,
                },
                Entry {
                    name: "w".into(),
                    dtype: "F32",
                    shape: vec![2, 2],
                    bytes: 16,
                },
            ];
            let mut f = File::create(&path).unwrap();
            f.write_all(&header(&entries, &Map::new())).unwrap();
            f.write_all(&bias.to_le_bytes()).unwrap();
            for x in v {
                f.write_all(&x.to_le_bytes()).unwrap();
            }
            path
        }
        fn spec(&self) -> Search {
            let a = self.model("a.safetensors", [1., 0., 0., 1.], 7.);
            let b = self.model("b.safetensors", [3., 0., 0., 5.], 99.);
            serde_json::from_value(json!({"schema":"ojon.merge_search.v1","provenance":"synthetic independent axes",
                "recipe":{"method":"linear","anchor":a,"donors":[{"path":b,"weight":0.5}]},
                "weight_grid":[[0.25],[0.5],[0.75]],"max_candidates":3,"max_scan_bytes":4096,"max_macs":4096,
                "max_fit_l2":0.01,"max_holdout_l2":0.01,
                "targets":{"w":{"samples":[{"split":"fit","group":"fit","input":[1.,0.],"expected":[2.,0.]},{"split":"holdout","group":"holdout","input":[0.,1.],"expected":[0.,3.]}]}}
            })).unwrap()
        }
    }
    #[test]
    fn grid_finds_known_recipe_and_preserves_untraced() {
        let f = Fixture::new();
        let s = f.spec();
        let r = run(&s, |_| {}).unwrap();
        assert_eq!(r["status"], "CANDIDATE_FOR_FURTHER_EVALUATION");
        assert_eq!(r["winner"], 1);
        assert_eq!(r["winner_fit_l2"], 0.);
        assert_eq!(r["winner_holdout_l2"], 0.);
        assert_eq!(r["recommended_recipe"]["donors"][0]["weight"], 0.5);
        assert_eq!(
            r["recommended_recipe"]["tensor_weights"]["bias"],
            json!([0.])
        );
        assert_eq!(fs::read_dir(&f.0).unwrap().count(), 2);
        let recipe: Recipe = serde_json::from_value(r["recommended_recipe"].clone()).unwrap();
        let output = f.0.join("winner.safetensors");
        super::super::run(&recipe, &output, |_| {}).unwrap();
        let cat = read_safetensors_header(&output).unwrap();
        let mut file = File::open(output).unwrap();
        file.seek(SeekFrom::Start(cat["bias"].offset)).unwrap();
        let mut b = [0; 4];
        file.read_exact(&mut b).unwrap();
        assert_eq!(f32::from_le_bytes(b), 7.);
        file.seek(SeekFrom::Start(cat["w"].offset)).unwrap();
        let mut got = vec![];
        for _ in 0..4 {
            file.read_exact(&mut b).unwrap();
            got.push(f32::from_le_bytes(b));
        }
        assert_eq!(got, vec![2., 0., 0., 3.]);
    }
    #[test]
    fn holdout_veto_does_not_rerank_and_budget_rejects() {
        let f = Fixture::new();
        let mut s = f.spec();
        s.targets.get_mut("w").unwrap().samples[1].expected = vec![0., 1.];
        let r = run(&s, |_| {}).unwrap();
        assert_eq!(r["winner"], 1);
        assert_eq!(r["status"], "NO_RECOMMENDATION");
        assert!(r["recommended_recipe"].is_null());
        s.max_scan_bytes = 1;
        assert!(run(&s, |_| {})
            .unwrap_err()
            .to_string()
            .contains("exceeds budget"));
        s.max_scan_bytes = 4096;
        s.max_candidates = 2;
        assert!(run(&s, |_| {}).is_err());
    }
    #[test]
    fn spectral_grid_rank_and_residual_axes() {
        let f = Fixture::new();
        let mut s = f.spec();
        s.recipe.method = Method::Spectral;
        s.recipe.base = Some(s.recipe.anchor.clone());
        s.weight_grid = vec![vec![0.5]];
        s.rank_grid = vec![1, 2];
        s.residual_grid = vec![0., 1.];
        s.max_candidates = 4;
        let r = run(&s, |_| {}).unwrap();
        assert_eq!(r["evaluated_candidates"], 4);
        assert_eq!(r["winner_fit_l2"], 0.);
        assert_eq!(fs::read_dir(&f.0).unwrap().count(), 2);
    }
}
