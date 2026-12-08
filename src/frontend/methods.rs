//! The extra quantization methods offered on the Quantize screen beside the guided
//! flow: recompress an existing GGUF, adaptive search under an error budget, PQ25
//! encoding of a PLE table range, and picking the best measured file.
//! Choices live in memory only; nothing here reads or writes the settings file.

use ojon_backend::quant::ple::{
    backend_name, encode_ple_range, load_ple_encoder, locate_ple_q5_table, PleEncodeJob,
    PleGpuBackend, PleGpuVerification, MAX_ENCODE_ROWS, PLE_SOURCE_ROW_BYTES, ROW_BYTES,
};
use ojon_backend::{
    extract_sensitivity_from_imatrix, prepare_adaptive, prepare_recompress_gguf, quantize_gguf_with_log,
    resource_plan, run_adaptive, AdaptiveRequest, BackendId, Precision, RecompressScope, ResourceMode,
};
use ojon_backend::recipe_run::plain;
use serde_json::{json, Value};
use std::io;
use std::path::{Path, PathBuf};

use super::screens::{Field, PlanView, ResultView};

pub const GUIDED: usize = 0;
pub const RECOMPRESS: usize = 1;
pub const ADAPTIVE: usize = 2;
pub const PQ25: usize = 3;
pub const PICK_BEST: usize = 4;
/// The method tabs on the Quantize screen, in order.
pub const NAMES: [&str; 5] = ["Guided", "Recompress a GGUF", "Adaptive (error budget)", "PQ25 table encode", "Pick best measured"];

const SCOPES: [(&str, &str); 5] = [
    ("Experts", "experts"),
    ("PLE table", "ple"),
    ("Experts + PLE", "experts+ple"),
    ("PLE to Q5_0", "ple-q5_0"),
    ("Experts + PLE to Q5_0", "experts+ple-q5_0"),
];
const TARGETS: [(&str, Precision); 3] = [("Q4_K_M", Precision::Q4KM), ("Q5_K_M", Precision::Q5KM), ("Q6_K", Precision::Q6K)];
const BUDGETS: [(&str, &[f64]); 3] = [
    ("3.0 to 4.5 bpw (4 sizes)", &[3.0, 3.5, 4.0, 4.5]),
    ("3.5 and 4.0 bpw", &[3.5, 4.0]),
    ("4.0 to 5.0 bpw", &[4.0, 4.5, 5.0]),
];
const LOSSES: [(&str, f64); 3] = [("0.5 points", 0.5), ("1 point", 1.0), ("2 points", 2.0)];
const ENCODERS: [&str; 3] = ["CPU (exact reference)", "NVIDIA CUDA worker", "Intel GPU worker"];

// Choice ids.
pub const C_SCOPE: usize = 0;
pub const C_TARGET: usize = 1;
pub const C_BUDGET: usize = 2;
pub const C_LOSS: usize = 3;
pub const C_ENCODER: usize = 4;
// File ids.
pub const F_SCORES: usize = 0;
pub const F_SUITE: usize = 1;
pub const F_IMATRIX: usize = 2;
pub const F_BASE_BOOK: usize = 3;
pub const F_RESIDUAL_BOOK: usize = 4;
pub const F_GRAM: usize = 5;
pub const F_WORKER: usize = 6;
pub const F_EVIDENCE: usize = 7;
const N_FILES: usize = 8;
// Text ids.
pub const T_HEAD: usize = 0;
pub const T_START: usize = 1;
pub const T_ROWS: usize = 2;
pub const T_BASELINE: usize = 3;
pub const T_SAVING: usize = 4;
pub const T_SPEED: usize = 5;
pub const N_TEXTS: usize = 6;

/// Title and filter for the file dialog of each file field.
pub fn file_dialog(id: usize) -> (&'static str, &'static str) {
    match id {
        F_SCORES => ("Select tensor sensitivity scores or an importance matrix", "Scores or imatrix (*.json;*.gguf;*.dat;*.imatrix)|*.json;*.gguf;*.dat;*.imatrix|All Files (*.*)|*.*"),
        F_SUITE => ("Select held-out test questions (suite JSON)", "Suite (*.json)|*.json|All Files (*.*)|*.*"),
        F_IMATRIX => ("Select an importance matrix", "Importance matrix (*.gguf;*.dat;*.imatrix)|*.gguf;*.dat;*.imatrix|All Files (*.*)|*.*"),
        F_WORKER => ("Select the PQ25 GPU worker program", "Programs (*.exe)|*.exe|All Files (*.*)|*.*"),
        F_EVIDENCE => ("Select quality evidence (JSON)", "Evidence (*.json)|*.json|All Files (*.*)|*.*"),
        _ => ("Select a PQ25 dictionary file", "All Files (*.*)|*.*"),
    }
}

/// What the workstation already knows that a method needs.
pub struct Context<'a> {
    pub source: &'a str,
    pub folder: &'a str,
    pub quantizer: &'a str,
    pub runtime: &'a str,
    pub model_bytes: Option<u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum MethodRequest {
    Recompress { source: PathBuf, output: PathBuf, tool: PathBuf, precision: Precision, scope: RecompressScope },
    Adaptive {
        source: PathBuf,
        scores: PathBuf,
        suite: PathBuf,
        imatrix: Option<PathBuf>,
        output_dir: PathBuf,
        quantizer: PathBuf,
        eval_tool: PathBuf,
        targets: Vec<f64>,
        max_loss: f64,
    },
    Pq25 { job: PleEncodeJob, start: u64, base_book: PathBuf, residual_book: PathBuf, gram: PathBuf },
    PickBest { evidence: PathBuf, baseline_bytes: u64, min_saving: f64, speed_ratio: f64 },
}

pub struct Methods {
    pub method: usize,
    pub choices: [usize; 5],
    pub files: [String; N_FILES],
    pub texts: [String; N_TEXTS],
    pub planned: Option<(MethodRequest, Value)>,
    pub result: Option<Value>,
    /// A plan or run worker is still working; cancel waits for it to report.
    pub running: bool,
}

impl Default for Methods {
    fn default() -> Self {
        Self {
            method: GUIDED,
            choices: [0, 1, 0, 1, 0],
            files: Default::default(),
            texts: ["0".into(), "0".into(), "32768".into(), String::new(), "5".into(), "0.85".into()],
            planned: None,
            result: None,
            running: false,
        }
    }
}

fn stem(source: &Path) -> String {
    source.file_stem().unwrap_or_default().to_string_lossy().into_owned()
}

fn folder_for(source: &Path, folder: &str) -> PathBuf {
    if folder.trim().is_empty() {
        source.parent().unwrap_or(Path::new(".")).to_path_buf()
    } else {
        PathBuf::from(folder.trim())
    }
}

fn number<T: std::str::FromStr>(text: &str, what: &str) -> Result<T, String> {
    text.trim().parse().map_err(|_| format!("{what} must be a number"))
}

impl Methods {
    /// The settings now on screen, as a request a worker can plan or run.
    pub fn request(&self, ctx: &Context) -> Result<MethodRequest, String> {
        let file = |id: usize| PathBuf::from(self.files[id].trim());
        let need = |id: usize, what: &str| {
            if self.files[id].trim().is_empty() { Err(format!("Choose {what} first")) } else { Ok(file(id)) }
        };
        let source = PathBuf::from(ctx.source.trim());
        if self.method != PICK_BEST && ctx.source.trim().is_empty() {
            return Err("Choose a model first".into());
        }
        let folder = folder_for(&source, ctx.folder);
        match self.method {
            RECOMPRESS => {
                let scope = SCOPES[self.choices[C_SCOPE].min(SCOPES.len() - 1)].1;
                let (prec, precision) = TARGETS[self.choices[C_TARGET].min(TARGETS.len() - 1)];
                Ok(MethodRequest::Recompress {
                    output: folder.join(format!("{}-Ojon-Recompress-{}-{prec}.gguf", stem(&source), scope.replace('+', "-"))),
                    source,
                    tool: PathBuf::from(ctx.quantizer.trim()),
                    precision,
                    scope: scope.parse()?,
                })
            }
            ADAPTIVE => {
                let scores = need(F_SCORES, "the sensitivity scores or an importance matrix")?;
                let suite = if self.files[F_SUITE].trim().is_empty() {
                    ojon_backend::bundled_data_file("sanity-tasks.json")
                        .ok_or("No test questions chosen and the bundled sanity suite is missing")?
                } else {
                    file(F_SUITE)
                };
                let same = |a: &Path, b: &Path| a.canonicalize().ok().zip(b.canonicalize().ok()).is_some_and(|(a, b)| a == b);
                let parent = source.parent().unwrap_or(Path::new("."));
                let output_dir = if ctx.folder.trim().is_empty() || same(Path::new(ctx.folder.trim()), parent) {
                    parent.join(format!("{}-Ojon-Adaptive", stem(&source)))
                } else {
                    PathBuf::from(ctx.folder.trim())
                };
                let runtime = ctx.runtime.trim();
                let eval_tool = if runtime.is_empty() || runtime == "llama-cli" {
                    ojon_backend::discovered_path(BackendId::LlamaCli).unwrap_or_else(|| PathBuf::from("llama-cli"))
                } else {
                    PathBuf::from(runtime)
                };
                Ok(MethodRequest::Adaptive {
                    source,
                    scores,
                    suite,
                    imatrix: (!self.files[F_IMATRIX].trim().is_empty()).then(|| file(F_IMATRIX)),
                    output_dir,
                    quantizer: PathBuf::from(ctx.quantizer.trim()),
                    eval_tool,
                    targets: BUDGETS[self.choices[C_BUDGET].min(BUDGETS.len() - 1)].1.to_vec(),
                    max_loss: LOSSES[self.choices[C_LOSS].min(LOSSES.len() - 1)].1,
                })
            }
            PQ25 => {
                let base_book = need(F_BASE_BOOK, "the base book")?;
                let residual_book = need(F_RESIDUAL_BOOK, "the residual book")?;
                let gram = need(F_GRAM, "the projection Gram file")?;
                let head: usize = number(&self.texts[T_HEAD], "Head")?;
                let start: u64 = number(&self.texts[T_START], "First row")?;
                let rows: usize = number(&self.texts[T_ROWS], "Row count")?;
                if head >= 16 || rows == 0 || rows > MAX_ENCODE_ROWS {
                    return Err(format!("Head must be 0 to 15 and rows 1 to {MAX_ENCODE_ROWS}"));
                }
                let gpu = match self.choices[C_ENCODER] {
                    1 => Some((PleGpuBackend::Cuda, need(F_WORKER, "the CUDA worker program")?)),
                    2 => Some((PleGpuBackend::Intel, need(F_WORKER, "the Intel worker program")?)),
                    _ => None,
                };
                Ok(MethodRequest::Pq25 {
                    job: PleEncodeJob {
                        gpu,
                        verification: PleGpuVerification::Exact,
                        output: folder.join(format!("{}-pq25-head{head:02}-start{start:08}-rows{rows}.raw", stem(&source))),
                        source,
                        // The table offset is added when the plan reads the GGUF.
                        offset: 0,
                        head,
                        rows,
                    },
                    start,
                    base_book,
                    residual_book,
                    gram,
                })
            }
            PICK_BEST => {
                let evidence = need(F_EVIDENCE, "the quality evidence file")?;
                let baseline_bytes = if self.texts[T_BASELINE].trim().is_empty() {
                    ctx.model_bytes.ok_or("Enter the baseline size in bytes, or choose the baseline model")?
                } else {
                    number(&self.texts[T_BASELINE], "Baseline size")?
                };
                Ok(MethodRequest::PickBest {
                    evidence,
                    baseline_bytes,
                    min_saving: number(&self.texts[T_SAVING], "Minimum saving")?,
                    speed_ratio: number(&self.texts[T_SPEED], "Speed ratio")?,
                })
            }
            _ => Err("The guided method uses the main Quantize flow".into()),
        }
    }

    /// The settings rows of the current method, for the screen.
    pub fn fields(&self, model_bytes: Option<u64>, focused: Option<usize>) -> Vec<Field> {
        let file = |id: usize, label: &'static str, empty: &'static str| Field::File { id, label, value: if self.files[id].trim().is_empty() { empty.to_string() } else { self.files[id].trim().to_string() }, set: !self.files[id].trim().is_empty() };
        let text = |id: usize, label: &'static str| Field::Text { id, label, value: self.texts[id].clone(), focused: focused == Some(id) };
        let choice = |id: usize, label: &'static str, options: Vec<&'static str>| Field::Choice { id, label, options, selected: self.choices[id] };
        match self.method {
            RECOMPRESS => vec![
                choice(C_SCOPE, "What to shrink", SCOPES.iter().map(|s| s.0).collect()),
                choice(C_TARGET, "New precision", TARGETS.iter().map(|s| s.0).collect()),
            ],
            ADAPTIVE => vec![
                file(F_SCORES, "Sensitivity scores", "Choose a scores JSON, or an importance matrix to derive one"),
                file(F_SUITE, "Test questions", "Bundled sanity questions (choose your own suite for a real test)"),
                file(F_IMATRIX, "Importance matrix", "None (optional; improves the low-bit tensors)"),
                choice(C_BUDGET, "Sizes to try", BUDGETS.iter().map(|s| s.0).collect()),
                choice(C_LOSS, "Allowed score loss", LOSSES.iter().map(|s| s.0).collect()),
            ],
            PQ25 => {
                let mut rows = vec![
                    file(F_BASE_BOOK, "Base book", "Choose the KSPQ2301 base dictionary"),
                    file(F_RESIDUAL_BOOK, "Residual book", "Choose the KSR16201 residual dictionary"),
                    file(F_GRAM, "Projection Gram", "Choose the F32 projection Gram file"),
                    choice(C_ENCODER, "Encoder", ENCODERS.to_vec()),
                ];
                if self.choices[C_ENCODER] != 0 {
                    rows.push(file(F_WORKER, "GPU worker", "Choose the built pq25 worker program"));
                }
                rows.extend([text(T_HEAD, "Head (0 to 15)"), text(T_START, "First row"), text(T_ROWS, "Rows (max 262144)")]);
                rows
            }
            PICK_BEST => {
                let mut rows = vec![file(F_EVIDENCE, "Quality evidence", "Choose a measured quality evidence JSON")];
                rows.push(match (self.texts[T_BASELINE].trim().is_empty(), model_bytes) {
                    (true, Some(bytes)) => Field::Text { id: T_BASELINE, label: "Baseline bytes", value: format!("{bytes}  (the chosen model)"), focused: focused == Some(T_BASELINE) },
                    _ => text(T_BASELINE, "Baseline bytes"),
                });
                rows.extend([text(T_SAVING, "Min. saving %"), text(T_SPEED, "Min. speed ratio")]);
                rows
            }
            _ => Vec::new(),
        }
    }

    pub fn plan_view(&self, current: Option<&MethodRequest>) -> Option<PlanView> {
        let (req, value) = self.planned.as_ref()?;
        let fresh = current == Some(req);
        let ready = fresh && value["run_ready"] == true;
        let mut lines: Vec<String> = value["summary"].as_array().into_iter().flatten().filter_map(|l| l.as_str().map(str::to_owned)).collect();
        if let Some(problem) = value["blocker"].as_str() {
            lines.push(problem.to_owned());
        }
        Some(PlanView {
            ready,
            headline: if ready { "Plan ready for your approval".into() } else if !fresh { "Settings changed: preview the plan again".into() } else { "Preflight blocked".into() },
            lines,
        })
    }

    pub fn result_view(&self) -> Option<ResultView> {
        let r = self.result.as_ref()?;
        Some(ResultView {
            accepted: r["accepted"] == true,
            headline: r["headline"].as_str().unwrap_or("Finished").to_owned(),
            lines: r["summary"].as_array().into_iter().flatten().filter_map(|l| l.as_str().map(str::to_owned)).collect(),
            has_output: r["output"].is_string(),
        })
    }

    pub fn result_output(&self) -> Option<PathBuf> {
        self.result.as_ref()?["output"].as_str().map(PathBuf::from)
    }
}

fn gib(bytes: u64) -> String {
    if bytes >= 1 << 30 { format!("{:.2} GiB", bytes as f64 / 1_073_741_824.0) } else { format!("{:.1} MiB", bytes as f64 / 1_048_576.0) }
}

fn threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
}

/// Free space on the output volume, when the host reports it.
fn free_bytes(source: &Path, parent: &Path) -> Option<u64> {
    resource_plan(source, parent, ResourceMode::Gguf, "cpu").ok()?["free_output_volume_bytes"].as_u64()
}

/// The scores file to use: the chosen JSON, or one derived from an importance matrix.
fn scores_file(source: &Path, scores: &Path, output_dir: &Path, derive: bool) -> io::Result<(PathBuf, bool)> {
    if scores.extension().is_some_and(|e| e.eq_ignore_ascii_case("json")) {
        return Ok((scores.to_path_buf(), false));
    }
    let derived = output_dir.join(format!("{}.tensor-sensitivity.json", stem(source)));
    if !derived.is_file() {
        if !derive {
            return Err(io::Error::other("derived sensitivity scores are missing; preview the plan again"));
        }
        extract_sensitivity_from_imatrix(source, scores, &derived)?;
    }
    Ok((derived, true))
}

fn adaptive_plan(req: &MethodRequest, derive: bool) -> io::Result<(ojon_backend::AdaptivePlan, bool)> {
    let MethodRequest::Adaptive { source, scores, suite, imatrix, output_dir, quantizer, eval_tool, targets, max_loss } = req else {
        return Err(io::Error::other("not an adaptive request"));
    };
    std::fs::create_dir_all(output_dir)?;
    let (scores, derived) = scores_file(source, scores, output_dir, derive)?;
    let mut plan = prepare_adaptive(AdaptiveRequest {
        source,
        scores: &scores,
        output_dir,
        suite,
        quantizer,
        eval_tool,
        imatrix: imatrix.as_deref(),
        targets,
        threads: threads(),
        gpu_layers: 0,
        device: None,
        tokens: 128,
        max_absolute_loss_pct: *max_loss,
    })?;
    plan.server_tool = ojon_backend::discovered_path(BackendId::LlamaServer);
    Ok((plan, derived))
}

/// Read-only preflight (the adaptive method may derive its scores file first).
pub fn plan(req: &MethodRequest) -> io::Result<Value> {
    match req {
        MethodRequest::Recompress { source, output, tool, precision, scope } => {
            let plan = prepare_recompress_gguf(source, output, tool, *precision, threads(), *scope)?;
            let (_, changed, saved) = plan.recompression_summary().unwrap_or((*scope, 0, 0));
            let before = plan.source_info.file_bytes;
            let after = before.saturating_sub(saved);
            let parent = plan.output.parent().unwrap_or(Path::new("."));
            let free = free_bytes(&plan.source, parent);
            let disk_ok = free.is_some_and(|f| f >= after.saturating_add(512 << 20));
            let blocker = if changed == 0 {
                Some("Nothing in this model matches the chosen parts; pick another option.".to_string())
            } else if !disk_ok {
                Some(format!("Not enough free space for the new file (needs about {}).", gib(after)))
            } else {
                None
            };
            Ok(json!({"method":"recompress","source":plan.source,"output":plan.output,"scope":format!("{scope:?}"),
                "precision":plan.precision.to_string(),"selected_tensors":changed,"planned_payload_savings_bytes":saved,
                "source_bytes":before,"expected_output_bytes":after,"free_output_volume_bytes":free,
                "quality_reference":"source GGUF, not original full precision",
                "run_ready":blocker.is_none(),"blocker":blocker,
                "summary":[format!("Output: {}", plain(&plan.output)),
                    format!("{changed} tensors become {}; every other tensor is copied byte for byte", plan.precision),
                    format!("Size: {} now, about {} after (saves {})", gib(before), gib(after), gib(saved)),
                    "Quality is compared with this file, not with the original full-precision model".to_string()]}))
        }
        MethodRequest::Adaptive { output_dir, eval_tool, .. } => {
            let (plan, derived) = adaptive_plan(req, true)?;
            let mut value = plan.as_json();
            let sizes: Vec<String> = plan.targets.iter().map(|t| format!("{t:.1}")).collect();
            value["run_ready"] = json!(true);
            value["method"] = json!("adaptive");
            value["scores_derived_from_imatrix"] = json!(derived);
            value["summary"] = json!([
                format!("Output folder: {}", plain(output_dir)),
                format!("{} tensors scored; tries {} bits per weight, smallest first", plan.scores.len(), sizes.join(", ")),
                format!("Each size is tested on {} with {} on the CPU", plan.suite.file_name().unwrap_or_default().to_string_lossy(), eval_tool.file_name().unwrap_or_default().to_string_lossy()),
                format!("Keeps the smallest size whose score drops by at most {} points{}", plan.max_absolute_loss_pct, if derived { "; scores derived from the importance matrix" } else { "" }),
            ]);
            Ok(value)
        }
        MethodRequest::Pq25 { job, start, base_book, residual_book, gram } => {
            let table = locate_ple_q5_table(&job.source)?;
            let end = start.checked_add(job.rows as u64).ok_or_else(|| io::Error::other("row overflow"))?;
            if end > table.rows {
                return Err(io::Error::other(format!("rows {start}..{end} are past the end of the PLE table ({} rows)", table.rows)));
            }
            let job = PleEncodeJob { offset: table.offset + start * PLE_SOURCE_ROW_BYTES, ..job.clone() };
            job.validate()?;
            load_ple_encoder(base_book, residual_book, gram)?;
            let bytes = job.rows as u64 * ROW_BYTES as u64;
            Ok(json!({"method":"pq25","source":job.source,"output":job.output,"architecture":table.architecture,
                "table_rows":table.rows,"table_offset":table.offset,"source_offset":job.offset,"head":job.head,
                "rows":job.rows,"expected_output_bytes":bytes,"backend":backend_name(job.gpu.as_ref().map(|g| g.0)),
                "verification":"EXACT","run_ready":true,
                "summary":[format!("Output: {}", plain(&job.output)),
                    format!("Head {}: rows {start} to {} of {} in the {} PLE table", job.head, end - 1, table.rows, table.architecture.as_deref().unwrap_or("unknown")),
                    format!("Writes {} of raw PQ25 payload; dictionaries checked", gib(bytes)),
                    format!("Encoder: {}; every GPU row is compared with the CPU reference", backend_name(job.gpu.as_ref().map(|g| g.0))),
                    "Not a finished model: feed the payload to the shard and assembly steps".to_string()]}))
        }
        MethodRequest::PickBest { evidence, baseline_bytes, min_saving, speed_ratio } => {
            let report = ojon_backend::quality::parse_quality_report(evidence)?;
            let value = ojon_backend::quality::recommend_balanced_hybrid(&report, *baseline_bytes, *min_saving, *speed_ratio)?;
            Ok(pick_best_result(value))
        }
    }
}

fn pick_best_result(mut value: Value) -> Value {
    let label = value["recommendation"]["label"].as_str().or_else(|| value["recommendation"].as_str()).map(str::to_owned);
    let mut summary = Vec::new();
    for c in value["candidates"].as_array().into_iter().flatten().take(4) {
        let reasons: Vec<&str> = c["reasons"].as_array().into_iter().flatten().filter_map(Value::as_str).take(1).collect();
        summary.push(format!("{}: {}{}", c["label"].as_str().unwrap_or("candidate"),
            if c["eligible"] == true { "passes every check" } else { "rejected" },
            reasons.first().map(|r| format!(" ({r})")).unwrap_or_default()));
    }
    summary.push("Ranks the supplied measurements only; no model was run".into());
    value["accepted"] = json!(label.is_some());
    value["headline"] = json!(match &label { Some(l) => format!("Best balanced choice: {l}"), None => "No candidate passed every check".into() });
    value["summary"] = json!(summary);
    value
}

/// Execute an approved plan. Subprocesses stop on cancel; PQ25 checks between batches.
pub fn run(req: &MethodRequest, log: &mut dyn FnMut(&str)) -> io::Result<Value> {
    match req {
        MethodRequest::Recompress { source, output, tool, precision, scope } => {
            let plan = prepare_recompress_gguf(source, output, tool, *precision, threads(), *scope)?;
            let done = quantize_gguf_with_log(&plan, |line| log(line))?;
            let before = plan.source_info.file_bytes;
            let after = done.output_info.file_bytes;
            Ok(json!({"accepted":false,"output":done.output,"output_bytes":after,
                "verification":"EXACT_TENSOR_LAYOUT_AND_UNSELECTED_PAYLOAD_BYTES","runtime_load_test":"NOT_RUN","task_quality_test":"NOT_RUN",
                "headline":"Recompressed: layout and untouched tensors verified; quality not tested",
                "summary":[format!("Output: {}", plain(&done.output)),
                    format!("Size: {} (was {})", gib(after), gib(before)),
                    "Every tensor you did not select was checked byte for byte".to_string(),
                    "Next: Test model, or measure it in Tools".to_string()]}))
        }
        MethodRequest::Adaptive { .. } => {
            let (plan, _) = adaptive_plan(req, false)?;
            let mut value = run_adaptive(&plan, |line| log(line))?;
            let best = value["provisional_smallest_task_passing_output"].as_str().map(str::to_owned);
            value["accepted"] = json!(best.is_some());
            value["headline"] = json!(if best.is_some() { "Smallest size within the error budget found" } else { "No size stayed within the error budget" });
            let mut summary = Vec::new();
            if let Some(path) = &best {
                summary.push(format!("Output: {}", plain(Path::new(path))));
                value["output"] = json!(path);
            }
            summary.push(format!("All candidates and their reports are in {}", plain(&plan.output_dir)));
            summary.push("Measured on the chosen questions only; not proof of overall quality".into());
            value["summary"] = json!(summary);
            Ok(value)
        }
        MethodRequest::Pq25 { job, start, base_book, residual_book, gram } => {
            let table = locate_ple_q5_table(&job.source)?;
            let job = PleEncodeJob { offset: table.offset + start * PLE_SOURCE_ROW_BYTES, ..job.clone() };
            let encoder = load_ple_encoder(base_book, residual_book, gram)?;
            let report = encode_ple_range(&encoder, &job, |line| log(line), ojon_backend::is_job_cancelled)?;
            Ok(json!({"accepted":true,"output":job.output,"output_bytes":report.bytes,"rows":job.rows,"head":job.head,
                "checked_rows":report.checked_rows,"seconds":report.seconds,"backend":backend_name(job.gpu.as_ref().map(|g| g.0)),
                "headline":"PQ25 payload written and read back",
                "summary":[format!("Output: {}", plain(&job.output)),
                    format!("{} rows of head {} encoded in {:.1} s ({})", job.rows, job.head, report.seconds, gib(report.bytes)),
                    "Raw payload only: assemble shards into a GGUF before use".to_string()]}))
        }
        MethodRequest::PickBest { .. } => plan(req),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx<'a>(source: &'a str) -> Context<'a> {
        Context { source, folder: "", quantizer: "llama-quantize", runtime: "", model_bytes: Some(1000) }
    }

    #[test]
    fn requests_follow_the_screen_choices() {
        let mut m = Methods { method: RECOMPRESS, ..Default::default() };
        m.choices[C_SCOPE] = 3;
        m.choices[C_TARGET] = 0;
        let MethodRequest::Recompress { output, scope, precision, .. } = m.request(&ctx("M:/m/model-Q8_0.gguf")).unwrap() else { panic!() };
        assert_eq!(scope, RecompressScope::PleQ5_0);
        assert_eq!(precision, Precision::Q4KM);
        assert_eq!(output, PathBuf::from("M:/m/model-Q8_0-Ojon-Recompress-ple-q5_0-Q4_K_M.gguf"));
        assert!(m.request(&ctx("")).is_err());

        m.method = ADAPTIVE;
        assert!(m.request(&ctx("M:/m/model-F16.gguf")).unwrap_err().contains("sensitivity"));
        m.files[F_SCORES] = "M:/m/scores.json".into();
        let MethodRequest::Adaptive { output_dir, targets, max_loss, .. } = m.request(&ctx("M:/m/model-F16.gguf")).unwrap() else { panic!() };
        assert_eq!(output_dir, PathBuf::from("M:/m/model-F16-Ojon-Adaptive"));
        assert_eq!((targets.len(), max_loss), (4, 1.0));

        m.method = PQ25;
        m.files[F_BASE_BOOK] = "b".into();
        m.files[F_RESIDUAL_BOOK] = "r".into();
        m.files[F_GRAM] = "g".into();
        m.texts[T_HEAD] = "16".into();
        assert!(m.request(&ctx("M:/m/q.gguf")).is_err());
        m.texts[T_HEAD] = "3".into();
        m.choices[C_ENCODER] = 1;
        assert!(m.request(&ctx("M:/m/q.gguf")).unwrap_err().contains("CUDA"));
        m.choices[C_ENCODER] = 0;
        let MethodRequest::Pq25 { job, .. } = m.request(&ctx("M:/m/q.gguf")).unwrap() else { panic!() };
        assert_eq!(job.output, PathBuf::from("M:/m/q-pq25-head03-start00000000-rows32768.raw"));

        m.method = PICK_BEST;
        m.files[F_EVIDENCE] = "e.json".into();
        let MethodRequest::PickBest { baseline_bytes, min_saving, speed_ratio, .. } = m.request(&ctx("")).unwrap() else { panic!() };
        assert_eq!((baseline_bytes, min_saving, speed_ratio), (1000, 5.0, 0.85));
    }

    #[test]
    fn plan_view_goes_stale_when_settings_change() {
        let mut m = Methods { method: RECOMPRESS, ..Default::default() };
        let req = m.request(&ctx("a.gguf")).unwrap();
        m.planned = Some((req.clone(), json!({"run_ready":true,"summary":["x"]})));
        assert!(m.plan_view(Some(&req)).unwrap().ready);
        m.choices[C_TARGET] = 2;
        let now = m.request(&ctx("a.gguf")).unwrap();
        let stale = m.plan_view(Some(&now)).unwrap();
        assert!(!stale.ready && stale.headline.contains("changed"));
    }

    #[test]
    fn pick_best_result_reads_the_recommendation() {
        let v = pick_best_result(json!({"recommendation":"hybrid-a","candidates":[{"label":"hybrid-a","eligible":true,"reasons":[]},{"label":"q3","eligible":false,"reasons":["decode too slow"]}]}));
        assert_eq!(v["accepted"], true);
        assert!(v["headline"].as_str().unwrap().contains("hybrid-a"));
        assert!(v["summary"][1].as_str().unwrap().contains("decode too slow"));
        assert_eq!(pick_best_result(json!({"recommendation":null}))["accepted"], false);
    }
}
