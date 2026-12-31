//! The extra quantization methods offered on the Quantize screen beside the guided
//! flow: recompress an existing GGUF, adaptive search under an error budget, PQ25
//! encoding of a PLE table range, picking the best measured file, and the low-bit tools
//! (Jote pooled experts, LDLQ re-round, row-trellis word tables, tensor swap, vocabulary
//! extension, expert pruning), which run the matching Ojon programs next to this one.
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
pub const MIXED: usize = 5;
pub const LOWBIT: usize = 6;
/// The method tabs on the Quantize screen, in order.
pub const NAMES: [&str; 7] = ["Guided", "Recompress a GGUF", "Adaptive (error budget)", "PQ25 table encode", "Pick best measured", "Mixed quant (one pass)", "Low-bit tools"];

/// The low-bit tools, in the order of the tool picker.
pub const TOOL_JOTE: usize = 0;
pub const TOOL_LDLQ: usize = 1;
pub const TOOL_TRELLIS: usize = 2;
pub const TOOL_SWAP: usize = 3;
pub const TOOL_VOCAB: usize = 4;
pub const TOOL_PRUNE: usize = 5;
const TOOLS: [&str; 6] = [
    "Jote: MoE experts at 2-3 bits",
    "LDLQ: same size, better rounding",
    "Row trellis: word table at 1-2 bits",
    "Swap a tensor from another GGUF",
    "Add a script to the vocabulary",
    "Prune rarely used experts",
];

/// One-pass recipes: every JSON file in data/recipes (studio-balanced first), then "a recipe file I choose".
/// A new recipe (for example a measured one saved from a search) is just a new file there.
const CHOOSE_FILE: &str = "My file...";
fn recipe_names() -> &'static [&'static str] {
    static NAMES: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
    NAMES.get_or_init(|| {
        let mut names: Vec<String> = ojon_backend::discovery::bundled_data_dir("recipes")
            .and_then(|d| std::fs::read_dir(d).ok())
            .into_iter().flatten().flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "json"))
            .filter_map(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()))
            .collect();
        names.sort_by_key(|n| (n != "studio-balanced", !n.starts_with("studio-"), n.clone()));
        let mut out: Vec<&'static str> = names.into_iter().map(|n| &*Box::leak(n.into_boxed_str())).collect();
        out.push(CHOOSE_FILE);
        out
    })
}
const CHECKS: [(&str, Option<u32>); 3] = [("Quick quality check (12 chunks)", Some(12)), ("Full quality check (24 chunks)", Some(24)), ("No quality check", None)];
/// Mean KLD vs the source allowed for a pass in the one-pass quality check.
const MIXED_PASS_KLD: f64 = 0.03;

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
pub const C_RECIPE: usize = 5;
pub const C_CHECK: usize = 6;
pub const C_TOOL: usize = 7;
pub const C_BITS: usize = 8;
const N_CHOICES: usize = 9;
// File ids.
pub const F_SCORES: usize = 0;
pub const F_SUITE: usize = 1;
pub const F_IMATRIX: usize = 2;
pub const F_BASE_BOOK: usize = 3;
pub const F_RESIDUAL_BOOK: usize = 4;
pub const F_GRAM: usize = 5;
pub const F_WORKER: usize = 6;
pub const F_EVIDENCE: usize = 7;
pub const F_RECIPE: usize = 8;
pub const F_CORPUS: usize = 9;
/// Low-bit tools: the second input (recordings folder, statistics, donor or routing trace).
pub const F_SECOND: usize = 10;
/// LDLQ: the quantized file to improve (a copy of it is re-rounded).
pub const F_TARGET: usize = 11;
const N_FILES: usize = 12;
// Text ids.
pub const T_HEAD: usize = 0;
pub const T_START: usize = 1;
pub const T_ROWS: usize = 2;
pub const T_BASELINE: usize = 3;
pub const T_SAVING: usize = 4;
pub const T_SPEED: usize = 5;
/// Jote: the layer range, FIRST-LAST.
pub const T_LAYERS: usize = 6;
/// Tensor names (swap), script (vocabulary) or experts to keep per layer (prune).
pub const T_EXTRA: usize = 7;
pub const N_TEXTS: usize = 8;

/// Title and filter for the file dialog of each file field.
pub fn file_dialog(id: usize) -> (&'static str, &'static str) {
    match id {
        F_SCORES => ("Select tensor sensitivity scores or an importance matrix", "Scores or imatrix (*.json;*.gguf;*.dat;*.imatrix)|*.json;*.gguf;*.dat;*.imatrix|All Files (*.*)|*.*"),
        F_SUITE => ("Select held-out test questions (suite JSON)", "Suite (*.json)|*.json|All Files (*.*)|*.*"),
        F_IMATRIX => ("Select an importance matrix", "Importance matrix (*.gguf;*.dat;*.imatrix)|*.gguf;*.dat;*.imatrix|All Files (*.*)|*.*"),
        F_WORKER => ("Select the PQ25 GPU worker program", "Programs (*.exe)|*.exe|All Files (*.*)|*.*"),
        F_EVIDENCE => ("Select quality evidence (JSON)", "Evidence (*.json)|*.json|All Files (*.*)|*.*"),
        F_RECIPE => ("Select a recipe (JSON)", "Recipe (*.json)|*.json|All Files (*.*)|*.*"),
        F_CORPUS => ("Select the text used for the quality check", "Text (*.txt;*.raw)|*.txt;*.raw|All Files (*.*)|*.*"),
        F_SECOND => ("Select the second input for this tool", "All Files (*.*)|*.*"),
        F_TARGET => ("Select the quantized GGUF to improve", "GGUF (*.gguf)|*.gguf|All Files (*.*)|*.*"),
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
    Mixed { source: PathBuf, recipe: PathBuf, recipe_name: String, output: PathBuf, quantizer: PathBuf, imatrix: Option<PathBuf>, corpus: Option<PathBuf>, chunks: Option<u32> },
    /// One low-bit tool: optional copy of an input to the output first (LDLQ edits in place),
    /// then each step runs one Ojon program with its arguments, in order.
    Tool { tool: usize, inputs: Vec<PathBuf>, copy_first: Option<(PathBuf, PathBuf)>, steps: Vec<(String, Vec<String>)>, output: PathBuf, output_is_folder: bool },
}

pub struct Methods {
    pub method: usize,
    pub choices: [usize; N_CHOICES],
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
            choices: [0, 1, 0, 1, 0, 0, 0, 0, 0],
            files: Default::default(),
            texts: ["0".into(), "0".into(), "32768".into(), String::new(), "5".into(), "0.85".into(), "0-39".into(), String::new()],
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
            MIXED => {
                let recipes = recipe_names();
                let pick = self.choices[C_RECIPE].min(recipes.len() - 1);
                let (recipe, recipe_name) = if recipes[pick] == CHOOSE_FILE {
                    let f = need(F_RECIPE, "a recipe file")?;
                    let name = stem(&f);
                    (f, name)
                } else {
                    let dir = ojon_backend::discovery::bundled_data_dir("recipes").ok_or("The built-in recipes folder (data/recipes) is missing")?;
                    (dir.join(format!("{}.json", recipes[pick])), recipes[pick].to_string())
                };
                let chunks = CHECKS[self.choices[C_CHECK].min(CHECKS.len() - 1)].1;
                let corpus = (!self.files[F_CORPUS].trim().is_empty()).then(|| file(F_CORPUS));
                if chunks.is_some() && corpus.is_none() {
                    return Err("Choose the text for the quality check, or pick No quality check".into());
                }
                Ok(MethodRequest::Mixed {
                    output: folder.join(format!("{}-Ojon-{recipe_name}.gguf", stem(&source))),
                    source,
                    recipe,
                    recipe_name,
                    quantizer: PathBuf::from(ctx.quantizer.trim()),
                    imatrix: (!self.files[F_IMATRIX].trim().is_empty()).then(|| file(F_IMATRIX)),
                    corpus,
                    chunks,
                })
            }
            LOWBIT => self.tool_request(&source, &folder, need),
            _ => Err("The guided method uses the main Quantize flow".into()),
        }
    }

    /// The low-bit tool on screen as program steps. Every output is a new file or folder next to the model.
    fn tool_request(&self, source: &Path, folder: &Path, need: impl Fn(usize, &str) -> Result<PathBuf, String>) -> Result<MethodRequest, String> {
        let s = |p: &Path| p.to_string_lossy().into_owned();
        let name = stem(source);
        let tool = self.choices[C_TOOL].min(TOOLS.len() - 1);
        let extra = self.texts[T_EXTRA].trim().to_string();
        let req = |inputs: Vec<PathBuf>, copy_first, steps, output: PathBuf, output_is_folder| {
            Ok(MethodRequest::Tool { tool, inputs, copy_first, steps, output, output_is_folder })
        };
        match tool {
            TOOL_JOTE => {
                let picked = need(F_SECOND, "the recordings folder (expert inputs captured from the model)")?;
                // The file picker selects files: a file inside the recordings folder stands for that folder.
                let recordings = if picked.is_file() { picked.parent().map(Path::to_path_buf).unwrap_or(picked) } else { picked };
                let layers = self.texts[T_LAYERS].trim().to_string();
                let ok = layers.split_once('-').is_some_and(|(a, b)| a.parse::<u32>().is_ok() && b.parse::<u32>().is_ok());
                if !ok {
                    return Err("Layers must look like 0-39 (first-last)".into());
                }
                let bits = if self.choices[C_BITS] == 1 { "q3" } else { "q2" };
                let out = folder.join(format!("{name}-Ojon-Jote-{bits}"));
                let steps = vec![("ojon_pooled_experts".to_string(), vec![s(source), s(&recordings), s(&out), bits.into(), layers])];
                req(vec![source.to_path_buf(), recordings], None, steps, out, true)
            }
            TOOL_LDLQ => {
                let grams = need(F_SECOND, "the input statistics file (.bin)")?;
                let target = need(F_TARGET, "the quantized GGUF to improve")?;
                let out = folder.join(format!("{}-Ojon-LDLQ.gguf", stem(&target)));
                let steps = vec![("ojon_ldlq".to_string(), vec![s(source), s(&grams), s(&out)])];
                req(vec![source.to_path_buf(), grams, target.clone()], Some((target, out.clone())), steps, out, false)
            }
            TOOL_TRELLIS => {
                let bits = if self.choices[C_BITS] == 1 { "2" } else { "1" };
                let out = folder.join(format!("{name}-Ojon-Trellis{bits}.gguf"));
                let steps = vec![("ojon_table_pack".to_string(), vec![s(source), s(&out), bits.into()])];
                req(vec![source.to_path_buf()], None, steps, out, false)
            }
            TOOL_SWAP => {
                let donor = need(F_SECOND, "the donor GGUF")?;
                let names: Vec<String> = extra.split_whitespace().map(str::to_owned).collect();
                if names.is_empty() {
                    return Err("Type the tensor names to take from the donor (for example per_layer_token_embd.weight)".into());
                }
                let out = folder.join(format!("{name}-Ojon-Swap.gguf"));
                let mut args = vec!["gguf-swap-tensor".to_string(), s(source), s(&donor), s(&out)];
                args.extend(names);
                args.push("--confirm".into());
                req(vec![source.to_path_buf(), donor], None, vec![("ojon".to_string(), args)], out, false)
            }
            TOOL_VOCAB => {
                let donor = need(F_SECOND, "the donor GGUF (a model that already knows the script)")?;
                let script = if extra.is_empty() { "bengali".to_string() } else { extra.to_lowercase() };
                if !script.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
                    return Err("The script name may only contain letters, digits and '-'".into());
                }
                let out = folder.join(format!("{name}-Ojon-Vocab-{script}.gguf"));
                let steps = vec![("ojon_vocab_extend".to_string(), vec![s(source), s(&donor), s(&out), "--script".into(), script])];
                req(vec![source.to_path_buf(), donor], None, steps, out, false)
            }
            _ => {
                let trace = need(F_SECOND, "the routing trace (which experts each token used)")?;
                let keep: usize = number(&extra, "Experts to keep per layer")?;
                if keep == 0 {
                    return Err("Keep at least one expert per layer".into());
                }
                let keep_file = folder.join(format!("{name}-keep{keep}.json"));
                let out = folder.join(format!("{name}-Ojon-Prune{keep}.gguf"));
                let steps = vec![
                    ("ojon_expert_prune".to_string(), vec!["plan".into(), s(source), s(&trace), keep.to_string(), s(&keep_file)]),
                    ("ojon_expert_prune".to_string(), vec!["prune".into(), s(source), s(&keep_file), s(&out)]),
                ];
                req(vec![source.to_path_buf(), trace], None, steps, out, false)
            }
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
            MIXED => {
                let recipes = recipe_names();
                let mut rows = vec![choice(C_RECIPE, "Recipe", recipes.to_vec())];
                if recipes[self.choices[C_RECIPE].min(recipes.len() - 1)] == CHOOSE_FILE {
                    rows.push(file(F_RECIPE, "Recipe file", "Choose a recipe JSON (a measured Ojon receipt also works)"));
                }
                rows.push(file(F_IMATRIX, "Importance matrix", "None (optional; improves the low-bit parts)"));
                rows.push(choice(C_CHECK, "Quality check", CHECKS.iter().map(|c| c.0).collect()));
                if self.choices[C_CHECK] != CHECKS.len() - 1 {
                    rows.push(file(F_CORPUS, "Check text", "Choose a text file (e.g. wikitext) for the quality check"));
                }
                rows
            }
            LOWBIT => {
                let tool = self.choices[C_TOOL].min(TOOLS.len() - 1);
                let mut rows = vec![choice(C_TOOL, "Tool", TOOLS.to_vec())];
                match tool {
                    TOOL_JOTE => rows.extend([
                        file(F_SECOND, "Recordings", "Choose the folder of captured expert inputs (one file per layer)"),
                        choice(C_BITS, "Expert precision", vec!["Q2_K", "Q3_K"]),
                        text(T_LAYERS, "Layers (first-last)"),
                    ]),
                    TOOL_LDLQ => rows.extend([
                        file(F_SECOND, "Input statistics", "Choose the statistics file (.bin) made from real text"),
                        file(F_TARGET, "Quant to improve", "Choose the Q2_K-Q6_K GGUF to re-round (a copy is made)"),
                    ]),
                    TOOL_TRELLIS => rows.push(choice(C_BITS, "Bits per number", vec!["1 bit", "2 bits"])),
                    TOOL_SWAP => rows.extend([
                        file(F_SECOND, "Donor GGUF", "Choose the GGUF that has the tensor you want"),
                        text(T_EXTRA, "Tensor names (space-separated)"),
                    ]),
                    TOOL_VOCAB => rows.extend([
                        file(F_SECOND, "Donor GGUF", "Choose a model whose vocabulary already covers the script"),
                        text(T_EXTRA, "Script (default bengali)"),
                    ]),
                    _ => rows.extend([
                        file(F_SECOND, "Routing trace", "Choose the trace of which experts each token used"),
                        text(T_EXTRA, "Experts to keep per layer"),
                    ]),
                }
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
        MethodRequest::Mixed { source, recipe, recipe_name, output, imatrix, chunks, .. } => {
            let info = ojon_backend::inspect_gguf(source)?;
            let recompress = ojon_backend::llama::is_recompress_source(info.file_type);
            ojon_backend::llama::validate_source_precision(info.file_type, recompress)?;
            let doc: Value = serde_json::from_slice(&std::fs::read(recipe)?).map_err(|e| io::Error::other(format!("recipe {}: {e}", plain(recipe))))?;
            let (base, levels) = ojon_backend::recipe_run::levels_from_receipt(&doc)?;
            let parent = output.parent().unwrap_or(Path::new("."));
            let free = free_bytes(source, parent);
            let need = info.file_bytes / 2;
            let blocker = if output.exists() {
                Some(format!("{} already exists; move or rename it first", plain(output)))
            } else if !free.is_some_and(|f| f >= need) {
                Some(format!("Not enough free space next to the output (needs about {})", gib(need)))
            } else { None };
            let parts: Vec<String> = levels.iter().map(|(c, l)| format!("{} {l}", c.name())).collect();
            Ok(json!({"method":"mixed","run_ready":blocker.is_none(),"blocker":blocker,
                "summary":[format!("Output: {}", plain(output)),
                    format!("Recipe {recipe_name}: {} (anything else at {base})", parts.join(", ")),
                    format!("{} -> one quantize pass{}", if recompress { "Q8_0/Q6_K source, recompressed" } else { "full-precision source, quantized" },
                        if imatrix.is_some() { " with the importance matrix" } else { "" }),
                    match chunks { Some(n) => format!("Then a quality check: mean KLD vs the source over {n} chunks, pass at <= {MIXED_PASS_KLD}"),
                        None => "No quality check: test the file before you rely on it".to_string() }]}))
        }
        MethodRequest::PickBest { evidence, baseline_bytes, min_saving, speed_ratio } => {
            let report = ojon_backend::quality::parse_quality_report(evidence)?;
            let value = ojon_backend::quality::recommend_balanced_hybrid(&report, *baseline_bytes, *min_saving, *speed_ratio)?;
            Ok(pick_best_result(value))
        }
        MethodRequest::Tool { tool, inputs, steps, output, output_is_folder, .. } => tool_plan(*tool, inputs, steps, output, *output_is_folder),
    }
}

/// An Ojon program next to the running one (`ojon`, `ojon_ldlq`, ...), as the installer places them.
fn ojon_program(name: &str) -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let p = exe.parent()?.join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
    p.is_file().then_some(p)
}

/// What each low-bit tool does, in plain words, for the plan.
fn tool_about(tool: usize) -> &'static str {
    match tool {
        TOOL_JOTE => "Jote: each expert's rounding uses its own measured inputs blended with the layer's shared estimate, so rarely used experts still round well at 2-3 bits. Writes one shard per layer.",
        TOOL_LDLQ => "LDLQ: re-rounds the K-quant numbers of a copy of your quant on the same scales, using real input statistics. Same size and format; usually closer to the original.",
        TOOL_TRELLIS => "Row trellis: packs the big word table at 1 or 2 bits per number, choosing each row's codes together instead of one at a time.",
        TOOL_SWAP => "Takes the named tensors (type, shape and data) from the donor and keeps every other byte of your model unchanged.",
        TOOL_VOCAB => "Adds the donor's merges for one script to the vocabulary without changing any existing token; new rows start as the mean of the pieces they replace.",
        TOOL_PRUNE => "Counts which experts the routing trace used and keeps only the most used ones per layer. Smaller and faster, but the model loses what the dropped experts knew.",
        _ => "",
    }
}

fn tool_plan(tool: usize, inputs: &[PathBuf], steps: &[(String, Vec<String>)], output: &Path, output_is_folder: bool) -> io::Result<Value> {
    let mut problems = Vec::new();
    for (program, _) in steps {
        if ojon_program(program).is_none() {
            problems.push(format!("{program} is not installed next to Ojon; reinstall or build it"));
        }
    }
    for input in inputs {
        if !input.exists() {
            problems.push(format!("{} is missing", plain(input)));
        }
    }
    if output.exists() {
        problems.push(format!("{} already exists; move or rename it first", plain(output)));
    }
    let source_bytes = inputs.first().and_then(|p| std::fs::metadata(p).ok()).map(|m| m.len()).unwrap_or(0);
    let parent = output.parent().unwrap_or(Path::new("."));
    let free = inputs.first().and_then(|src| free_bytes(src, parent));
    if free.is_some_and(|f| f < source_bytes) {
        problems.push(format!("Not enough free space next to the output (needs up to {})", gib(source_bytes)));
    }
    let free_unknown = free.is_none();
    problems.dedup();
    let blocker = problems.first().cloned();
    let mut summary = vec![
        format!("{}: {}", TOOLS[tool], tool_about(tool)),
        format!("Output {}: {}", if output_is_folder { "folder" } else { "file" }, plain(output)),
    ];
    for (program, args) in steps {
        summary.push(format!("Runs {program} {}", args.first().map(String::as_str).filter(|a| !a.contains(['/', '\\'])).unwrap_or("")).trim_end().to_string());
    }
    if free_unknown {
        summary.push(format!("Warning: free disk space could not be checked (needs up to {})", gib(source_bytes)));
    }
    summary.push("Quality is not checked here: test the new file (Test model, or Tools → KLD) before you rely on it".into());
    Ok(json!({"method":"lowbit","tool":TOOLS[tool],"output":output,"source_bytes":source_bytes,"free_output_volume_bytes":free,
        "steps":steps.iter().map(|(p, a)| json!({"program":p,"args":a})).collect::<Vec<_>>(),
        "run_ready":blocker.is_none(),"blocker":blocker,"problems":problems,"summary":summary}))
}

fn tool_run(tool: usize, copy_first: &Option<(PathBuf, PathBuf)>, steps: &[(String, Vec<String>)], output: &Path, output_is_folder: bool, log: &mut dyn FnMut(&str)) -> io::Result<Value> {
    let started = std::time::Instant::now();
    if let Some((from, to)) = copy_first {
        log(&format!("Copying {} to {}", plain(from), plain(to)));
        std::fs::copy(from, to)?;
    }
    for (program, args) in steps {
        if ojon_backend::is_job_cancelled() {
            return Err(io::Error::other("cancelled"));
        }
        let exe = ojon_program(program).ok_or_else(|| io::Error::other(format!("{program} is not installed next to Ojon")))?;
        log(&format!("Running {program}"));
        let mut cmd = std::process::Command::new(exe);
        cmd.args(args);
        ojon_backend::jobs::run_with_log(&mut cmd, |line| log(line))?;
    }
    let bytes = if output_is_folder {
        std::fs::read_dir(output)?.flatten().filter_map(|e| e.metadata().ok()).map(|m| m.len()).sum()
    } else {
        std::fs::metadata(output)?.len()
    };
    Ok(json!({"accepted":false,"output":output,"output_bytes":bytes,"tool":TOOLS[tool],
        "task_quality_test":"NOT_RUN","runtime_load_test":"NOT_RUN",
        "headline":format!("{} finished; quality not tested yet", TOOLS[tool]),
        "summary":[format!("Output: {}", plain(output)),
            format!("Size: {} in {:.1} min", gib(bytes), started.elapsed().as_secs_f64() / 60.0),
            "Next: Test model, or measure it in Tools, before you use it".to_string()]}))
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

fn mixed_output_path(doc: &Value) -> io::Result<PathBuf> {
    let raw = doc["output"].as_str().map(str::trim).filter(|s| !s.is_empty())
        .ok_or_else(|| io::Error::other("mixed quant receipt is missing a valid output path"))?;
    let path = PathBuf::from(raw);
    if !path.is_file() {
        return Err(io::Error::other(format!("mixed quant receipt output does not exist: {}", plain(&path))));
    }
    Ok(path)
}

fn mixed_result(doc: &Value, output: &Path, receipt: &Path, recipe_name: &str, elapsed_secs: f64) -> Value {
    let bytes = doc["output_bytes"].as_u64().unwrap_or(0);
    let src_bytes = doc["source_bytes"].as_u64().unwrap_or(0);
    let kld = doc["verification"]["kld"]["mean"].as_f64();
    let pass = doc["verification"]["measured_within_budget"].as_bool();
    let status = match pass { Some(true) => "PASS", Some(false) => "FAIL", None => "NOT_RUN" };
    json!({"accepted": pass == Some(true), "task_quality_test": status, "output": output, "output_bytes": bytes, "receipt": receipt,
        "headline": match pass {
            Some(true) => "Mixed quant done: quality check passed",
            Some(false) => "Mixed quant done: quality check FAILED (try a bigger recipe)",
            None => "Mixed quant done; quality check NOT RUN",
        },
        "summary":[format!("Output: {}", plain(output)),
            format!("Size: {} (source {}, {:.0}%)", gib(bytes), gib(src_bytes), bytes as f64 * 100.0 / src_bytes.max(1) as f64),
            match kld { Some(k) => format!("Quality: mean KLD {k:.4} vs the source (pass <= {MIXED_PASS_KLD})"), None => "Quality: not measured (NOT_RUN)".into() },
            format!("Recipe {recipe_name}; built in {:.0} min; receipt {}", elapsed_secs / 60.0, plain(receipt))]})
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
            job.validate()?;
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
        MethodRequest::Mixed { source, recipe, recipe_name, output, quantizer, imatrix, corpus, chunks } => {
            let work = output.with_extension("ojon-work");
            std::fs::create_dir_all(&work)?;
            let settings = match (corpus, chunks) {
                (Some(corpus), Some(chunks)) => Some(ojon_backend::kld::KldSettings {
                    tool: ojon_backend::discovery::resolve_backend_command(BackendId::LlamaPerplexity, "llama-perplexity")?,
                    corpus: corpus.clone(), gpu_layers: 99, fit: true, context: 512, chunks: *chunks, device: None,
                }),
                _ => None,
            };
            let started = std::time::Instant::now();
            let receipt = ojon_backend::recipe_run::apply_recipe(source, &work, recipe, quantizer, imatrix.as_deref(), threads(),
                settings.as_ref().map(|s| (s, MIXED_PASS_KLD)), |line| log(line))?;
            let doc: Value = serde_json::from_slice(&std::fs::read(&receipt)?).map_err(io::Error::other)?;
            let built = mixed_output_path(&doc)?;
            std::fs::rename(&built, output)?;
            let _ = std::fs::remove_file(work.join("reference.logits"));
            Ok(mixed_result(&doc, output, &receipt, recipe_name, started.elapsed().as_secs_f64()))
        }
        MethodRequest::Tool { tool, copy_first, steps, output, output_is_folder, .. } => tool_run(*tool, copy_first, steps, output, *output_is_folder, log),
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
    fn low_bit_tools_build_their_program_steps() {
        let mut m = Methods { method: LOWBIT, ..Default::default() };
        let src = "M:/m/model-Q8_0.gguf";
        // Jote: needs recordings, checks the layer range, writes a folder.
        assert!(m.request(&ctx(src)).unwrap_err().contains("recordings"));
        m.files[F_SECOND] = "M:/m/rec".into();
        m.texts[T_LAYERS] = "zero-39".into();
        assert!(m.request(&ctx(src)).unwrap_err().contains("0-39"));
        m.texts[T_LAYERS] = "0-39".into();
        m.choices[C_BITS] = 1;
        let MethodRequest::Tool { steps, output, output_is_folder, .. } = m.request(&ctx(src)).unwrap() else { panic!() };
        assert!(output_is_folder);
        assert_eq!(output, PathBuf::from("M:/m/model-Q8_0-Ojon-Jote-q3"));
        assert_eq!(steps[0].0, "ojon_pooled_experts");
        assert_eq!(steps[0].1[3..], ["q3".to_string(), "0-39".to_string()]);
        // LDLQ: re-rounds a copy of the target, never the target itself.
        m.choices[C_TOOL] = TOOL_LDLQ;
        m.files[F_SECOND] = "M:/m/grams.bin".into();
        assert!(m.request(&ctx(src)).unwrap_err().contains("improve"));
        m.files[F_TARGET] = "M:/m/model-Q2_K.gguf".into();
        let MethodRequest::Tool { copy_first, steps, output, .. } = m.request(&ctx(src)).unwrap() else { panic!() };
        assert_eq!(output, PathBuf::from("M:/m/model-Q2_K-Ojon-LDLQ.gguf"));
        assert_eq!(copy_first, Some((PathBuf::from("M:/m/model-Q2_K.gguf"), output.clone())));
        assert_eq!(steps[0].1.last().map(PathBuf::from), Some(output));
        // Swap needs names; the names go between the paths and --confirm.
        m.choices[C_TOOL] = TOOL_SWAP;
        m.files[F_SECOND] = "M:/m/donor.gguf".into();
        m.texts[T_EXTRA].clear();
        assert!(m.request(&ctx(src)).unwrap_err().contains("tensor names"));
        m.texts[T_EXTRA] = "per_layer_token_embd.weight".into();
        let MethodRequest::Tool { steps, .. } = m.request(&ctx(src)).unwrap() else { panic!() };
        assert_eq!(steps[0].0, "ojon");
        assert_eq!(steps[0].1.first().map(String::as_str), Some("gguf-swap-tensor"));
        assert_eq!(steps[0].1.last().map(String::as_str), Some("--confirm"));
        // Vocabulary: default script, and no odd characters in the file name.
        m.choices[C_TOOL] = TOOL_VOCAB;
        m.texts[T_EXTRA].clear();
        let MethodRequest::Tool { output, .. } = m.request(&ctx(src)).unwrap() else { panic!() };
        assert_eq!(output, PathBuf::from("M:/m/model-Q8_0-Ojon-Vocab-bengali.gguf"));
        m.texts[T_EXTRA] = "../x".into();
        assert!(m.request(&ctx(src)).is_err());
        // Prune: plan then prune, from the same keep file.
        m.choices[C_TOOL] = TOOL_PRUNE;
        m.files[F_SECOND] = "M:/m/trace.json".into();
        m.texts[T_EXTRA] = "0".into();
        assert!(m.request(&ctx(src)).is_err());
        m.texts[T_EXTRA] = "128".into();
        let MethodRequest::Tool { steps, output, .. } = m.request(&ctx(src)).unwrap() else { panic!() };
        assert_eq!((steps.len(), steps[0].1[0].as_str(), steps[1].1[0].as_str()), (2, "plan", "prune"));
        assert_eq!(steps[0].1.last(), steps[1].1.get(2));
        assert_eq!(output, PathBuf::from("M:/m/model-Q8_0-Ojon-Prune128.gguf"));
    }

    #[test]
    fn low_bit_plan_reports_what_blocks_the_run() {
        let dir = std::env::temp_dir().join(format!("ojon-lowbit-plan-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("m.gguf");
        std::fs::write(&src, b"gguf").unwrap();
        let out = dir.join("m-Ojon-Trellis1.gguf");
        let steps = vec![("ojon_table_pack_missing_tool".to_string(), vec![src.to_string_lossy().into_owned()])];
        let v = tool_plan(TOOL_TRELLIS, &[src.clone(), dir.join("absent.bin")], &steps, &out, false).unwrap();
        assert_eq!(v["run_ready"], false);
        let problems: Vec<&str> = v["problems"].as_array().unwrap().iter().filter_map(Value::as_str).collect();
        assert!(problems.iter().any(|p| p.contains("not installed")));
        assert!(problems.iter().any(|p| p.contains("absent.bin")));
        assert!(v["summary"].as_array().unwrap().iter().any(|l| l.as_str().unwrap().contains("Quality is not checked")));
        let _ = std::fs::remove_dir_all(&dir);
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

    #[test]
    fn mixed_result_blocks_untested_and_rejects_missing_output() {
        let out = Path::new("out.gguf");
        let rec = Path::new("receipt.json");
        let untested = mixed_result(&json!({"output_bytes": 500, "source_bytes": 1000}), out, rec, "r", 60.0);
        assert_eq!(untested["accepted"], false);
        assert_eq!(untested["task_quality_test"], "NOT_RUN");
        let failed = mixed_result(&json!({"verification":{"measured_within_budget": false}}), out, rec, "r", 60.0);
        assert_eq!((failed["accepted"].as_bool(), failed["task_quality_test"].as_str()), (Some(false), Some("FAIL")));
        let passed = mixed_result(&json!({"verification":{"measured_within_budget": true}}), out, rec, "r", 60.0);
        assert_eq!((passed["accepted"].as_bool(), passed["task_quality_test"].as_str()), (Some(true), Some("PASS")));
        assert!(mixed_output_path(&json!({})).is_err());
        assert!(mixed_output_path(&json!({"output": ""})).is_err());
    }
}
