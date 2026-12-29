//! Kathamo desktop frontend for Ojon.
//! Kept separate from src/bin (Cargo's executable entry-point convention).
//! Ojon's native workstation shell, powered by Kathamo.
//! This optional frontend depends on ojon_backend; it is not a quantization engine.
//! All model details displayed here come from inspected files. No demo benchmarks.

use ojon_backend::cvector_import::recipe_from_control_vector;
use ojon_backend::{
    clear_job_cancel, discover_backends, discover_runtime_gpu_devices, finish_job_history,
    inspect_model_topology, is_job_cancelled, load_job_history, open_official_download_page,
    record_job_start, request_job_cancel, resolve_auto_runtime_device, save_job_history,
    update_job_stage, BackendId, FoundBackend, GgufSummary, HfFolderInfo, HfQuantizeResult,
    JobHistoryEntry, ModelProbe, ModelTopology, Precision, QuantizeResult, RuntimeGpuDevice,
    SmokeCapture,
};
use ojon_backend::{
    compile_activation_recipe, prepare_gguf_abliteration_value, prepare_uncensor_from_trace,
    run_gguf_abliteration, run_uncensor_from_trace,
};
use ojon_backend::{
    hf_python_path, inspect_gguf, inspect_hf_folder, prepare_gguf, prepare_hf, probe_model,
    quantize_gguf_with_log, quantize_hf_with_log, smoke_gguf_capture,
};
use ojon_backend::{load_settings, save_settings, LocalSettings};
use ojon_backend::{
    plan_optimize_workflow, OptimizeGoal, OptimizeWorkflowRequest,
};
use ojon_backend::{prepare_bench, resource_plan, run_bench, ResourceMode};
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};
use ui_core::{Rect, SizeConstraint, Vec2};
use ui_platform::winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::{ElementState, MouseButton, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{Key, NamedKey},
    window::{Icon, Window, WindowAttributes, WindowId},
};
use ui_platform::PointerState;
use ui_render::{CommandBuffer, CpuBackend, GpuBackend, RenderBackend, SoftwarePresenter};
use ui_widgets::{
    icon_cache::IconAtlas,
    KathamoUi,
};

use super::look;
use super::methods;
use super::screens;
use super::{job_events::{EventSender,DRAIN_BUDGET},model_library::{Discovery,ScanInput}};

// Native Windows clipboard: cheap path pasting without a browser/UI runtime.
// Safe only for CF_UNICODETEXT global-memory clipboard handles.
#[cfg(windows)]
fn clipboard_text() -> Option<String> {
    use windows_sys::Win32::System::DataExchange::{
        CloseClipboard, GetClipboardData, OpenClipboard,
    };
    use windows_sys::Win32::System::Memory::{GlobalLock, GlobalSize, GlobalUnlock};
    unsafe {
        if OpenClipboard(0) == 0 {
            return None;
        }
        // Win32 CF_UNICODETEXT is the documented clipboard format 13.
        let handle = GetClipboardData(13u32);
        if handle == 0 {
            CloseClipboard();
            return None;
        }
        let global = handle as *mut core::ffi::c_void;
        let size = GlobalSize(global) / 2;
        let ptr = GlobalLock(global) as *const u16;
        if ptr.is_null() {
            CloseClipboard();
            return None;
        }
        let limit = size.min(8192);
        let mut len = 0usize;
        while len < limit && *ptr.add(len) != 0 {
            len += 1;
        }
        let value = String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len));
        GlobalUnlock(global);
        CloseClipboard();
        Some(value)
    }
}

#[cfg(not(windows))]
fn clipboard_text() -> Option<String> {
    None
}

#[cfg(windows)]
fn pick_model_file() -> Option<PathBuf> {
    let script = "Add-Type -AssemblyName System.Windows.Forms; $f = New-Object System.Windows.Forms.OpenFileDialog; $f.Title = 'Select GGUF or Model File'; $f.Filter = 'AI Models (*.gguf;*.safetensors)|*.gguf;*.safetensors|All Files (*.*)|*.*'; if ($f.ShowDialog() -eq 'OK') { [Console]::Out.WriteLine($f.FileName) }";
    let out = std::process::Command::new("powershell")
        .args(["-NoProfile", "-Sta", "-Command", script])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!text.is_empty()).then(|| PathBuf::from(text))
}

#[cfg(not(windows))]
fn pick_model_file() -> Option<PathBuf> {
    None
}

/// Text placed inside a single-quoted PowerShell string. PowerShell ends such a string at the
/// ASCII quote and also at the curly quotes U+2018-U+201B, so a file named `a’; calc; ’.gguf`
/// could otherwise run a command. Each quote is doubled, which PowerShell reads as one literal
/// quote, so the name reaches the dialog unchanged.
#[cfg(any(windows, test))]
fn ps_single(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    for c in text.chars() {
        if matches!(c, '\'' | '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}') {
            out.push(c);
        }
        out.push(c);
    }
    out
}

/// Pick any input file with a title and a Windows dialog filter.
#[cfg(windows)]
fn pick_any_file(title: &str, filter: &str) -> Option<PathBuf> {
    let script = format!(
        "Add-Type -AssemblyName System.Windows.Forms; $f = New-Object System.Windows.Forms.OpenFileDialog; $f.Title = '{}'; $f.Filter = '{}'; if ($f.ShowDialog() -eq 'OK') {{ [Console]::Out.WriteLine($f.FileName) }}",
        ps_single(title),
        ps_single(filter)
    );
    let out = std::process::Command::new("powershell")
        .args(["-NoProfile", "-Sta", "-Command", &script])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!text.is_empty()).then(|| PathBuf::from(text))
}

#[cfg(not(windows))]
fn pick_any_file(_title: &str, _filter: &str) -> Option<PathBuf> {
    None
}

/// Pick an already installed binary/script; never run it during setup.
#[cfg(windows)]
fn pick_backend_file() -> Option<PathBuf> {
    let script = "Add-Type -AssemblyName System.Windows.Forms; $f = New-Object System.Windows.Forms.OpenFileDialog; $f.Title = 'Select installed backend'; $f.Filter = 'Backend executables (*.exe;*.cmd;*.py)|*.exe;*.cmd;*.py|All Files (*.*)|*.*'; if ($f.ShowDialog() -eq 'OK') { [Console]::Out.WriteLine($f.FileName) }";
    let output = std::process::Command::new("powershell")
        .args(["-NoProfile", "-Sta", "-Command", script])
        .output()
        .ok()?;
    let name = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    (!name.is_empty()).then(|| PathBuf::from(name))
}
#[cfg(not(windows))]
fn pick_backend_file() -> Option<PathBuf> { None }

#[cfg(windows)]
fn pick_folder(description: &str) -> Option<PathBuf> {
    let safe_desc = ps_single(description);
    let script = format!(
        "Add-Type -AssemblyName System.Windows.Forms; $f = New-Object System.Windows.Forms.FolderBrowserDialog; $f.Description = '{safe_desc}'; if ($f.ShowDialog() -eq 'OK') {{ [Console]::Out.WriteLine($f.SelectedPath) }}"
    );
    let out = std::process::Command::new("powershell")
        .args(["-NoProfile", "-Sta", "-Command", &script])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!text.is_empty()).then(|| PathBuf::from(text))
}

#[cfg(not(windows))]
fn pick_folder(_description: &str) -> Option<PathBuf> {
    None
}

#[cfg(windows)]
fn pick_save_gguf(initial_path: &str) -> Option<PathBuf> {
    let init = Path::new(initial_path.trim());
    let dir = init
        .parent()
        .filter(|p| !p.as_os_str().is_empty() && p.exists())
        .map(|p| ps_single(&p.to_string_lossy()))
        .unwrap_or_default();
    let name = init
        .file_name()
        .map(|n| ps_single(&n.to_string_lossy()))
        .unwrap_or_else(|| "quantized-model.gguf".into());
    let script = format!(
        "Add-Type -AssemblyName System.Windows.Forms; $f = New-Object System.Windows.Forms.SaveFileDialog; $f.Title = 'Save Quantized GGUF As'; $f.Filter = 'GGUF Models (*.gguf)|*.gguf|All Files (*.*)|*.*'; $f.FileName = '{name}'; if ('{dir}' -ne '') {{ $f.InitialDirectory = '{dir}' }}; if ($f.ShowDialog() -eq 'OK') {{ [Console]::Out.WriteLine($f.FileName) }}"
    );
    let out = std::process::Command::new("powershell")
        .args(["-NoProfile", "-Sta", "-Command", &script])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!text.is_empty()).then(|| PathBuf::from(text))
}

#[cfg(not(windows))]
fn pick_save_gguf(_initial_path: &str) -> Option<PathBuf> {
    None
}

fn open_folder_in_explorer(path: &Path) -> std::io::Result<()> {
    let dir = if path.is_dir() {
        path
    } else {
        path.parent().unwrap_or_else(|| Path::new("."))
    };
    #[cfg(windows)]
    {
        std::process::Command::new("explorer").arg(dir).spawn()?;
    }
    #[cfg(not(windows))]
    {
        std::process::Command::new("xdg-open").arg(dir).spawn()?;
    }
    Ok(())
}

/// The model's reply from the test tool's output: what follows the echoed question, up to
/// the tool's own speed line. The banner and command list before it are dropped.
fn reply_only(output: &str, prompt: &str) -> String {
    let text = output.replace("\r\n", "\n");
    let after = match text.rfind(prompt) {
        Some(at) => &text[at + prompt.len()..],
        None => text.as_str(),
    };
    let end = ["\n[ Prompt:", "\nExiting..."]
        .iter()
        .filter_map(|mark| after.find(mark))
        .min()
        .unwrap_or(after.len());
    after[..end].trim().to_string()
}

/// Where the look choice is kept: beside the settings file, so it follows the same
/// OJON_SETTINGS_PATH override.
fn ui_prefs_path() -> Option<PathBuf> {
    ojon_backend::settings_path()
        .ok()
        .and_then(|path| path.parent().map(|dir| dir.join("ui.json")))
}

fn load_light_theme() -> bool {
    ui_prefs_path()
        .and_then(|path| std::fs::read_to_string(path).ok())
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .is_some_and(|value| value["theme"] == "light")
}

fn save_light_theme(light: bool) {
    if let Some(path) = ui_prefs_path() {
        let theme = if light { "light" } else { "dark" };
        let _ = std::fs::write(path, serde_json::json!({ "theme": theme }).to_string());
    }
}

/// An overlay drawn over the current screen.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Modal {
    Pipeline,
    /// The setup assistant, at one of its four steps.
    Setup(usize),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Focus {
    Model,
    Output,
    Quantizer,
    Cvector,
    SdCli,
    Converter,
    Runtime,
    EvalServer,
    Benchmark,
    Prompt,
    GpuLayers,
    OptBaseline,
    OptCandidate,
    OptSuite,
    OptOutput,
    OptImatrix,
    OptTargetGb,
    OptSensitivity,
    OptPpl,
    OptMinSaving,
    OptMaxLoss,
    OptMaxPpl,
    OptRuntimeDevice,
    OptPrecisions,
    OptBenchPrompt,
    OptBenchGeneration,
    OptBenchRepetitions,
    OptSpeedRatio,
    UncTrace,
    UncOutput,
    UncStrength,
    UncBlock,
    UncPaired,
    UncRefusalSuite,
    UncTaskSuite,
    ComparePrompt,
    /// A typed setting of an extra Quantize method (index into its texts).
    Method(usize),
}

#[derive(Clone, PartialEq)]
struct UncensorRequest {
    source: PathBuf,
    trace: PathBuf,
    output: PathBuf,
    strength: f64,
    block: Option<usize>,
}

fn plan_uncensor(request: &UncensorRequest) -> std::io::Result<serde_json::Value> {
    if let Some(block) = request.block {
        let recipe = recipe_from_control_vector(&request.trace, block, request.strength)?;
        let plan = prepare_gguf_abliteration_value(&request.source, &recipe, &request.output)?;
        Ok(
            serde_json::json!({"model_edit":plan.as_json(),"activation_tensors":1,
            "direction_origin":"LLAMA_CPP_RESIDUAL_CONTROL_VECTOR","selected_block":block,
            "refusal_rate":"NOT_EVALUATED","capability_retention":"NOT_EVALUATED","status":"PLAN_ONLY"}),
        )
    } else if request.source.extension().and_then(|x| x.to_str()) == Some("gguf") {
        let activation = compile_activation_recipe(&request.trace, request.strength, true)?;
        let plan =
            prepare_gguf_abliteration_value(&request.source, &activation.recipe, &request.output)?;
        Ok(serde_json::json!({"model_edit":plan.as_json(),
            "activation_records":activation.records,"activation_tensors":activation.tensors,
            "activation_capture":"EXTERNAL_INSTRUMENTED_RUNTIME",
            "refusal_rate":"NOT_EVALUATED","capability_retention":"NOT_EVALUATED",
            "status":"PLAN_ONLY"}))
    } else {
        Ok(prepare_uncensor_from_trace(
            &request.source,
            &request.trace,
            &request.output,
            request.strength,
            true,
        )?
        .as_json())
    }
}

fn execute_uncensor(
    request: &UncensorRequest,
    mut log: impl FnMut(&str),
) -> std::io::Result<serde_json::Value> {
    if let Some(block) = request.block {
        let recipe = recipe_from_control_vector(&request.trace, block, request.strength)?;
        let plan = prepare_gguf_abliteration_value(&request.source, &recipe, &request.output)?;
        let model = run_gguf_abliteration(&plan, |line| log(line))?;
        Ok(serde_json::json!({"model":model,"activation_tensors":1,
            "direction_origin":"LLAMA_CPP_RESIDUAL_CONTROL_VECTOR","selected_block":block,
            "refusal_rate":"NOT_EVALUATED","capability_retention":"NOT_EVALUATED",
            "status":"EDITED_GGUF_NOT_VALIDATED"}))
    } else if request.source.extension().and_then(|x| x.to_str()) == Some("gguf") {
        let activation = compile_activation_recipe(&request.trace, request.strength, true)?;
        let plan =
            prepare_gguf_abliteration_value(&request.source, &activation.recipe, &request.output)?;
        let model = run_gguf_abliteration(&plan, |line| log(line))?;
        Ok(
            serde_json::json!({"model":model,"activation_records":activation.records,
            "activation_tensors":activation.tensors,"activation_capture":"EXTERNAL_INSTRUMENTED_RUNTIME",
            "refusal_rate":"NOT_EVALUATED","capability_retention":"NOT_EVALUATED",
            "status":"EDITED_GGUF_NOT_VALIDATED"}),
        )
    } else {
        let plan = prepare_uncensor_from_trace(
            &request.source,
            &request.trace,
            &request.output,
            request.strength,
            true,
        )?;
        run_uncensor_from_trace(&plan, |line| log(line))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DialogTarget {
    Source,
    Backend(Focus),
    MethodFile(usize),
    OptimizeOutput,
    UncensorOutput,
    ManualOutput,
    ResultsFolder,
}

enum WorkerEvent {
    DialogDone(DialogTarget, Option<PathBuf>),
    RuntimeDevices(Vec<RuntimeGpuDevice>),
    Inspected(Result<(GgufSummary, ModelProbe, Option<ModelTopology>), String>),
    HfInspected(Result<(HfFolderInfo, ModelProbe), String>),
    StandaloneProbed(Result<ModelProbe, String>),
    NativePlan(NativeQuantConfig, Result<serde_json::Value,String>),
    NativeRun(Result<serde_json::Value,String>),
    MethodPlan(methods::MethodRequest, Result<serde_json::Value, String>),
    MethodRun(Result<serde_json::Value, String>),
    Planned(Result<String, String>),
    OptimizerPlan(OptimizeWorkflowRequest, Result<serde_json::Value, String>),
    OptimizerRun(Result<serde_json::Value, String>),
    UncensorPlan(UncensorRequest, Result<serde_json::Value, String>),
    UncensorRun(Result<serde_json::Value, String>),
    UncensorAutoPlan(
        ojon_backend::uncensor_auto::UncensorAutoRequest,
        Result<serde_json::Value, String>,
    ),
    UncensorAutoRun(Result<serde_json::Value, String>),
    Quantized(Result<QuantizeResult, String>),
    HfQuantized(Result<HfQuantizeResult, String>),
    Smoke(Result<SmokeCapture, String>),
    Compare(screens::CompareResult),
    Bench(Result<(PathBuf, serde_json::Value), String>),
    BackendCapabilities(serde_json::Value),
    Stage(String),
    Log(String),
}

#[derive(Clone,Debug,PartialEq,Eq)]
struct NativeQuantConfig {
    source: PathBuf,
    output: PathBuf,
    six: bool,
    wan: bool,
    refine: bool,
}
fn native_source(source:&str)->bool{
    Path::new(source.trim()).extension().is_some_and(|e|e.eq_ignore_ascii_case("safetensors"))
}
fn native_config(source:&str,folder:&str,goal:usize,profile:usize,refine:bool)->NativeQuantConfig{
    let source=PathBuf::from(source.trim());
    let dir=if folder.trim().is_empty(){source.parent().unwrap_or(Path::new(".")).to_path_buf()}else{PathBuf::from(folder.trim())};
    let stem=source.file_stem().unwrap_or_default().to_string_lossy();
    let output=dir.join(format!("{stem}-Ojon-{}{}.safetensors",if goal==3{"W6A8"}else{"W4A8"},if refine{"-Refined"}else{""}));
    NativeQuantConfig{source,output,six:goal==3,wan:profile==1,refine}
}
impl NativeQuantConfig{
    fn request(&self)->ojon_backend::quant::w4a8::Request{
        use ojon_backend::quant::w4a8::{Bits,Request,h3_default_layers,wan_default_layers};
        Request{source:self.source.clone(),output:self.output.clone(),bits:if self.six{Bits::Six}else{Bits::Four},
            layers:if self.wan{wan_default_layers()}else{h3_default_layers()},
            threads:std::thread::available_parallelism().map(|n|n.get().saturating_sub(2).clamp(1,16)).unwrap_or(4)}
    }
    fn plan(&self)->std::io::Result<serde_json::Value>{
        use ojon_backend::quant::w4a8::convert::describe_plan_with_refinement;
        let mut plan=describe_plan_with_refinement(&self.request(),&Default::default(),self.refine)?;
        let parent=self.output.parent().filter(|p|!p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let resources=resource_plan(&self.source,parent,ResourceMode::Pack,"cpu")?;
        let disk=resources["free_output_volume_bytes"].as_u64();
        let ram=resources["free_host_ram_bytes"].as_u64();
        let needed=plan["estimated_output_bytes"].as_u64().unwrap_or(u64::MAX);
        let peak=plan["estimated_peak_ram_bytes"].as_u64().unwrap_or(u64::MAX);
        let disk_ok=disk.is_some_and(|n|n>=needed.saturating_add(512*1024*1024));
        let ram_ok=ram.is_some_and(|n|n>=peak.saturating_add(1024*1024*1024));
        plan["disk_space_verified"]=serde_json::json!(disk_ok);
        plan["ram_budget_verified"]=serde_json::json!(ram_ok);
        plan["free_output_volume_bytes"]=serde_json::json!(disk);
        plan["free_host_ram_bytes"]=serde_json::json!(ram);
        plan["run_ready"]=serde_json::json!(plan["run_ready"]==true&&disk_ok&&ram_ok);
        Ok(plan)
    }
}
struct Workstation {
    source: String,
    output: String,
    local_settings: LocalSettings,
    settings_load_failed: bool,
    quantizer: String,
    cvector: String,
    sd_cli: String,
    converter: String,
    runtime: String,
    eval_server: String,
    benchmark: String,
    prompt: String,
    gpu_layers: String,
    recipe: usize,
    format_tab: usize,
    workspace_tab: usize,
    optimize_settings_tab: usize,
    optimize_review_tab: usize,
    setup_view: bool,
    screen: look::Screen,
    scroll: f32,
    modal: Option<Modal>,
    compare_prompt: String,
    compare: Option<screens::CompareResult>,
    models: Vec<screens::ModelRow>,
    recipe_board: ojon_backend::quant::recipe_board::Board,
    model_paths: Vec<PathBuf>,
    discovery: Discovery,
    event_backlog: bool,
    dialog_open: bool,
    backends_expanded: bool,
    advanced_opt_expanded: bool,
    advanced_unc_expanded: bool,
    history_expanded: bool,
    backend_capabilities: Option<serde_json::Value>,
    detected_gpus: Vec<RuntimeGpuDevice>,
    gpu_discovery_running: bool,
    opt_baseline: String,
    opt_candidate: String,
    opt_suite: String,
    opt_output: String,
    opt_imatrix: String,
    /// Optional final size target in GB for the measured search (blank = smallest within the quality budget).
    opt_target_gb: String,
    opt_sensitivity: String,
    opt_ppl: String,
    opt_min_saving: String,
    opt_max_loss: String,
    opt_max_ppl: String,
    opt_goal: usize,
    opt_device: usize,
    opt_runtime_device: String,
    opt_precisions: String,
    opt_bench_prompt: String,
    opt_bench_generation: String,
    opt_bench_repetitions: String,
    opt_speed_ratio: String,
    opt_planned: Option<(OptimizeWorkflowRequest, serde_json::Value)>,
    opt_result: Option<serde_json::Value>,
    native_profile: usize,
    native_refine: bool,
    native_running: bool,
    native_planned: Option<(NativeQuantConfig,serde_json::Value)>,
    native_result: Option<serde_json::Value>,
    /// Extra Quantize methods; their choices stay in memory only.
    methods: methods::Methods,
    unc_trace: String,
    unc_output: String,
    unc_strength: String,
    unc_block: String,
    unc_planned: Option<(UncensorRequest, serde_json::Value)>,
    unc_result: Option<serde_json::Value>,
    unc_tab: usize,
    unc_paired: String,
    unc_refusal_suite: String,
    unc_task_suite: String,
    unc_auto_quantize: usize,
    unc_auto_planned: Option<(
        ojon_backend::uncensor_auto::UncensorAutoRequest,
        serde_json::Value,
    )>,
    unc_auto_result: Option<serde_json::Value>,
    focus: Option<Focus>,
    model: Option<GgufSummary>,
    model_topology: Option<ModelTopology>,
    hf_folder: Option<HfFolderInfo>,
    probe: Option<ModelProbe>,
    last_inference: Option<String>,
    last_benchmark: Option<(PathBuf, serde_json::Value)>,
    inspected_source: Option<String>,
    last_output: Option<(PathBuf, u64)>,
    started_at: Option<Instant>,
    last_elapsed: Option<Duration>,
    current_stage: String,
    completed_stages: Vec<String>,
    job_history: Vec<JobHistoryEntry>,
    history_rows: Vec<screens::HistoryRow>,
    log_tail: VecDeque<String>,
    status: String,
    busy: bool,
    tx: EventSender<WorkerEvent>,
    rx: mpsc::Receiver<WorkerEvent>,
    icons: IconAtlas,
    brand_tex_id: Option<u64>,
    backends: Vec<FoundBackend>,
    pointer: PointerState,
    click_pulse: bool,
    control_held: bool,
    select_all: bool,
    needs_redraw: bool,
}

fn history_rows(history:&[JobHistoryEntry])->Vec<screens::HistoryRow>{
    history.iter().rev().map(|job|{
        let name=Path::new(&job.source_model).file_name()
            .map(|n|n.to_string_lossy().into_owned()).unwrap_or_else(||job.source_model.clone());
        let workflow=match job.workflow.as_str() {
            "optimize_model"=>"Quantize", name if name.starts_with("uncensor")=>"Uncensor",name=>name,
        };
        let mut detail=String::with_capacity(workflow.len()+job.objective_or_mode.len()+job.current_stage.len()+14);
        for part in [workflow,job.objective_or_mode.as_str(),job.current_stage.as_str()] {
            if !part.trim().is_empty(){if !detail.is_empty(){detail.push_str("  ·  ");}detail.push_str(part);}
        }
        screens::HistoryRow{name,detail,state:job.status.clone(),
            action:if job.result_artifact.is_some(){Some("Load result")}
            else if job.status=="CHECKPOINT_RECOVERABLE"{Some("Recover")}else{None}}
    }).collect()
}
impl Workstation {
    fn new() -> Self {
        let (tx, rx) = EventSender::channel(|event| matches!(event, WorkerEvent::Log(_)));
        let (settings, settings_problem) = match load_settings() {
            Ok(value) => (value, None),
            Err(e) => (LocalSettings::default(), Some(e.to_string())),
        };
        let mut source = settings
            .last_model
            .as_deref()
            .filter(|path| Path::new(path).exists())
            .unwrap_or("")
            .to_string();
        let backends = if settings_problem.is_none() {
            ojon_backend::discovery::discover_backends_with_settings(&settings)
        } else {
            // Never silently pick a different executable if a preferences
            // file exists but could not be parsed.
            Vec::new()
        };
        let mut quantizer = backends
            .iter()
            .find(|b| b.spec.id == BackendId::LlamaQuantize)
            .and_then(|b| b.executable.as_ref())
            .map(|p| p.to_string_lossy().into_owned())
            .or_else(|| settings.backend("OJON_LLAMA_QUANTIZE").map(str::to_owned))
            .unwrap_or_else(|| "llama-quantize".to_owned());
        let mut converter = backends
            .iter()
            .find(|b| b.spec.id == BackendId::HfConverter)
            .and_then(|b| b.executable.as_ref())
            .map(|p| p.to_string_lossy().into_owned())
            .or_else(|| settings.backend("OJON_CONVERT_HF").map(str::to_owned))
            .unwrap_or_else(|| "convert_hf_to_gguf.py".to_owned());
        let mut runtime = backends
            .iter()
            .find(|b| b.spec.id == BackendId::LlamaCli)
            .and_then(|b| b.executable.as_ref())
            .map(|p| p.to_string_lossy().into_owned())
            .or_else(|| settings.backend("OJON_LLAMA_CLI").map(str::to_owned))
            .unwrap_or_else(|| "llama-cli".to_owned());
        let cvector = backends.iter()
            .find(|b| b.spec.id == BackendId::LlamaCvectorGenerator)
            .and_then(|b| b.executable.as_ref())
            .map(|p| p.to_string_lossy().into_owned())
            .or_else(|| settings.backend("OJON_LLAMA_CVECTOR").map(str::to_owned))
            .unwrap_or_else(|| "llama-cvector-generator".to_owned());
        let sd_cli = backends.iter()
            .find(|b| b.spec.id == BackendId::StableDiffusionCpp)
            .and_then(|b| b.executable.as_ref())
            .map(|p| p.to_string_lossy().into_owned())
            .or_else(|| settings.backend("OJON_SD_CLI").map(str::to_owned))
            .unwrap_or_else(|| "sd-cli".to_owned());
        let eval_server = backends
            .iter()
            .find(|b| b.spec.id == BackendId::LlamaServer)
            .and_then(|b| b.executable.as_ref())
            .map(|path| path.to_string_lossy().into_owned())
            .or_else(|| settings.backend("OJON_LLAMA_SERVER").map(str::to_owned))
            .unwrap_or_default();
        let benchmark = backends
            .iter()
            .find(|b| b.spec.id == BackendId::LlamaBench)
            .and_then(|b| b.executable.as_ref())
            .map(|p| p.to_string_lossy().into_owned())
            .or_else(|| settings.backend("OJON_LLAMA_BENCH").map(str::to_owned))
            .unwrap_or_else(|| "llama-bench".to_owned());
        let mut args = std::env::args_os().skip(1);
        while let Some(key) = args.next() {
            match key.to_str() {
                Some("--model") => {
                    if let Some(s) = args.next() {
                        source = s.to_string_lossy().into_owned();
                    }
                }
                Some("--quantizer") => {
                    if let Some(s) = args.next() {
                        quantizer = s.to_string_lossy().into_owned();
                    }
                }
                Some("--converter") => {
                    if let Some(s) = args.next() {
                        converter = s.to_string_lossy().into_owned();
                    }
                }
                Some("--runtime") => {
                    if let Some(s) = args.next() {
                        runtime = s.to_string_lossy().into_owned();
                    }
                }
                _ => {}
            }
        }
        let initial_opt_output = settings.output_directory.clone().unwrap_or_else(|| {
            Path::new(&source)
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default()
        });
        let output = default_output_in(&source, Precision::default(), &initial_opt_output);
        let detected_gpus = Vec::new();
        let job_history = load_job_history().unwrap_or_default();
        let setup_view = !backends.iter().any(|b| b.installed());
        look::set_light(load_light_theme());
        Self {
            source, output, quantizer, cvector, sd_cli, converter, runtime, eval_server, benchmark,
            local_settings:settings.clone(),
            settings_load_failed:settings_problem.is_some(),
            prompt: "Explain in one sentence what a quantized language model is.".into(),
            gpu_layers: settings.gpu_layers.to_string(),
            recipe: 0,
            format_tab: 0,
            workspace_tab: 0,
            optimize_settings_tab: 0,
            optimize_review_tab: 0,
            setup_view,
            screen: look::Screen::Home,
            scroll: 0.0,
            // First run with no tools found: start with the setup assistant.
            modal: if setup_view { Some(Modal::Setup(0)) } else { None },
            compare_prompt: String::new(),
            compare: None,
            models: Vec::new(),
            recipe_board: Default::default(),
            model_paths: Vec::new(),
            discovery: Discovery::default(),
            event_backlog: false,
            dialog_open: false,
            backends_expanded: false,
            advanced_opt_expanded: false,
            advanced_unc_expanded: false,
            history_expanded: false,
            backend_capabilities:None,
            detected_gpus,
            gpu_discovery_running: false,
            opt_baseline: String::new(),
            opt_candidate: String::new(),
            opt_suite: String::new(),
            opt_output: initial_opt_output,
            opt_imatrix: String::new(),
            opt_target_gb: String::new(),
            opt_sensitivity: String::new(),
            opt_ppl: String::new(),
            opt_min_saving: settings.min_saving_percent.to_string(),
            opt_max_loss: settings.max_loss_points.to_string(),
            opt_max_ppl: settings.max_ppl_regression_pct.to_string(),
            opt_goal: match settings.optimization_goal.as_str(){
                "smallest"=>1,"fastest"=>2,"maximum_quality"=>3,_=>0
            },
            opt_device:match settings.preferred_device.as_str(){
                "cpu"=>1,"cuda"=>2,"xpu"=>3,"vulkan"=>4,_=>0
            },
            opt_runtime_device:settings.runtime_device.clone().unwrap_or_default(),
            opt_precisions:settings.precision_candidates.clone().unwrap_or_default(),
            opt_bench_prompt:settings.bench_prompt_tokens.to_string(),
            opt_bench_generation:settings.bench_generation_tokens.to_string(),
            opt_bench_repetitions:settings.bench_repetitions.to_string(),
            opt_speed_ratio:settings.balanced_min_speed_ratio.to_string(),
            opt_planned: None,
            opt_result: None,
            native_profile:0,native_refine:true,native_running:false,native_planned:None,native_result:None,
            methods: methods::Methods::default(),
            unc_trace:String::new(),
            unc_output:String::new(),
            unc_strength:"0.7".into(),
            unc_block:String::new(),
            unc_planned:None,
            unc_result:None,
            unc_tab:0,
            unc_paired:String::new(),
            unc_refusal_suite:String::new(),
            unc_task_suite:String::new(),
            unc_auto_quantize:0,
            unc_auto_planned:None,
            unc_auto_result:None,
            focus: None,
            model: None,
            model_topology: None,
            hf_folder: None,
            probe: None,
            last_inference: None,
            last_benchmark: None,
            inspected_source: None,
            last_output: None,
            started_at: None,
            last_elapsed: None,
            current_stage: "Idle".into(),
            completed_stages: Vec::new(),
            history_rows: history_rows(&job_history),
            job_history,
            log_tail: VecDeque::new(),
            status:settings_problem.map(|e|format!(
                "Local settings could not be loaded: {e}. Check ojon settings show; original file untouched."
            )).unwrap_or_else(||"Choose a model to begin, or drop a GGUF file or model folder on the window.".into()),
            busy: false,
            tx, rx,
            icons: IconAtlas::new(),
            brand_tex_id: None,
            backends,
            pointer: PointerState::default(),
            click_pulse: false,
            control_held: false,
            select_all: false,
            needs_redraw: true,
        }
    }
    /// Save only user preferences. CLI overrides and inferred runtime
    /// capabilities are deliberately not treated as verified settings.
    fn persist_local_settings(&mut self, show_success: bool) {
        if self.settings_load_failed {
            self.status="Settings file is invalid. Repair it with the CLI or restore a backup before saving GUI preferences.".into();
            self.needs_redraw = true;
            return;
        }
        let mut next = self.local_settings.clone();
        next.last_model = Some(self.source.trim().to_string()).filter(|v| !v.is_empty());
        next.model_directory = next
            .last_model
            .as_deref()
            .and_then(|v| Path::new(v).parent())
            .filter(|v| !v.as_os_str().is_empty())
            .map(|v| v.to_string_lossy().into_owned())
            .or_else(|| next.model_directory.clone());
        next.output_directory = Some(self.opt_output.trim().to_string()).filter(|v| !v.is_empty());
        for (key, value, default) in [
            (
                "OJON_LLAMA_QUANTIZE",
                self.quantizer.trim(),
                "llama-quantize",
            ),
            (
                "OJON_CONVERT_HF",
                self.converter.trim(),
                "convert_hf_to_gguf.py",
            ),
            ("OJON_LLAMA_CLI", self.runtime.trim(), "llama-cli"),
            ("OJON_LLAMA_CVECTOR", self.cvector.trim(), "llama-cvector-generator"),
            ("OJON_SD_CLI", self.sd_cli.trim(), "sd-cli"),
            ("OJON_LLAMA_SERVER", self.eval_server.trim(), "llama-server"),
            ("OJON_LLAMA_BENCH", self.benchmark.trim(), "llama-bench"),
        ] {
            if value.is_empty() || value == default {
                next.backend_paths.remove(key);
            } else {
                next.backend_paths.insert(key.to_owned(), value.to_owned());
            }
        }
        next.optimization_goal = match self.opt_goal {
            1 => "smallest",
            2 => "fastest",
            3 => "maximum_quality",
            _ => "balanced",
        }
        .into();
        next.preferred_device = match self.opt_device {
            1 => "cpu",
            2 => "cuda",
            3 => "xpu",
            4 => "vulkan",
            _ => "auto",
        }
        .into();
        next.runtime_device = if matches!(self.opt_device, 2..=4) {
            Some(self.opt_runtime_device.trim().to_string()).filter(|v| !v.is_empty())
        } else {
            None
        };
        next.precision_candidates =
            Some(self.opt_precisions.trim().to_string()).filter(|v| !v.is_empty());
        let parsed = (|| {
            next.min_saving_percent = self
                .opt_min_saving
                .trim()
                .parse::<f64>()
                .map_err(|_| "Invalid minimum size saving")?;
            next.max_loss_points = self
                .opt_max_loss
                .trim()
                .parse::<f64>()
                .map_err(|_| "Invalid maximum task quality loss")?;
            next.max_ppl_regression_pct = self
                .opt_max_ppl
                .trim()
                .parse::<f64>()
                .map_err(|_| "Invalid maximum PPL regression")?;
            next.gpu_layers = self
                .gpu_layers
                .trim()
                .parse::<u32>()
                .map_err(|_| "Invalid GPU layer count")?;
            next.bench_prompt_tokens = self
                .opt_bench_prompt
                .trim()
                .parse::<u32>()
                .map_err(|_| "Invalid benchmark prefill tokens")?;
            next.bench_generation_tokens = self
                .opt_bench_generation
                .trim()
                .parse::<u32>()
                .map_err(|_| "Invalid benchmark decode tokens")?;
            next.bench_repetitions = self
                .opt_bench_repetitions
                .trim()
                .parse::<u32>()
                .map_err(|_| "Invalid benchmark repetitions")?;
            next.balanced_min_speed_ratio = self
                .opt_speed_ratio
                .trim()
                .parse::<f64>()
                .map_err(|_| "Invalid Balanced speed ratio")?;
            next.validate().map_err(|_| "Invalid preference value")
        })();
        if let Err(error) = parsed {
            self.status = format!("Preferences not saved: {error}");
            self.needs_redraw = true;
            return;
        }
        match save_settings(&next) {
            Ok(path) => {
                self.local_settings = next;
                if show_success {
                    self.status = format!("Local preferences saved: {}", path.display());
                    self.needs_redraw = true;
                }
            }
            Err(e) => {
                self.status = format!("Cannot save local preferences: {e}");
                self.needs_redraw = true;
                eprintln!("Ojon local settings save failed: {e}");
            }
        }
    }
    /// Open one of the top-bar places. Tools and Setup are the full manual workstation.
    fn go_to(&mut self, screen: look::Screen) {
        self.screen = screen;
        self.scroll = 0.0;
        self.setup_view = screen == look::Screen::Setup;
        if screen == look::Screen::Models {
            self.refresh_models();
        }
        if screen == look::Screen::Recipes {
            self.reload_recipes();
        }
        self.needs_redraw = true;
    }

    // Driver/runtime probes must never delay drawing or handling input.
    fn start_gpu_discovery(&mut self) {
        if self.gpu_discovery_running {
            return;
        }
        self.gpu_discovery_running = true;
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(WorkerEvent::RuntimeDevices(discover_runtime_gpu_devices()));
        });
    }

    /// Read the measured-results ledger and the stored family recipes (small files, UI thread).
    fn reload_recipes(&mut self) {
        let library = ojon_backend::quant::recipe_library::library_dir().ok();
        let saved = ojon_backend::quant::recipe_board::saved_results_folder();
        let results = saved.as_deref().map(Path::new);
        self.recipe_board = ojon_backend::quant::recipe_board::load(results, library.as_deref());
        self.needs_redraw = true;
    }
    /// A native dialog waits for the user on its own thread. Its completion
    /// is not a conversion/job completion and must not reset the busy ledger.
    fn open_dialog(
        &mut self,
        target: DialogTarget,
        pick: impl FnOnce() -> Option<PathBuf> + Send + 'static,
    ) {
        if self.dialog_open || self.busy {
            return;
        }
        self.dialog_open = true;
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(WorkerEvent::DialogDone(target, pick()));
        });
    }

    fn finish_dialog(&mut self, target: DialogTarget, path: Option<PathBuf>) {
        self.dialog_open = false;
        let Some(picked) = path else { return; };
        if self.busy {
            return;
        }
        let value = picked.to_string_lossy().into_owned();
        match target {
            DialogTarget::Source => self.set_source(&picked),
            DialogTarget::Backend(target) => {
                match target {
                    Focus::Quantizer => self.quantizer = value,
                    Focus::Cvector => self.cvector = value,
                    Focus::SdCli => self.sd_cli = value,
                    Focus::Runtime => self.runtime = value,
                    Focus::Converter => self.converter = value,
                    Focus::EvalServer => self.eval_server = value,
                    Focus::Benchmark => self.benchmark = value,
                    _ => return,
                }
                self.persist_local_settings(true);
            }
            DialogTarget::MethodFile(id) => self.methods.files[id] = value,
            DialogTarget::OptimizeOutput => {
                let generated = self.output
                    == default_output_in(&self.source, self.precision(), &self.opt_output);
                self.opt_output = value;
                if generated {
                    self.output = default_output_in(&self.source, self.precision(), &self.opt_output);
                }
                self.persist_local_settings(false);
            }
            DialogTarget::UncensorOutput => {
                self.unc_output = value;
                self.persist_local_settings(false);
            }
            DialogTarget::ManualOutput => {
                self.output = value;
                if let Some(parent) = picked.parent().filter(|p| !p.as_os_str().is_empty()) {
                    self.opt_output = parent.to_string_lossy().into_owned();
                    self.persist_local_settings(false);
                }
                self.last_output = None;
            }
            DialogTarget::ResultsFolder => {
                if let Err(e) = ojon_backend::quant::recipe_board::save_results_folder(&value) {
                    self.status = format!("Cannot save the results folder: {e}");
                }
                self.reload_recipes();
            }
        }
        self.needs_redraw = true;
    }

    fn choose_results_folder(&mut self) {
        self.open_dialog(DialogTarget::ResultsFolder, || {
            pick_folder("Folder with your measured results (OJON_PRODUCTION_RESULTS.csv)")
        });
    }

    /// Snapshot model locations on the UI thread, then scan on one worker.
    fn refresh_models(&mut self) {
        let input=ScanInput::new(&self.source,&self.job_history,self.local_settings.model_directory.as_deref(),
            [&self.opt_output,&self.unc_output]);
        if let Err(e)=self.discovery.request(input){self.status=format!("Cannot scan models: {e}");}
        self.needs_redraw=true;
    }
    fn poll_models(&mut self) {
        match self.discovery.poll(){
            Ok(Some(result))=>{self.models=result.rows;self.model_paths=result.paths;self.needs_redraw=true;}
            Ok(None)=>{},
            Err(e)=>{self.status=format!("Cannot scan models: {e}");self.needs_redraw=true;}
        }
    }

    fn rescan_backends(&mut self) {
        self.backend_capabilities = None;
        self.backends = discover_backends();
        if self.converter.trim() == "convert_hf_to_gguf.py" || self.converter.trim().is_empty() {
            if let Some(path) = self
                .backends
                .iter()
                .find(|b| b.spec.id == BackendId::HfConverter)
                .and_then(|b| b.executable.as_ref())
            {
                self.converter = path.to_string_lossy().into_owned();
            }
        }
        if self.quantizer.trim() == "llama-quantize" || self.quantizer.trim().is_empty() {
            if let Some(path) = self
                .backends
                .iter()
                .find(|b| b.spec.id == BackendId::LlamaQuantize)
                .and_then(|b| b.executable.as_ref())
            {
                self.quantizer = path.to_string_lossy().into_owned();
            }
        }
        if self.runtime.trim() == "llama-cli" || self.runtime.trim().is_empty() {
            if let Some(path) = self
                .backends
                .iter()
                .find(|b| b.spec.id == BackendId::LlamaCli)
                .and_then(|b| b.executable.as_ref())
            {
                self.runtime = path.to_string_lossy().into_owned();
            }
        }
        if self.cvector.trim() == "llama-cvector-generator" || self.cvector.trim().is_empty() {
            if let Some(path) = self.backends.iter()
                .find(|b| b.spec.id == BackendId::LlamaCvectorGenerator)
                .and_then(|b| b.executable.as_ref()) {
                self.cvector = path.to_string_lossy().into_owned();
            }
        }
        if self.sd_cli.trim() == "sd-cli" || self.sd_cli.trim().is_empty() {
            if let Some(path) = self.backends.iter()
                .find(|b| b.spec.id == BackendId::StableDiffusionCpp)
                .and_then(|b| b.executable.as_ref()) {
                self.sd_cli = path.to_string_lossy().into_owned();
            }
        }
        let installed = self.backends.iter().filter(|b| b.installed()).count();
        self.status = format!("{installed} known backend executable(s) detected. Discovery alone does not confirm compatibility.");
        self.needs_redraw = true;
        self.start_gpu_discovery();
    }

    /// Respect the executable paths currently shown in Kathamo. Saved
    /// preferences are not a prerequisite for an explicit per-run override.
    /// In particular, selecting a SYCL or Vulkan llama-cli must not
    /// accidentally run the first CUDA binary discovered at startup.
    fn selected_backends(&self) -> Vec<FoundBackend> {
        let mut found = self.backends.clone();
        for (id, current, default) in [
            (
                BackendId::LlamaQuantize,
                self.quantizer.trim(),
                "llama-quantize",
            ),
            (BackendId::LlamaCli, self.runtime.trim(), "llama-cli"),
            (BackendId::LlamaCvectorGenerator, self.cvector.trim(), "llama-cvector-generator"),
            (BackendId::StableDiffusionCpp, self.sd_cli.trim(), "sd-cli"),
            (
                BackendId::LlamaServer,
                self.eval_server.trim(),
                "llama-server",
            ),
            (BackendId::LlamaBench, self.benchmark.trim(), "llama-bench"),
            (
                BackendId::HfConverter,
                self.converter.trim(),
                "convert_hf_to_gguf.py",
            ),
        ] {
            if current.is_empty() || current == default {
                continue;
            }
            if let Some(backend) = found.iter_mut().find(|item| item.spec.id == id) {
                let path = PathBuf::from(current);
                backend.executable = path.is_file().then_some(path);
                backend.found_via = Some("Kathamo selected executable");
            }
        }
        found
    }
    /// Explicit bounded tool probes, never an implicit model load.
    fn start_capability_probe(&mut self) {
        if self.busy {
            return;
        }
        let tools = self.selected_backends();
        let tx = self.tx.clone();
        self.backend_capabilities = None;
        self.busy = true;
        self.started_at = Some(Instant::now());
        self.status =
            "Probing selected local executables (no model inference or quantization)...".into();
        self.needs_redraw = true;
        std::thread::spawn(move || {
            let receipt = ojon_backend::probe_backend_capabilities(&tools);
            let _ = tx.send(WorkerEvent::BackendCapabilities(receipt));
        });
    }

    #[allow(dead_code)]
    fn hf_converter(&self) -> &str {
        &self.converter
    }
    fn precision(&self) -> Precision {
        match self.recipe {
            1 => Precision::Q4KM,
            2 => Precision::Q3KM,
            3 => Precision::Q6K,
            _ => Precision::Q5KM,
        }
    }
    fn set_source(&mut self, path: &Path) {
        if self.busy {
            self.status =
                "A job is already running. Finish it before importing a different model.".into();
            self.needs_redraw = true;
            return;
        }
        self.source = path.to_string_lossy().into_owned();
        self.model = None;
        self.model_topology = None;
        self.hf_folder = None;
        self.probe = None;
        self.last_inference = None;
        self.inspected_source = None;
        self.last_output = None;
        self.opt_planned = None;
        self.opt_result = None;
        self.native_planned=None;
        self.native_result=None;
        self.methods.planned = None;
        self.methods.result = None;
        let parent_dir = path
            .parent()
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_default();
        if self.opt_output.trim().is_empty() {
            self.opt_output = parent_dir.clone();
        }
        if self.unc_output.trim().is_empty() {
            self.unc_output = parent_dir;
        }
        self.output = default_output_in(&self.source, self.precision(), &self.opt_output);
        self.status = "Model selected. Inspecting architecture and hardware fit...".into();
        self.needs_redraw = true;
        self.persist_local_settings(false);
        self.start_inspect();
    }
    fn start_inspect(&mut self) {
        if self.busy {
            return;
        }
        self.inspected_source = None;
        self.model = None;
        self.model_topology = None;
        self.hf_folder = None;
        self.probe = None;
        self.last_output = None;
        let model = PathBuf::from(self.source.trim());
        if self.source.trim().is_empty() {
            self.status = "Choose a GGUF file or local HF model folder first.".into();
            return;
        }
        let tx = self.tx.clone();
        if self.output.trim().is_empty() {
            self.output = default_output_in(&self.source, self.precision(), &self.opt_output);
        }
        self.status =
            "Reading model metadata and tensor topology without loading weights...".into();
        self.current_stage = "Inspecting model metadata".into();
        self.inspected_source = Some(self.source.clone());
        self.started_at = Some(Instant::now());
        self.busy = true;
        self.needs_redraw = true;
        std::thread::spawn(move || {
            if model.is_dir() {
                let result = inspect_hf_folder(&model)
                    .and_then(|info| probe_model(&model).map(|p| (info, p)))
                    .map_err(|e| e.to_string());
                let _ = tx.send(WorkerEvent::HfInspected(result));
            } else if model
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|s| s.eq_ignore_ascii_case("gguf"))
            {
                let result = inspect_gguf(&model)
                    .and_then(|info| {
                        let topo = inspect_model_topology(&model).ok();
                        probe_model(&model).map(|p| (info, p, topo))
                    })
                    .map_err(|e| e.to_string());
                let _ = tx.send(WorkerEvent::Inspected(result));
            } else {
                let result = probe_model(&model).map_err(|e| e.to_string());
                let _ = tx.send(WorkerEvent::StandaloneProbed(result));
            }
        });
    }
    /// KLD recipe search, plan mode. Uses the manual-tools source/output/quantizer
    /// and the Optimize tab's held-out perplexity corpus. Writes recipe-plan.json
    /// and reports the probe count; executing is a deliberate CLI step.
    fn start_recipe_plan(&mut self) {
        if self.busy {
            return;
        }
        let corpus = self.opt_ppl.trim().to_owned();
        if corpus.is_empty() {
            self.status = "Set the held-out perplexity corpus (Optimize Model > settings) first; the recipe search measures KL divergence over it.".into();
            self.needs_redraw = true;
            return;
        }
        let (source, output, tool) = (self.source.clone(), self.output.clone(), self.quantizer.clone());
        let tx = self.tx.clone();
        self.busy = true;
        self.started_at = Some(Instant::now());
        self.status = "Reading the original GGUF and listing the recipe probes (no quantization)...".into();
        self.needs_redraw = true;
        std::thread::spawn(move || {
            let threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4);
            let res = (|| -> Result<String, String> {
                let perplexity = ojon_backend::discovery::resolve_backend_command(
                    ojon_backend::discovery::BackendId::LlamaPerplexity,
                    "llama-perplexity",
                )
                .map_err(|e| e.to_string())?;
                let plan = ojon_backend::recipe_run::prepare_recipe(ojon_backend::recipe_run::RecipeJob {
                    source: PathBuf::from(source.trim()),
                    output_dir: PathBuf::from(output.trim()),
                    base: "q5_k",
                    floor: "iq2_s",
                    budget_kld: 0.01,
                    quantize_tool: PathBuf::from(tool.trim()),
                    imatrix: None,
                    imatrix_tool: None,
                    threads,
                    kld: ojon_backend::kld::KldSettings {
                        tool: perplexity,
                        corpus: PathBuf::from(corpus),
                        gpu_layers: 99,
                        fit: true,
                        context: 512,
                        chunks: 40,
                        device: None,
                    },
                    keep_probes: false,
                    budget_p99: None,
                    resume: false,
                    eval_corpus: None,
                    refine_boundaries: true, target_bytes: None,
                    from_q8: ojon_backend::recipe_run::source_is_q8(std::path::Path::new(source.trim())),
                })
                .map_err(|e| e.to_string())?;
                let path = plan.write_plan().map_err(|e| e.to_string())?;
                Ok(format!(
                    "Recipe plan written: {} classes, {} probes, {} quantizations at base q5_k / floor iq2_s / budget 0.01 mean KLD.                      Run it with: ojon recipe-run <source> <output> --corpus <corpus> --imatrix auto --ngl auto --confirm. Plan: {}",
                    plan.present.len(),
                    plan.probes.len(),
                    plan.probes.len() + 2,
                    ojon_backend::recipe_run::plain(&path)
                ))
            })();
            let _ = tx.send(WorkerEvent::Planned(res));
        });
    }

    fn start_plan(&mut self) {
        if self.busy {
            return;
        }
        if !self.ready_to_convert() {
            self.status = "Import and inspect a compatible GGUF or HF folder before planning. GGUF is the only connected quantization format.".into();
            self.needs_redraw = true;
            return;
        }
        let (source, output, tool, converter, python, precision) = (
            self.source.clone(),
            self.output.clone(),
            self.quantizer.clone(),
            self.converter.clone(),
            hf_python_path(),
            self.precision(),
        );
        let tx = self.tx.clone();
        self.busy = true;
        self.started_at = Some(Instant::now());
        self.status = "Checking source/output safety with installed public backends...".into();
        self.needs_redraw = true;
        std::thread::spawn(move || {
            let threads = std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(4);
            let res = if Path::new(source.trim()).is_dir() {
                prepare_hf(
                    Path::new(source.trim()), Path::new(output.trim()), Path::new(converter.trim()),
                    &python, Path::new(tool.trim()), precision, threads,
                ).map(|p| format!(
                    "HF conversion to {} prepared. {} source bytes; large temporary GGUF and RAM required. Architecture compatibility unverified.",
                    p.precision, p.source.source_weight_bytes
                ))
            } else {
                prepare_gguf(
                    Path::new(source.trim()), Path::new(output.trim()),
                    Path::new(tool.trim()), precision, threads,
                ).map(|p| format!(
                    "GGUF conversion to {} prepared. Source: {} bytes. RAM/scratch unknown.",
                    p.precision, p.source_info.file_bytes
                ))
            }.and_then(|summary| {
                let output_path = Path::new(output.trim());
                let parent = output_path.parent().filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new("."));
                let capacity = resource_plan(
                    Path::new(source.trim()), parent, ResourceMode::Gguf, "cpu"
                )?;
                let disk = capacity["free_output_volume_bytes"].as_u64()
                    .map(|v| format!("{:.1} GiB", v as f64 / 1_073_741_824.0))
                    .unwrap_or_else(|| "UNKNOWN".into());
                let ram = capacity["free_host_ram_bytes"].as_u64()
                    .map(|v| format!("{:.1} GiB", v as f64 / 1_073_741_824.0))
                    .unwrap_or_else(|| "UNKNOWN".into());
                let status = capacity["status"].as_str().unwrap_or("unverified");
                Ok(format!(
                    "{summary} Resource policy: {status}; available host RAM {ram}; free output volume {disk}. These are measured free capacities, NOT peak quantizer requirements."
                ))
            }).map_err(|e| e.to_string());
            let _ = tx.send(WorkerEvent::Planned(res));
        });
    }
    /// Read-only settings capture. The visual inputs are simple model-independent
    /// strings; this converts them to a strongly validated backend request.
    fn optimize_request(&self) -> Result<OptimizeWorkflowRequest, String> {
        let source = self.source.trim();
        if source.is_empty() {
            return Err("Choose a model first".into());
        }
        let mut req = OptimizeWorkflowRequest::new(PathBuf::from(source));
        let server = self.eval_server.trim();
        if !server.is_empty() && server != "llama-server" {
            req.server_tool = Some(PathBuf::from(server));
        }
        req.goal = match self.opt_goal {
            1 => OptimizeGoal::Smallest,
            2 => OptimizeGoal::Fastest,
            3 => OptimizeGoal::MaximumQuality,
            _ => OptimizeGoal::Balanced,
        };
        req.device = match self.opt_device {
            1 => "cpu",
            2 => "cuda",
            3 => "xpu",
            4 => "vulkan",
            _ => "auto",
        }
        .into();
        if matches!(self.opt_device, 2..=4) {
            req.runtime_device =
                Some(self.opt_runtime_device.trim().to_string()).filter(|v| !v.is_empty());
            req.gpu_layers = self
                .gpu_layers
                .trim()
                .parse::<i32>()
                .map_err(|_| "GPU offload layers must be an integer")?;
        }
        let recipe = self.opt_precisions.trim();
        if !recipe.is_empty() {
            req.precision_candidates = Some(
                ojon_backend::parse_precisions(recipe)
                    .map_err(|e| format!("Guided precisions: {e}"))?,
            );
        }
        req.bench_prompt_tokens = self
            .opt_bench_prompt
            .trim()
            .parse()
            .map_err(|_| "Benchmark prefill tokens must be an integer")?;
        req.bench_generation_tokens = self
            .opt_bench_generation
            .trim()
            .parse()
            .map_err(|_| "Benchmark decode tokens must be an integer")?;
        req.bench_repetitions = self
            .opt_bench_repetitions
            .trim()
            .parse()
            .map_err(|_| "Benchmark repetitions must be an integer")?;
        req.balanced_min_speed_ratio = self
            .opt_speed_ratio
            .trim()
            .parse()
            .map_err(|_| "Balanced minimum speed ratio must be numeric")?;
        let baseline = self.opt_baseline.trim();
        if !baseline.is_empty() {
            req.current_baseline = Some(PathBuf::from(baseline));
        }
        let candidate = self.opt_candidate.trim();
        if !candidate.is_empty() {
            req.candidates
                .push(("smaller".into(), PathBuf::from(candidate)));
        }
        let suite = self.opt_suite.trim();
        if !suite.is_empty() {
            req.suite = Some(PathBuf::from(suite));
        } else {
            // One-click default: the bundled structural sanity suite keeps the
            // guided search functional without user benchmark data. It is
            // explicitly a MINIMUM gate, not a representative benchmark.
            req.suite = ojon_backend::discovery::bundled_data_file("sanity-tasks.json");
        }
        let output = self.opt_output.trim();
        if !output.is_empty() {
            req.output_dir = Some(PathBuf::from(output));
        } else {
            req.output_dir = Path::new(source).parent().map(Path::to_path_buf);
        }
        let sensitivity = self.opt_sensitivity.trim();
        if !sensitivity.is_empty() {
            req.tensor_sensitivity = Some(PathBuf::from(sensitivity));
        }
        req.target_bytes = self.opt_target_gb.trim().parse::<f64>().ok()
            .filter(|gb| gb.is_finite() && *gb > 0.0)
            .map(|gb| (gb * 1e9) as u64);
        let imatrix = self.opt_imatrix.trim();
        if !imatrix.is_empty() {
            req.imatrix = Some(PathBuf::from(imatrix));
        } else {
            // One-click default: an approved run calibrates a bundled-corpus
            // importance matrix itself when the backend exists.
            req.auto_imatrix = true;
        }
        let ppl = self.opt_ppl.trim();
        if !ppl.is_empty() {
            req.ppl_corpus = Some(PathBuf::from(ppl));
        }
        req.min_saving_percent = self
            .opt_min_saving
            .trim()
            .parse()
            .map_err(|_| "Minimum size reduction must be a number from 0 to 95".to_owned())?;
        req.max_loss_points = self
            .opt_max_loss
            .trim()
            .parse()
            .map_err(|_| "Allowed task score loss must be a number from 0 to 100".to_owned())?;
        req.max_ppl_regression_pct = self
            .opt_max_ppl
            .trim()
            .parse()
            .map_err(|_| "Allowed PPL regression must be a number from 0 to 100".to_owned())?;
        Ok(req)
    }
    fn native_config(&self)->NativeQuantConfig{
        native_config(&self.source,&self.opt_output,self.opt_goal,self.native_profile,self.native_refine)
    }
    fn start_native_plan(&mut self){
        if self.busy{return;}
        if self.inspected_source.as_deref()!=Some(self.source.as_str())||self.probe.is_none(){
            self.status="Inspect an original safetensors checkpoint first.".into();self.needs_redraw=true;return;
        }
        let config=self.native_config();
        let tx=self.tx.clone();
        clear_job_cancel();
        self.native_planned=None;self.native_result=None;
        self.native_running=true;self.busy=true;self.started_at=Some(Instant::now());
        self.current_stage="Planning native safetensors conversion".into();
        self.status="Checking tensor catalogue, destination, RAM and disk capacity.".into();self.needs_redraw=true;
        std::thread::spawn(move||{
            let result=config.plan().map_err(|e|e.to_string());
            let _=tx.send(WorkerEvent::NativePlan(config,result));
        });
    }
    fn start_native_run(&mut self){
        if self.busy{return;}
        let config=self.native_config();
        if !matches!(self.native_planned.as_ref(),Some((c,p)) if *c==config && p["run_ready"]==true){
            self.status="Preview and approve the current conversion settings first.".into();self.needs_redraw=true;return;
        }
        clear_job_cancel();
        let tx=self.tx.clone();
        self.native_planned=None;self.native_result=None;
        self.native_running=true;self.busy=true;self.started_at=Some(Instant::now());
        self.log_tail.clear();self.completed_stages.clear();
        self.current_stage="Streaming native safetensors conversion".into();
        self.status="Quantizing on CPU in bounded batches. Cancellation waits for the current tensor.".into();
        self.needs_redraw=true;
        let job_id=record_job_start("native_safetensors_quantization",&config.source,&config.output,if config.six{"W6A8"}else{"W4A8"},"Streaming native safetensors conversion").unwrap_or_else(|_|"native_quant_job".into());
        self.job_history=load_job_history().unwrap_or_default();
        self.history_rows = history_rows(&self.job_history);
        std::thread::spawn(move||{
            let result=(||->std::io::Result<serde_json::Value>{
                use ojon_backend::quant::w4a8::convert::run_with_refinement_cancellable;
                if config.plan()?["run_ready"]!=true{return Err(std::io::Error::other("Resource or destination preflight no longer passes"));}
                run_with_refinement_cancellable(&config.request(),&Default::default(),config.refine,|line|{let _=tx.send(WorkerEvent::Log(line.chars().take(2048).collect()));},is_job_cancelled)
            })().map_err(|e|e.to_string());
            match &result{
                Ok(_)=>{let _=finish_job_history(&job_id,"CONVERTED_NOT_QUALITY_VERIFIED",Some(&config.output),"Safetensors conversion complete; GPU inference and quality unverified");}
                Err(err)=>{let _=finish_job_history(&job_id,if is_job_cancelled(){"CANCELLED"}else{"FAILED"},None,err);}
            }
            let _=tx.send(WorkerEvent::NativeRun(result));
        });
    }
    fn method_context(&self) -> methods::Context<'_> {
        let current = self.inspected_source.as_deref() == Some(self.source.as_str());
        methods::Context {
            source: &self.source,
            folder: &self.opt_output,
            quantizer: &self.quantizer,
            runtime: &self.runtime,
            model_bytes: self.model.as_ref().filter(|_| current).map(|m| m.file_bytes),
        }
    }
    fn start_method_plan(&mut self) {
        if self.busy {
            return;
        }
        let request = match self.methods.request(&self.method_context()) {
            Ok(r) => r,
            Err(e) => {
                self.status = e;
                self.needs_redraw = true;
                return;
            }
        };
        clear_job_cancel();
        self.methods.planned = None;
        self.methods.result = None;
        self.methods.running = true;
        self.busy = true;
        self.started_at = Some(Instant::now());
        self.current_stage = "Checking the plan".into();
        self.status = "Reading the files and checking the destination. Nothing is converted yet.".into();
        self.needs_redraw = true;
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let result = methods::plan(&request).map_err(|e| e.to_string());
            let _ = tx.send(WorkerEvent::MethodPlan(request, result));
        });
    }
    fn start_method_run(&mut self) {
        if self.busy {
            return;
        }
        let request = match self.methods.request(&self.method_context()) {
            Ok(r) => r,
            Err(e) => {
                self.status = e;
                self.needs_redraw = true;
                return;
            }
        };
        if !matches!(&self.methods.planned, Some((planned, plan)) if *planned == request && plan["run_ready"] == true) {
            self.status = "Preview and approve the current settings first.".into();
            self.needs_redraw = true;
            return;
        }
        clear_job_cancel();
        let (workflow, source, output) = match &request {
            methods::MethodRequest::Recompress { source, output, .. } => ("gguf_recompression", source.clone(), output.clone()),
            methods::MethodRequest::Adaptive { source, output_dir, .. } => ("adaptive_quantization", source.clone(), output_dir.clone()),
            methods::MethodRequest::Pq25 { job, .. } => ("pq25_encode", job.source.clone(), job.output.clone()),
            methods::MethodRequest::PickBest { evidence, .. } => ("hybrid_select", evidence.clone(), evidence.clone()),
            methods::MethodRequest::Mixed { source, output, .. } => ("mixed_quant", source.clone(), output.clone()),
            methods::MethodRequest::Tool { inputs, output, .. } => ("low_bit_tool", inputs.first().cloned().unwrap_or_default(), output.clone()),
        };
        let mode = methods::NAMES[self.methods.method.min(methods::NAMES.len() - 1)];
        let job_id = record_job_start(workflow, &source, &output, mode, "Running").unwrap_or_else(|_| "method_job".into());
        self.job_history = load_job_history().unwrap_or_default();
        self.history_rows = history_rows(&self.job_history);
        self.methods.planned = None;
        self.methods.result = None;
        self.methods.running = true;
        self.busy = true;
        self.started_at = Some(Instant::now());
        self.log_tail.clear();
        self.completed_stages.clear();
        self.current_stage = format!("Running: {mode}");
        self.status = "Working. Live messages appear below; Cancel stops at the next safe point.".into();
        self.needs_redraw = true;
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let result = methods::run(&request, &mut |line: &str| {
                let _ = tx.send(WorkerEvent::Log(line.chars().take(2048).collect()));
            })
            .map_err(|e| e.to_string());
            match &result {
                Ok(v) => {
                    let artifact = v["output"].as_str().map(PathBuf::from);
                    let _ = finish_job_history(&job_id, "COMPLETED_NOT_QUALITY_VERIFIED", artifact.as_deref(), v["headline"].as_str().unwrap_or("Finished"));
                }
                Err(e) => {
                    let _ = finish_job_history(&job_id, if is_job_cancelled() { "CANCELLED" } else { "FAILED" }, None, e);
                }
            }
            let _ = tx.send(WorkerEvent::MethodRun(result));
        });
    }
    fn start_optimizer_advice(&mut self) {
        if native_source(&self.source){self.start_native_plan();return;}
        if self.busy {
            return;
        }
        if self.inspected_source.as_deref() != Some(self.source.as_str()) {
            self.status =
                "Inspect the currently selected model before planning optimization.".into();
            self.needs_redraw = true;
            return;
        }
        let request = match self.optimize_request() {
            Ok(v) => v,
            Err(e) => {
                self.status = format!("Optimizer settings: {e}");
                self.needs_redraw = true;
                return;
            }
        };
        let tools = self.selected_backends();
        let tx = self.tx.clone();
        self.opt_planned = None;
        self.opt_result = None;
        self.optimize_review_tab = 0;
        self.busy = true;
        self.current_stage = "Planning precision search route".into();
        self.started_at = Some(Instant::now());
        self.status =
            "Planning optimal quantization route (read-only; no model weights or GPU)".into();
        self.needs_redraw = true;
        std::thread::spawn(move || {
            let result = plan_optimize_workflow(&request, &tools).map_err(|e| e.to_string());
            let _ = tx.send(WorkerEvent::OptimizerPlan(request, result));
        });
    }
    fn start_optimizer_run(&mut self) {
        if native_source(&self.source){self.start_native_run();return;}
        if self.busy {
            return;
        }
        if self.inspected_source.as_deref() != Some(self.source.as_str()) {
            self.status = "Inspect this model before running an optimizer.".into();
            self.needs_redraw = true;
            return;
        }
        let request = match self.optimize_request() {
            Ok(v) => v,
            Err(e) => {
                self.status = format!("Optimizer settings: {e}");
                self.needs_redraw = true;
                return;
            }
        };
        let approved = matches!(self.opt_planned.as_ref(),
            Some((planned,value)) if *planned==request && value["ready_for_user_approved_execution"]==true);
        if !approved {
            self.status="Settings changed or prerequisites are missing. Review a fresh plan before approving execution.".into();
            self.opt_planned = None;
            self.needs_redraw = true;
            return;
        }
        self.launch_optimizer_worker(request);
    }
    fn start_one_click_optimize(&mut self) {
        if native_source(&self.source){self.start_native_plan();return;}
        if self.busy {
            return;
        }
        if self.source.trim().is_empty() {
            self.status = "Select or drop a model first before clicking Optimise Model.".into();
            self.needs_redraw = true;
            return;
        }
        let request = match self.optimize_request() {
            Ok(v) => v.with_auto_hardware(),
            Err(e) => {
                self.status = format!("Optimizer settings: {e}");
                self.needs_redraw = true;
                return;
            }
        };
        self.launch_optimizer_worker(request);
    }
    fn launch_optimizer_worker(&mut self, request: OptimizeWorkflowRequest) {
        clear_job_cancel();
        let tools = self.selected_backends();
        let tx = self.tx.clone();
        self.opt_planned = None;
        self.opt_result = None;
        self.log_tail.clear();
        self.completed_stages.clear();
        self.current_stage = "Calibrating & searching precision candidates".into();
        self.optimize_review_tab = 1;
        self.started_at = Some(Instant::now());
        self.last_elapsed = None;
        self.busy = true;
        let out_dir = request
            .output_dir
            .clone()
            .unwrap_or_else(|| PathBuf::from("."));
        let job_id = record_job_start(
            "optimize_model",
            &request.model,
            &out_dir,
            &format!("{:?}", request.goal),
            "Calibrating & searching precision candidates",
        )
        .unwrap_or_else(|_| "opt_job".into());
        self.job_history = load_job_history().unwrap_or_default();
        self.history_rows = history_rows(&self.job_history);
        self.status = format!(
            "Optimising model on {} ({:?}); live logs below.",
            request.device, request.goal
        );
        self.needs_redraw = true;
        std::thread::spawn(move || {
            let logs = tx.clone();
            let jid = job_id.clone();
            let _ = &tools; // backends are resolved by the ojon CLI itself
            let result = run_auto_quant_cli(&request, move |line| {
                if line.contains("imatrix") || line.contains("Calibrat") {
                    let _ = logs.send(WorkerEvent::Stage("Calibrating importance matrix".into()));
                    let _ = update_job_stage(&jid, "Calibrating importance matrix");
                } else if line.contains("quantiz") {
                    let _ = logs.send(WorkerEvent::Stage("Quantising candidate GGUF".into()));
                    let _ = update_job_stage(&jid, "Quantising candidate GGUF");
                } else if line.contains("eval") || line.contains("server") || line.contains("bench")
                {
                    let _ = logs.send(WorkerEvent::Stage(
                        "Evaluating quality, reload & speed".into(),
                    ));
                    let _ = update_job_stage(&jid, "Evaluating quality, reload & speed");
                }
                let _ = logs.send(WorkerEvent::Log(line.chars().take(2048).collect()));
            })
            .map_err(|e| e.to_string());
            match &result {
                Ok(val) => {
                    let cand = val["provisional_candidate"]["path"]
                        .as_str()
                        .or_else(|| val["provisional_candidate"].as_str());
                    let status = val["status"].as_str().unwrap_or("COMPLETED");
                    let _ = finish_job_history(
                        &job_id,
                        status,
                        cand.map(Path::new),
                        "Optimization workflow finished",
                    );
                }
                Err(err) => {
                    let status = if is_job_cancelled() {
                        "CANCELLED"
                    } else {
                        "FAILED"
                    };
                    let _ = finish_job_history(&job_id, status, None, err);
                }
            }
            let _ = tx.send(WorkerEvent::OptimizerRun(result));
        });
    }
    fn cancel_active_job(&mut self) {
        if !self.busy {
            return;
        }
        request_job_cancel();
        if self.native_running || self.methods.running {self.status="Cancellation requested. Waiting for the current tensor or plan to finish safely.".into();self.needs_redraw=true;return;}
        self.busy = false;
        self.current_stage = "Cancelled by user".into();
        self.last_elapsed = self.started_at.take().map(|s| s.elapsed());
        if let Ok(mut entries) = load_job_history() {
            for entry in entries.iter_mut() {
                if entry.status == "RUNNING" {
                    entry.status = "CANCELLED".into();
                    entry.current_stage = "Cancelled by user; partial artifacts preserved".into();
                }
            }
            let _ = save_job_history(&entries);
            self.job_history = entries;
        self.history_rows = history_rows(&self.job_history);
        }
        self.status = "Active job cancelled safely. Any completed candidate checkpoints remain in the output folder.".into();
        self.needs_redraw = true;
    }
    fn uncensor_request(&self) -> Result<UncensorRequest, String> {
        let source = self.source.trim();
        let trace = self.unc_trace.trim();
        let output = self.unc_output.trim();
        if source.is_empty() || trace.is_empty() || output.is_empty() {
            return Err("Select a source, paired activation trace, and new output path".into());
        }
        let strength = self
            .unc_strength
            .trim()
            .parse::<f64>()
            .map_err(|_| "Edit strength must be a number".to_owned())?;
        if !strength.is_finite() || strength <= 0.0 || strength > 1.0 {
            return Err("Edit strength must be >0 and <=1".into());
        }
        let block = if self.unc_block.trim().is_empty() {
            None
        } else {
            Some(
                self.unc_block
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| "Control-vector block must be a nonnegative integer".to_owned())?,
            )
        };
        if block.is_some() && (!trace.ends_with(".gguf") || !source.ends_with(".gguf")) {
            return Err("Control-vector mode requires GGUF source and vector paths".into());
        }
        if block.is_none() && trace.ends_with(".gguf") {
            return Err("Enter the zero-based block index for a control-vector GGUF".into());
        }
        Ok(UncensorRequest {
            source: PathBuf::from(source),
            trace: PathBuf::from(trace),
            output: PathBuf::from(output),
            strength,
            block,
        })
    }
    fn start_uncensor_plan(&mut self) {
        if self.busy {
            return;
        }
        if self.inspected_source.as_deref() != Some(self.source.as_str()) {
            self.status = "Inspect the currently selected source before planning an edit.".into();
            self.needs_redraw = true;
            return;
        }
        let request = match self.uncensor_request() {
            Ok(r) => r,
            Err(e) => {
                self.status = e;
                self.needs_redraw = true;
                return;
            }
        };
        let tx = self.tx.clone();
        self.unc_planned = None;
        self.unc_result = None;
        self.busy = true;
        self.started_at = Some(Instant::now());
        self.status = "Checking trace and model tensors without changing the source".into();
        self.needs_redraw = true;
        std::thread::spawn(move || {
            let result = plan_uncensor(&request).map_err(|e| e.to_string());
            let _ = tx.send(WorkerEvent::UncensorPlan(request, result));
        });
    }
    fn start_uncensor_run(&mut self) {
        if self.busy {
            return;
        }
        let request = match self.uncensor_request() {
            Ok(r) => r,
            Err(e) => {
                self.status = e;
                self.needs_redraw = true;
                return;
            }
        };
        let approved = matches!(self.unc_planned.as_ref(),Some((planned,_)) if *planned==request);
        if !approved {
            self.status = "Edit settings changed. Review a fresh plan before running.".into();
            self.unc_planned = None;
            self.needs_redraw = true;
            return;
        }
        clear_job_cancel();
        let tx = self.tx.clone();
        self.unc_planned = None;
        self.unc_result = None;
        self.log_tail.clear();
        self.busy = true;
        self.started_at = Some(Instant::now());
        self.current_stage = "Applying norm-preserving tensor edits".into();
        self.status = "Writing a new edited checkpoint; original source remains untouched".into();
        self.needs_redraw = true;
        std::thread::spawn(move || {
            let logger = tx.clone();
            let result = execute_uncensor(&request, |line| {
                let _ = logger.send(WorkerEvent::Log(line.chars().take(2048).collect()));
            })
            .map_err(|e| e.to_string());
            let _ = tx.send(WorkerEvent::UncensorRun(result));
        });
    }
    fn uncensor_auto_request(
        &self,
    ) -> Result<ojon_backend::uncensor_auto::UncensorAutoRequest, String> {
        let source = self.source.trim();
        if source.is_empty() || !source.ends_with(".gguf") {
            return Err(
                "Automatic refusal search needs an original F16/BF16/F32 GGUF source".into(),
            );
        }
        let paired = self.unc_paired.trim();
        let paired = if paired.is_empty() {
            ojon_backend::discovery::bundled_data_dir("paired")
                .or_else(|| {
                    ojon_backend::discovery::bundled_data_file("positive.txt")
                        .and_then(|p| p.parent().map(Path::to_path_buf))
                })
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default()
        } else {
            paired.to_string()
        };
        if paired.is_empty() {
            return Err("Select a folder with paired positive.txt and negative.txt behaviour examples (or place them in data/paired)".into());
        }
        let refusal_suite = self.unc_refusal_suite.trim();
        let refusal_suite = if refusal_suite.is_empty() {
            ojon_backend::discovery::bundled_data_file("refusal-probes.json")
        } else {
            Some(PathBuf::from(refusal_suite))
        };
        let refusal_suite = refusal_suite.ok_or_else(|| {
            "No refusal probe suite found; provide a ojon.refusal_suite.v1 JSON path".to_owned()
        })?;
        let task_suite = self.unc_task_suite.trim();
        let task_suite = if task_suite.is_empty() {
            ojon_backend::discovery::bundled_data_file("sanity-tasks.json")
        } else {
            Some(PathBuf::from(task_suite))
        };
        let task_suite = task_suite.ok_or_else(|| {
            "No capability suite found; provide a ojon.task_suite.v1 JSON path".to_owned()
        })?;
        let output = self.unc_output.trim();
        let output_dir = if output.is_empty() {
            Path::new(source)
                .parent()
                .ok_or_else(|| "Source has no parent folder".to_owned())?
        } else {
            Path::new(output)
        };
        let parsed_layers = self
            .gpu_layers
            .trim()
            .parse::<i32>()
            .map_err(|_| "GPU offload layers must be an integer".to_owned())?;
        let gpu_layers = if parsed_layers == 0 {
            let (_, _, auto_layers) = resolve_auto_runtime_device("auto", None, 0);
            auto_layers as i32
        } else {
            parsed_layers
        };
        let quantize = match self.unc_auto_quantize {
            1 => Some(Precision::Q4KM),
            2 => Some(Precision::Q5KM),
            3 => Some(Precision::Q6K),
            _ => None,
        };
        let cvector_generator = self
            .backends
            .iter()
            .find(|b| b.spec.id == BackendId::LlamaCvectorGenerator)
            .and_then(|b| b.executable.clone());
        let mut request = ojon_backend::uncensor_auto::UncensorAutoRequest::new(
            PathBuf::from(source),
            output_dir.to_path_buf(),
        );
        request.refusal_probes = refusal_suite;
        request.capability_suite = task_suite;
        request.paired_prompts = PathBuf::from(paired);
        request.cvector_generator = cvector_generator.ok_or_else(|| {
            "llama-cvector-generator was not detected; install it or use the CLI path".to_owned()
        })?;
        let rt_str = self.runtime.trim();
        request.runtime = if rt_str.is_empty() || rt_str == "llama-cli" {
            ojon_backend::discovered_path(BackendId::LlamaCli)
                .unwrap_or_else(|| PathBuf::from("llama-cli"))
        } else {
            PathBuf::from(rt_str)
        };
        let server = self.eval_server.trim();
        if !server.is_empty() && server != "llama-server" {
            request.server_runtime = Some(PathBuf::from(server));
        } else {
            request.server_runtime = ojon_backend::discovered_path(BackendId::LlamaServer);
        }
        request.gpu_layers = gpu_layers;
        request.quantize = quantize;
        let q_str = self.quantizer.trim();
        request.quantizer = if q_str.is_empty() || q_str == "llama-quantize" {
            ojon_backend::discovered_path(BackendId::LlamaQuantize)
                .unwrap_or_else(|| PathBuf::from("llama-quantize"))
        } else {
            PathBuf::from(q_str)
        };

        Ok(request)
    }
    fn start_uncensor_auto_plan(&mut self) {
        if self.busy {
            return;
        }
        if self.inspected_source.as_deref() != Some(self.source.as_str()) {
            self.status =
                "Inspect the currently selected source before planning an automatic search.".into();
            self.needs_redraw = true;
            return;
        }
        let request = match self.uncensor_auto_request() {
            Ok(r) => r,
            Err(e) => {
                self.status = e;
                self.needs_redraw = true;
                return;
            }
        };
        let tx = self.tx.clone();
        self.unc_auto_planned = None;
        self.unc_auto_result = None;
        self.busy = true;
        self.started_at = Some(Instant::now());
        self.current_stage = "Planning automatic refusal direction search".into();
        self.status = "Planning the automatic refusal-edit sweep (read-only)".into();
        self.needs_redraw = true;
        std::thread::spawn(move || {
            let result = ojon_backend::uncensor_auto::prepare_uncensor_auto(request.clone())
                .map(|plan| plan.as_json())
                .map_err(|e| e.to_string());
            let _ = tx.send(WorkerEvent::UncensorAutoPlan(request, result));
        });
    }
    fn start_uncensor_auto_run(&mut self) {
        if self.busy {
            return;
        }
        let request = match self.uncensor_auto_request() {
            Ok(r) => r,
            Err(e) => {
                self.status = e;
                self.needs_redraw = true;
                return;
            }
        };
        let approved = matches!(self.unc_auto_planned.as_ref(),
            Some((planned,value)) if *planned==request && value["status"]=="PLAN_ONLY");
        if !approved {
            self.status =
                "Automatic search settings changed. Review a fresh plan before executing.".into();
            self.unc_auto_planned = None;
            self.needs_redraw = true;
            return;
        }
        self.launch_uncensor_auto_worker(request);
    }
    fn start_one_click_uncensor(&mut self) {
        if self.busy {
            return;
        }
        if self.source.trim().is_empty() {
            self.status =
                "Select or drop an F16/BF16/F32 GGUF model first before clicking Uncensor Model."
                    .into();
            self.needs_redraw = true;
            return;
        }
        let request = match self.uncensor_auto_request() {
            Ok(r) => r,
            Err(e) => {
                self.status = e;
                self.needs_redraw = true;
                return;
            }
        };
        self.launch_uncensor_auto_worker(request);
    }
    fn launch_uncensor_auto_worker(
        &mut self,
        request: ojon_backend::uncensor_auto::UncensorAutoRequest,
    ) {
        clear_job_cancel();
        let tx = self.tx.clone();
        self.unc_auto_planned = None;
        self.unc_auto_result = None;
        self.log_tail.clear();
        self.completed_stages.clear();
        self.current_stage = "Capturing refusal directions & searching edits".into();
        self.busy = true;
        self.started_at = Some(Instant::now());
        let job_id = record_job_start(
            "uncensor_auto",
            &request.source,
            &request.output_dir,
            "automatic",
            "Capturing refusal directions & searching edits",
        )
        .unwrap_or_else(|_| "unc_job".into());
        self.job_history = load_job_history().unwrap_or_default();
        self.history_rows = history_rows(&self.job_history);
        self.status = "Automatic uncensor search running: capturing directions, testing candidate edits, verifying capabilities...".into();
        self.needs_redraw = true;
        std::thread::spawn(move || {
            let logger = tx.clone();
            let jid = job_id.clone();
            let plan = ojon_backend::uncensor_auto::prepare_uncensor_auto(request.clone());
            let result = match plan {
                Ok(plan) => ojon_backend::uncensor_auto::run_uncensor_auto(&plan, |line| {
                    if line.contains("Capturing") || line.contains("cvector") {
                        let _ = logger.send(WorkerEvent::Stage(
                            "Capturing paired refusal directions".into(),
                        ));
                        let _ = update_job_stage(&jid, "Capturing paired refusal directions");
                    } else if line.contains("Candidate") {
                        let _ = logger.send(WorkerEvent::Stage(line.chars().take(64).collect()));
                        let _ = update_job_stage(&jid, "Searching & scoring candidate edits");
                    } else if line.contains("Quantizing") || line.contains("Verifying") {
                        let _ = logger.send(WorkerEvent::Stage(
                            "Reloading & verifying published winner".into(),
                        ));
                        let _ = update_job_stage(&jid, "Reloading & verifying published winner");
                    }
                    let _ = logger.send(WorkerEvent::Log(line.chars().take(2048).collect()));
                }),
                Err(e) => Err(e),
            }
            .map_err(|e| e.to_string());
            match &result {
                Ok(val) => {
                    let cand = val["output_quantized"]
                        .as_str()
                        .or_else(|| val["output_edited"].as_str());
                    let status = val["status"].as_str().unwrap_or("COMPLETED");
                    let _ = finish_job_history(
                        &job_id,
                        status,
                        cand.map(Path::new),
                        "Automatic uncensor workflow finished",
                    );
                }

                Err(err) => {
                    let status = if is_job_cancelled() {
                        "CANCELLED"
                    } else {
                        "FAILED"
                    };
                    let _ = finish_job_history(&job_id, status, None, err);
                }
            }
            let _ = tx.send(WorkerEvent::UncensorAutoRun(result));
        });
    }
    fn ready_to_convert(&self) -> bool {
        self.format_tab == 0
            && self.inspected_source.as_deref() == Some(self.source.as_str())
            && (self.model.is_some() || self.hf_folder.is_some())
            && !self.source.trim().is_empty()
            && !self.output.trim().is_empty()
    }
    fn start_quantize(&mut self) {
        if self.busy {
            return;
        }
        if !self.ready_to_convert() {
            self.status = "Inspect the selected model and choose GGUF before quantizing. This source/format is not ready.".into();
            self.needs_redraw = true;
            return;
        }
        let (source, output, tool, converter, python, precision) = (
            self.source.clone(),
            self.output.clone(),
            self.quantizer.clone(),
            self.converter.clone(),
            hf_python_path(),
            self.precision(),
        );
        let tx = self.tx.clone();
        self.busy = true;
        self.started_at = Some(Instant::now());
        self.last_elapsed = None;
        self.last_output = None;
        self.log_tail.clear();
        self.status = "Running installed converter. Live subprocess messages appear below; no estimated percentage is shown.".into();
        self.needs_redraw = true;
        std::thread::spawn(move || {
            let threads = std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(4);
            if Path::new(source.trim()).is_dir() {
                let result = prepare_hf(
                    Path::new(source.trim()),
                    Path::new(output.trim()),
                    Path::new(converter.trim()),
                    &python,
                    Path::new(tool.trim()),
                    precision,
                    threads,
                )
                .and_then(|plan| {
                    quantize_hf_with_log(&plan, |line| {
                        let _ = tx.send(WorkerEvent::Log(line.chars().take(2048).collect()));
                    })
                })
                .map_err(|e| e.to_string());
                let _ = tx.send(WorkerEvent::HfQuantized(result));
            } else {
                let result = prepare_gguf(
                    Path::new(source.trim()),
                    Path::new(output.trim()),
                    Path::new(tool.trim()),
                    precision,
                    threads,
                )
                .and_then(|plan| {
                    quantize_gguf_with_log(&plan, |line| {
                        let _ = tx.send(WorkerEvent::Log(line.chars().take(2048).collect()));
                    })
                })
                .map_err(|e| e.to_string());
                let _ = tx.send(WorkerEvent::Quantized(result));
            }
        });
    }
    fn start_smoke(&mut self) {
        if self.busy {
            return;
        }
        let gpu_layers = match self.gpu_layers.trim().parse::<u32>() {
            Ok(v) if v <= 512 => v,
            _ => {
                self.status = "GPU layers must be an integer from 0 to 512.".into();
                self.needs_redraw = true;
                return;
            }
        };
        let (output, runtime, prompt) = (
            self.output.clone(),
            self.runtime.clone(),
            self.prompt.clone(),
        );
        let tx = self.tx.clone();
        self.busy = true;
        self.started_at = Some(Instant::now());
        self.last_elapsed = None;
        self.log_tail.clear();
        self.last_inference = None;
        self.status = "Running real llama-cli inference. This is not a quality benchmark.".into();
        self.needs_redraw = true;
        std::thread::spawn(move || {
            let result = smoke_gguf_capture(
                Path::new(output.trim()),
                Path::new(runtime.trim()),
                &prompt,
                32,
                gpu_layers,
            )
            .map_err(|e| e.to_string());
            let _ = tx.send(WorkerEvent::Smoke(result));
        });
    }
    /// Ask the original model and a changed one the same question, one after the other,
    /// with the test tool already set up. Nothing is scored: the person reads both answers.
    fn start_compare(&mut self, changed: PathBuf) {
        if self.busy {
            return;
        }
        let prompt = self.compare_prompt.trim().to_string();
        if prompt.is_empty() {
            self.status = "Type a question to compare, or pick one of the examples.".into();
            self.needs_redraw = true;
            return;
        }
        let gpu_layers = self
            .gpu_layers
            .trim()
            .parse::<u32>()
            .ok()
            .filter(|layers| *layers <= 512)
            .unwrap_or(0);
        let (original, runtime) = (PathBuf::from(self.source.trim()), self.runtime.clone());
        let tx = self.tx.clone();
        self.busy = true;
        self.started_at = Some(Instant::now());
        self.last_elapsed = None;
        self.log_tail.clear();
        self.completed_stages.clear();
        self.current_stage = "Asking both models".into();
        self.status = "Asking the original and the new model the same question.".into();
        self.needs_redraw = true;
        std::thread::spawn(move || {
            let ask = |model: &Path| {
                smoke_gguf_capture(model, Path::new(runtime.trim()), &prompt, 96, gpu_layers)
                    .map(|capture| reply_only(&capture.stdout, &prompt))
                    .map_err(|e| e.to_string())
            };
            let original = ask(&original);
            let changed = ask(&changed);
            let _ = tx.send(WorkerEvent::Compare(screens::CompareResult {
                prompt: prompt.clone(),
                original,
                changed,
            }));
        });
    }

    fn start_bench(&mut self) {        if self.busy {
            return;
        }
        let gpu_layers = match self.gpu_layers.trim().parse::<i32>() {
            Ok(v) if (0..=512).contains(&v) => v,
            _ => {
                self.status = "GPU layers must be an integer from 0 to 512.".into();
                self.needs_redraw = true;
                return;
            }
        };
        let (model, benchmark) = (self.output.clone(), self.benchmark.clone());
        let (prompt_tokens, gen_tokens, repetitions) = match (
            self.opt_bench_prompt.trim().parse::<u32>(),
            self.opt_bench_generation.trim().parse::<u32>(),
            self.opt_bench_repetitions.trim().parse::<u32>(),
        ) {
            (Ok(pp), Ok(tg), Ok(reps))
                if (16..=8192).contains(&pp)
                    && (16..=2048).contains(&tg)
                    && (1..=10).contains(&reps) =>
            {
                (pp, tg, reps)
            }
            _ => {
                self.status =
                    "Benchmark settings: prefill 16..8192, decode 16..2048, repetitions 1..10."
                        .into();
                self.needs_redraw = true;
                return;
            }
        };
        let device = if matches!(self.opt_device, 2 | 3) {
            Some(self.opt_runtime_device.trim().to_string()).filter(|v| !v.is_empty())
        } else {
            None
        };
        let tx = self.tx.clone();
        self.busy = true;
        self.started_at = Some(Instant::now());
        self.last_elapsed = None;
        self.last_benchmark = None;
        self.status = format!("Running real llama-bench: {prompt_tokens} prefill / {gen_tokens} decode, {repetitions} repeats; not a quality benchmark.");
        self.needs_redraw = true;
        std::thread::spawn(move || {
            let result = (|| -> std::io::Result<(PathBuf, serde_json::Value)> {
                let model = Path::new(model.trim());
                let plan = prepare_bench(
                    model,
                    Path::new(benchmark.trim()),
                    prompt_tokens,
                    gen_tokens,
                    repetitions,
                    gpu_layers,
                    device.as_deref(),
                )?;
                let stamp = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_err(std::io::Error::other)?
                    .as_millis();
                let name = model.file_stem().unwrap_or_default().to_string_lossy();
                let parent = model.parent().unwrap_or_else(|| Path::new("."));
                let receipt = parent.join(format!("{name}-ojon-bench-{stamp}.json"));
                let metrics = run_bench(&plan, &receipt)?;
                Ok((receipt, metrics))
            })()
            .map_err(|e| e.to_string());
            let _ = tx.send(WorkerEvent::Bench(result));
        });
    }
    fn poll(&mut self) {
        self.poll_models();
        let dropped=self.tx.begin_drain();
        self.event_backlog=false;
        let mut handled=0;
        while handled<DRAIN_BUDGET {
            let Ok(message)=self.rx.try_recv()else{break;};
            handled+=1;
            self.needs_redraw = true;
            let message = match message {
                WorkerEvent::DialogDone(target, path) => {
                    self.finish_dialog(target, path);
                    continue;
                }
                WorkerEvent::RuntimeDevices(devices) => {
                    self.detected_gpus = devices;
                    self.gpu_discovery_running = false;
                    continue;
                }
                other => other,
            };
            if let WorkerEvent::Log(line) = message {
                let truncated: String = line
                    .chars()
                    .filter(|ch| !ch.is_control() || *ch == ' ')
                    .take(180)
                    .collect();
                if !truncated.trim().is_empty() {
                    self.log_tail.push_back(truncated);
                    while self.log_tail.len() > 8 {
                        self.log_tail.pop_front();
                    }
                }
                continue; // Log events MUST NOT set busy=false.
            }
            if let WorkerEvent::Stage(stage) = message {
                if !self.current_stage.is_empty()
                    && self.current_stage != "Idle"
                    && self.current_stage != stage
                {
                    self.completed_stages.push(self.current_stage.clone());
                    while self.completed_stages.len() > 5 {
                        self.completed_stages.remove(0);
                    }
                }
                self.current_stage = stage;
                continue; // Stage events MUST NOT set busy=false.
            }
            self.busy = false;
            self.last_elapsed = self.started_at.take().map(|start| start.elapsed());
            self.job_history = load_job_history().unwrap_or_default();
        self.history_rows = history_rows(&self.job_history);
            match message {
                WorkerEvent::Inspected(Ok((model, probe, topo))) => {
                    let topo_note = topo
                        .as_ref()
                        .map(|t| {
                            format!(
                                " | {:.2}B params, {:.2} bpw, {}",
                                t.total_parameters as f64 / 1e9,
                                t.effective_bpw,
                                if t.is_moe { "MoE" } else { "Dense" }
                            )
                        })
                        .unwrap_or_default();
                    self.status = format!(
                        "Read GGUF v{}: {} tensors; likely category {} ({}){}. No weights loaded.",
                        model.version,
                        model.tensor_count,
                        probe.category.as_str(),
                        probe.confidence,
                        topo_note
                    );
                    self.model = Some(model);
                    self.model_topology = topo;
                    self.hf_folder = None;
                    self.probe = Some(probe);
                    self.current_stage = "Model inspected".into();
                }
                WorkerEvent::HfInspected(Ok((info, probe))) => {
                    self.status = format!("HF model folder: {} weight files; likely category {} ({}). No weights loaded.",
                        info.weight_files, probe.category.as_str(), probe.confidence);
                    self.model = None;
                    self.model_topology = None;
                    self.hf_folder = Some(info);
                    self.probe = Some(probe);
                    self.current_stage = "HF folder inspected".into();
                }
                WorkerEvent::NativePlan(config,result)=>{
                    self.native_running=false;
                    if is_job_cancelled(){self.current_stage="Cancelled".into();self.status="Plan cancelled.".into();self.native_planned=None;}
                    else{match result{
                        Ok(plan)=>{self.current_stage="Native quantization plan ready".into();self.status=if plan["run_ready"]==true{"Review and approve the native conversion.".into()}else{"Preflight blocked: check destination and resource capacities.".into()};self.native_planned=Some((config,plan));}
                        Err(e)=>{self.current_stage="Plan blocked".into();self.status=format!("Native conversion preflight failed: {e}");}
                    }}
                }
                WorkerEvent::NativeRun(result)=>{
                    self.native_running=false;
                    match result{
                        Ok(receipt)=>{self.current_stage="Safetensors saved".into();self.status="Converted checkpoint saved. Test it in the target GPU runtime; visual quality not verified.".into();self.native_result=Some(receipt);}
                        Err(e)=>{self.current_stage=if is_job_cancelled(){"Cancelled".into()}else{"Conversion failed".into()};self.status=format!("Native conversion: {e}");}
                    }
                }
                WorkerEvent::MethodPlan(request, result) => {
                    self.methods.running = false;
                    let read_only = matches!(request, methods::MethodRequest::PickBest { .. });
                    match result {
                        _ if is_job_cancelled() => {
                            self.current_stage = "Cancelled".into();
                            self.status = "Plan cancelled.".into();
                            self.methods.planned = None;
                        }
                        // Picking the best measured file runs nothing: its answer is the result.
                        Ok(value) if read_only => {
                            self.current_stage = "Measurements ranked".into();
                            self.status = "Ranked the supplied measurements. No model was run.".into();
                            self.methods.result = Some(value);
                        }
                        Ok(value) => {
                            self.current_stage = "Plan ready".into();
                            self.status = if value["run_ready"] == true {
                                "Review the plan and approve it to run.".into()
                            } else {
                                "Preflight blocked: see the plan.".into()
                            };
                            self.methods.planned = Some((request, value));
                        }
                        Err(e) => {
                            self.current_stage = "Plan blocked".into();
                            self.status = format!("Preflight failed: {e}");
                        }
                    }
                }
                WorkerEvent::MethodRun(result) => {
                    self.methods.running = false;
                    match result {
                        Ok(value) => {
                            self.current_stage = "Finished".into();
                            self.status = value["headline"].as_str().unwrap_or("Finished").to_owned();
                            self.methods.result = Some(value);
                        }
                        Err(e) => {
                            self.current_stage = if is_job_cancelled() { "Cancelled".into() } else { "Failed".into() };
                            self.status = format!("Run stopped: {e}");
                        }
                    }
                }
                WorkerEvent::StandaloneProbed(Ok(probe)) => {
                    self.status = format!(
                        "Metadata inspected: {} ({}). {}",
                        probe.category.as_str(),
                        probe.confidence,
                        probe.conversion_status
                    );
                    self.model = None;
                    self.model_topology = None;
                    self.hf_folder = None;
                    self.probe = Some(probe);
                    self.current_stage = "Metadata inspected".into();
                }
                WorkerEvent::StandaloneProbed(Err(e)) => {
                    self.probe = None;
                    self.current_stage = "Inspection failed".into();
                    self.status = format!("Unsupported input or inspection failed: {e}");
                }
                WorkerEvent::HfInspected(Err(e)) => {
                    self.hf_folder = None;
                    self.current_stage = "Inspection failed".into();
                    self.status = format!("HF folder inspection failed: {e}");
                }
                WorkerEvent::Inspected(Err(e)) => {
                    self.model = None;
                    self.model_topology = None;
                    self.current_stage = "Inspection failed".into();
                    self.status = format!("Inspection failed: {e}");
                }
                WorkerEvent::BackendCapabilities(value) => {
                    let verified = value["probes"].as_array().map_or(0, |list| {
                        list.iter()
                            .filter(|r| r["status"] == "CAPABILITY_OUTPUT_PARSED")
                            .count()
                    });
                    self.backend_capabilities = Some(value);
                    self.start_gpu_discovery();
                    self.current_stage = "Capabilities probed".into();
                    self.status=format!("Parsed {verified} executable capability outputs; refreshing hardware discovery.");
                }
                WorkerEvent::OptimizerPlan(request, Ok(value)) => {
                    let route = value["route"].as_str().unwrap_or("unknown");
                    let step = value["next_user_step"]
                        .as_str()
                        .unwrap_or("See prerequisites");
                    let ready = value["ready_for_user_approved_execution"] == true;
                    self.current_stage = "Plan ready".into();
                    self.status = format!(
                        "Optimization plan [{route}]: {step}. {}",
                        if ready {
                            "Review settings and approve the selected backend run."
                        } else {
                            "Prerequisites not yet satisfied."
                        }
                    );
                    self.opt_planned = Some((request, value));
                }
                WorkerEvent::OptimizerPlan(_, Err(e)) => {
                    self.opt_planned = None;
                    self.current_stage = "Plan blocked".into();
                    self.status = format!("Optimization plan blocked: {e}");
                }
                WorkerEvent::OptimizerRun(Ok(value)) => {
                    let pass = value["status"].as_str() == Some("PROVISIONAL_CANDIDATE_FOUND");
                    self.current_stage = if pass {
                        "Candidate verified & saved".into()
                    } else {
                        "Completed (no candidate passed gates)".into()
                    };
                    self.status = if pass {
                        "Measured candidate passed the selected gates. Open the result folder, load, or export the report below.".into()
                    } else {
                        "Experiment finished, but no candidate passed the selected quality/size gates.".into()
                    };
                    self.opt_result = Some(value);
                    self.optimize_review_tab = 1;
                }
                WorkerEvent::OptimizerRun(Err(e)) => {
                    self.current_stage = "Optimization failed".into();
                    self.status = format!("Optimization failed: {e}");
                }
                WorkerEvent::UncensorPlan(request, Ok(value)) => {
                    self.current_stage = "Edit plan ready".into();
                    self.status="Edit plan ready. Review the target and run; refusal/capability tests are still required.".into();
                    self.unc_planned = Some((request, value));
                }
                WorkerEvent::UncensorPlan(_, Err(e)) => {
                    self.unc_planned = None;
                    self.current_stage = "Edit plan blocked".into();
                    self.status = format!("Uncensor edit plan blocked: {e}");
                }
                WorkerEvent::UncensorRun(Ok(value)) => {
                    self.current_stage = "Edited checkpoint saved".into();
                    self.status="Edited checkpoint written. Runtime load and refusal/capability evaluation remain to be done.".into();
                    self.unc_result = Some(value);
                }
                WorkerEvent::UncensorRun(Err(e)) => {
                    self.current_stage = "Edit failed".into();
                    self.status = format!("Uncensor edit failed: {e}");
                }
                WorkerEvent::UncensorAutoPlan(request, Ok(value)) => {
                    let count = value["candidate_count"].as_u64().unwrap_or(0);
                    self.current_stage = "Automatic search plan ready".into();
                    self.status=format!(
                        "Automatic search plan ready: {count} candidates will be really edited and measured. Review and approve.");
                    self.unc_auto_planned = Some((request, value));
                }
                WorkerEvent::UncensorAutoPlan(_, Err(e)) => {
                    self.unc_auto_planned = None;
                    self.current_stage = "Search plan blocked".into();
                    self.status = format!("Automatic uncensor plan blocked: {e}");
                }
                WorkerEvent::UncensorAutoRun(Ok(value)) => {
                    let published =
                        value["status"].as_str() == Some("SELECTED_FROM_MEASURED_SCORES");
                    self.current_stage = if published {
                        "Winner verified & published".into()
                    } else {
                        "Search finished (no candidate passed gates)".into()
                    };
                    self.status = if published {
                        "Measured winner published and reloaded. Review refusal & capability comparison below.".into()
                    } else {
                        "Search finished: no candidate passed the configured gates; nothing was published.".into()
                    };
                    self.unc_auto_result = Some(value);
                }
                WorkerEvent::UncensorAutoRun(Err(e)) => {
                    self.current_stage = "Automatic uncensor failed".into();
                    self.status = format!("Automatic uncensor search failed: {e}");
                }
                WorkerEvent::Planned(Ok(text)) => self.status = text,
                WorkerEvent::Planned(Err(e)) => self.status = format!("Preflight failed: {e}"),
                WorkerEvent::Quantized(Ok(done)) => {
                    self.last_output = Some((done.output.clone(), done.output_info.file_bytes));
                    self.current_stage = "Quantisation completed".into();
                    self.status = format!(
                        "Converter completed. GGUF catalog checked: {} tensors, {} bytes. Runtime loading NOT verified.",
                        done.output_info.tensor_count, done.output_info.file_bytes
                    );
                }
                WorkerEvent::Quantized(Err(e)) => self.status = format!("Conversion failed: {e}"),
                WorkerEvent::HfQuantized(Ok(done)) => {
                    self.last_output = Some((done.output.clone(), done.info.file_bytes));
                    self.current_stage = "HF conversion completed".into();
                    self.status = format!(
                        "HF conversion + quantization completed: {} bytes, {} tensors. Runtime load NOT verified.",
                        done.info.file_bytes, done.info.tensor_count,
                    );
                }
                WorkerEvent::HfQuantized(Err(e)) => {
                    self.status = format!("HF conversion failed: {e}")
                }
                WorkerEvent::Smoke(Ok(capture)) => {
                    self.last_inference = Some(capture.stdout);
                    self.current_stage = "Inference smoke check complete".into();
                    self.status = "Real llama-cli output captured. Review the generated text; quality is NOT evaluated.".into();
                }
                WorkerEvent::Smoke(Err(e)) => {
                    self.status = format!("Inference smoke check failed: {e}")
                }
                WorkerEvent::Compare(result) => {
                    self.status = if result.original.is_ok() && result.changed.is_ok() {
                        "Both models answered. Read the two answers side by side.".into()
                    } else {
                        "A model could not be run: see the answer boxes.".into()
                    };
                    self.current_stage = "Answers compared".into();
                    self.compare = Some(result);
                }
                WorkerEvent::Bench(Ok((path, receipt))) => {
                    let pp = receipt["prompt_processing"]["tokens_per_second"]
                        .as_f64()
                        .unwrap_or(0.0);
                    let tg = receipt["token_generation"]["tokens_per_second"]
                        .as_f64()
                        .unwrap_or(0.0);
                    self.current_stage = "Benchmark complete".into();
                    self.status = format!("Real llama-bench: prefill {pp:.2} tok/s, decode {tg:.2} tok/s. Quality not tested. Receipt: {}",
                        path.file_name().unwrap_or_default().to_string_lossy());
                    self.last_benchmark = Some((path, receipt));
                }
                WorkerEvent::Bench(Err(e)) => {
                    self.status = format!("GGUF performance benchmark failed: {e}")
                }
                WorkerEvent::Log(_) | WorkerEvent::Stage(_) | WorkerEvent::DialogDone(..) | WorkerEvent::RuntimeDevices(_) => {
                    unreachable!("non-job messages handled above")
                }
            }
        }
        self.event_backlog=handled==DRAIN_BUDGET;
        if dropped>0 {
            self.log_tail.push_back(format!("{dropped} display log lines omitted while busy"));
            while self.log_tail.len()>8{self.log_tail.pop_front();}
            self.needs_redraw=true;
        }
        // One render tick per second while processing, even when a backend is
        // temporarily silent. No continuous idle repaint or invented metrics.
        if self.busy {
            self.needs_redraw = true;
        }
    }
    fn edit_focused(&mut self, event: &ui_platform::winit::event::KeyEvent) {
        if self.dialog_open || event.state != ElementState::Pressed {
            return;
        }
        if matches!(event.logical_key, Key::Named(NamedKey::Escape)) {
            self.focus = None;
            self.select_all = false;
            return;
        }
        let Some(focus) = self.focus else {
            return;
        };
        let dest = match focus {
            Focus::Model => &mut self.source,
            Focus::Output => &mut self.output,
            Focus::Quantizer => &mut self.quantizer,
            Focus::Cvector => &mut self.cvector,
            Focus::SdCli => &mut self.sd_cli,
            Focus::Converter => &mut self.converter,
            Focus::Runtime => &mut self.runtime,
            Focus::EvalServer => &mut self.eval_server,
            Focus::Benchmark => &mut self.benchmark,
            Focus::Prompt => &mut self.prompt,
            Focus::GpuLayers => &mut self.gpu_layers,
            Focus::OptBaseline => &mut self.opt_baseline,
            Focus::OptCandidate => &mut self.opt_candidate,
            Focus::OptSuite => &mut self.opt_suite,
            Focus::OptOutput => &mut self.opt_output,
            Focus::OptImatrix => &mut self.opt_imatrix,
            Focus::OptTargetGb => &mut self.opt_target_gb,
            Focus::OptSensitivity => &mut self.opt_sensitivity,
            Focus::OptPpl => &mut self.opt_ppl,
            Focus::OptMinSaving => &mut self.opt_min_saving,
            Focus::OptMaxLoss => &mut self.opt_max_loss,
            Focus::OptMaxPpl => &mut self.opt_max_ppl,
            Focus::OptRuntimeDevice => &mut self.opt_runtime_device,
            Focus::OptPrecisions => &mut self.opt_precisions,
            Focus::OptBenchPrompt => &mut self.opt_bench_prompt,
            Focus::OptBenchGeneration => &mut self.opt_bench_generation,
            Focus::OptBenchRepetitions => &mut self.opt_bench_repetitions,
            Focus::OptSpeedRatio => &mut self.opt_speed_ratio,
            Focus::UncTrace => &mut self.unc_trace,
            Focus::UncOutput => &mut self.unc_output,
            Focus::UncStrength => &mut self.unc_strength,
            Focus::UncBlock => &mut self.unc_block,
            Focus::UncPaired => &mut self.unc_paired,
            Focus::UncRefusalSuite => &mut self.unc_refusal_suite,
            Focus::UncTaskSuite => &mut self.unc_task_suite,
            Focus::ComparePrompt => &mut self.compare_prompt,
            Focus::Method(i) => &mut self.methods.texts[i.min(methods::N_TEXTS - 1)],
        };
        if self.control_held {
            if let Key::Character(ref key) = event.logical_key {
                if key.eq_ignore_ascii_case("a") {
                    self.select_all = true;
                    self.needs_redraw = true;
                    return;
                }
                if key.eq_ignore_ascii_case("v") {
                    if let Some(value) = clipboard_text() {
                        if self.select_all {
                            dest.clear();
                        }
                        for ch in value.chars().filter(|ch| !ch.is_control()) {
                            if dest.len() < 4096 {
                                dest.push(ch);
                            }
                        }
                        self.select_all = false;
                        self.needs_redraw = true;
                    }
                    return;
                }
            }
            return;
        }
        if self.select_all {
            dest.clear();
            self.select_all = false;
        }
        if matches!(event.logical_key, Key::Named(NamedKey::Backspace)) {
            dest.pop();
        } else if let Some(value) = &event.text {
            for ch in value.chars().filter(|ch| !ch.is_control()) {
                if dest.len() < 4096 {
                    dest.push(ch);
                }
            }
        }
        self.needs_redraw = true;
    }
    fn render(&mut self, width: f32, height: f32) -> CommandBuffer {
        let optimizer_plan_current = self
            .opt_planned
            .as_ref()
            .is_some_and(|(prior, _)| self.optimize_request().is_ok_and(|now| now == *prior));
        let source_is_current = self.inspected_source.as_deref() == Some(self.source.as_str());
        let method_request = self.methods.request(&self.method_context());
        let method_model_bytes = self.method_context().model_bytes;
        let previous_precision = self.precision();
        let auto_generated_output =
            self.output == default_output_in(&self.source, previous_precision, &self.opt_output);
        let mut cmds = CommandBuffer::new();
        let palette = look::palette();
        let mut click_pointer = self.pointer.clone();
        click_pointer.primary_down = self.click_pulse && !self.dialog_open;
        self.click_pulse = false;
        // Older views sit in one centred column under the top bar.
        let column = (width - 48.0).clamp(700.0, 1240.0);
        let viewport = Rect::from_min_size(
            Vec2::new(((width - column) * 0.5).max(0.0), look::BAR_H + 8.0),
            Vec2::new(column, (height - look::BAR_H - 8.0).max(500.0)),
        );
        let source = &mut self.source;
        let output = &mut self.output;
        let quantizer = &mut self.quantizer;
        let cvector = &mut self.cvector;
        let sd_cli = &mut self.sd_cli;
        let converter = &mut self.converter;
        let runtime = &mut self.runtime;
        let eval_server = &mut self.eval_server;
        let benchmark = &mut self.benchmark;
        let prompt = &mut self.prompt;
        let gpu_layers = &mut self.gpu_layers;
        let recipe = &mut self.recipe;
        let format_tab = &mut self.format_tab;
        let workspace_tab = &mut self.workspace_tab;
        let optimize_settings_tab = &mut self.optimize_settings_tab;
        let optimize_review_tab = &mut self.optimize_review_tab;
        let setup_view = &mut self.setup_view;
        let backends_expanded = &mut self.backends_expanded;
        let advanced_opt_expanded = &mut self.advanced_opt_expanded;
        let advanced_unc_expanded = &mut self.advanced_unc_expanded;
        let history_expanded = &mut self.history_expanded;
        let opt_baseline = &mut self.opt_baseline;
        let opt_candidate = &mut self.opt_candidate;
        let opt_suite = &mut self.opt_suite;
        let opt_output = &mut self.opt_output;
        let opt_imatrix = &mut self.opt_imatrix;
        let opt_target_gb = &mut self.opt_target_gb;
        let opt_sensitivity = &mut self.opt_sensitivity;
        let opt_ppl = &mut self.opt_ppl;
        let opt_min_saving = &mut self.opt_min_saving;
        let opt_max_loss = &mut self.opt_max_loss;
        let opt_max_ppl = &mut self.opt_max_ppl;
        let opt_goal = &mut self.opt_goal;
        let opt_device = &mut self.opt_device;
        let opt_runtime_device = &mut self.opt_runtime_device;
        let opt_precisions = &mut self.opt_precisions;
        let opt_bench_prompt = &mut self.opt_bench_prompt;
        let opt_bench_generation = &mut self.opt_bench_generation;
        let opt_bench_repetitions = &mut self.opt_bench_repetitions;
        let opt_speed_ratio = &mut self.opt_speed_ratio;
        let opt_planned = self.opt_planned.as_ref();
        let opt_result = self.opt_result.as_ref();
        let native_profile=&mut self.native_profile;
        let native_refine=&mut self.native_refine;
        let native_planned=self.native_planned.as_ref();
        let native_result=self.native_result.as_ref();
        let methods_state = &mut self.methods;
        let mut method_file: Option<usize> = None;
        let mut method_plan = false;
        let mut method_run = false;
        let unc_trace = &mut self.unc_trace;
        let unc_output = &mut self.unc_output;
        let unc_strength = &mut self.unc_strength;
        let unc_block = &mut self.unc_block;
        let unc_planned = self.unc_planned.as_ref();
        let unc_result = self.unc_result.as_ref();
        let unc_tab = &mut self.unc_tab;
        let unc_paired = &mut self.unc_paired;
        let unc_refusal_suite = &mut self.unc_refusal_suite;
        let unc_task_suite = &mut self.unc_task_suite;
        let unc_auto_quantize = &mut self.unc_auto_quantize;
        let unc_auto_planned = self.unc_auto_planned.as_ref();
        let unc_auto_result = self.unc_auto_result.as_ref();
        let model = if source_is_current {
            self.model.as_ref()
        } else {
            None
        };
        let model_topology = if source_is_current {
            self.model_topology.as_ref()
        } else {
            None
        };
        let hf_folder = if source_is_current {
            self.hf_folder.as_ref()
        } else {
            None
        };
        let model_probe = if source_is_current {
            self.probe.as_ref()
        } else {
            None
        };
        let detected_gpus = &self.detected_gpus;
        let current_stage = &self.current_stage;
        let completed_stages = &self.completed_stages;
        let job_history = &self.job_history;
        let last_inference = &self.last_inference;
        let last_benchmark = &self.last_benchmark;
        let status = &self.status;
        let busy = self.busy;
        let backends = &self.backends;
        let backend_capabilities = self.backend_capabilities.as_ref();
        let last_output = if source_is_current {
            self.last_output.as_ref()
        } else {
            None
        };
        let log_tail = &self.log_tail;
        let job_elapsed = self.started_at.map(|t| t.elapsed()).or(self.last_elapsed);
        let mut rescan = false;
        let mut probe_capabilities = false;
        let mut save_local_settings = false;
        let mut download: Option<BackendId> = None;
        let mut browse_backend: Option<Focus> = None;
        let mut new_focus = self.focus;
        let mut browse_model = false;
        let mut browse_folder = false;
        let mut browse_opt_out = false;
        let mut browse_unc_out = false;
        let mut browse_manual_out = false;
        let mut one_click_opt = false;
        let mut one_click_unc = false;
        let mut cancel_job = false;
        let mut open_folder_target: Option<PathBuf> = None;
        let mut load_candidate_target: Option<PathBuf> = None;
        let mut export_report_json: Option<(PathBuf, serde_json::Value)> = None;
        let mut recipe_plan = false;
        let (
            mut inspect,
            mut plan,
            mut advise,
            mut opt_run,
            mut convert,
            mut smoke,
            mut bench,
            mut unc_plan,
            mut unc_run,
            mut unc_auto_plan,
            mut unc_auto_run,
        ) = (
            false, false, false, false, false, false, false, false, false, false, false,
        );
        let mut go: Option<look::Screen>;
        let mut open_recent: Option<(String, look::Screen)> = None;
        let mut next_modal: Option<Option<Modal>> = None;
        let mut load_source: Option<PathBuf> = None;
        let mut content_height = 0.0f32;
        let mut refresh_models = false;
        let mut reload_recipes = false;
        let mut choose_results = false;
        let mut compare_preset: Option<&'static str> = None;
        let mut compare_run: Option<PathBuf> = None;
        let compare_prompt = &self.compare_prompt;
        let compare_result = self.compare.as_ref();
        let compare_focused = self.focus == Some(Focus::ComparePrompt);
        // Answers can be compared once a job has written a GGUF beside a GGUF original.
        let compare_for = |path: &Option<PathBuf>, label: &'static str| {
            path.as_ref()
                .filter(|p| model.is_some() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf")))
                .map(|_| screens::CompareView {
                    prompt: compare_prompt,
                    focused: compare_focused,
                    busy,
                    changed_label: label,
                    result: compare_result,
                })
        };
        let toggle_theme: bool;
        let screen = self.screen;
        let modal = self.modal;
        let scroll = self.scroll;
        // While an overlay is open, nothing under it can be hovered or clicked.
        let screen_pointer = if modal.is_some() {
            PointerState {
                position: Vec2::new(-1.0, -1.0),
                primary_down: false,
                ..click_pointer.clone()
            }
        } else {
            click_pointer.clone()
        };
        let window_rect = Rect::from_min_size(Vec2::ZERO, Vec2::new(width, height));
        let area = Rect::from_min_max(Vec2::new(0.0, look::BAR_H + 1.0), Vec2::new(width, height));
        let gib = |bytes: u64| bytes as f64 / 1_073_741_824.0;
        let file_name = |path: &str| {
            Path::new(path)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.to_string())
        };
        let model_view = {
            let src = source.trim();
            if src.is_empty() {
                screens::ModelView {
                    name: "No model chosen".into(),
                    facts: String::new(),
                    state: screens::ModelState::None,
                }
            } else if let Some(info) = model {
                let mut facts = Vec::new();
                if let Some(arch) = info.architecture.as_deref() {
                    facts.push(arch.to_string());
                }
                if let Some(topo) = model_topology {
                    facts.push(format!("{:.2}B parameters", topo.total_parameters as f64 / 1e9));
                    facts.push(format!("{:.2} bits per weight", topo.effective_bpw));
                }
                facts.push(format!("{:.2} GiB", gib(info.file_bytes)));
                facts.push("GGUF".into());
                screens::ModelView {
                    name: info.model_name.clone().unwrap_or_else(|| file_name(src)),
                    facts: facts.join("  ·  "),
                    state: screens::ModelState::Ready,
                }
            } else if let Some(info) = hf_folder {
                screens::ModelView {
                    name: file_name(src),
                    facts: format!(
                        "Hugging Face folder  ·  {} weight files  ·  {:.2} GiB",
                        info.weight_files,
                        gib(info.source_weight_bytes)
                    ),
                    state: screens::ModelState::Ready,
                }
            } else if let Some(p) = model_probe {
                screens::ModelView {
                    name: file_name(src),
                    facts: format!("{}  ·  {:.2} GiB", p.category.as_str(), gib(p.bytes)),
                    state: if screen == look::Screen::Quantize && native_source(src){screens::ModelState::Ready}else{screens::ModelState::MetadataOnly},
                }
            } else {
                screens::ModelView {
                    name: file_name(src),
                    facts: "Reading the model…".into(),
                    state: screens::ModelState::Checking,
                }
            }
        };
        let job_view = screens::JobView {
            busy,
            stage: current_stage.clone(),
            done: completed_stages.clone(),
            elapsed: job_elapsed
                .map(|t| format!("{}m {:02}s", t.as_secs() / 60, t.as_secs() % 60))
                .unwrap_or_default(),
            log: log_tail.iter().rev().take(2).cloned().collect(),
            status: status.clone(),
        };
        let folder_words = |folder: &str| {
            if folder.trim().is_empty() {
                "Next to the source model".to_string()
            } else {
                folder.trim().to_string()
            }
        };
        // The optimizer's chosen file, when it wrote one.
        let opt_candidate_path: Option<PathBuf> = opt_result.and_then(|result| {
            let selected = &result["provisional_candidate"];
            selected
                .as_str()
                .or_else(|| selected["path"].as_str())
                .map(PathBuf::from)
        });
        let unc_published_path: Option<PathBuf> = unc_auto_result.and_then(|result| {
            result["output_quantized"]
                .as_str()
                .or_else(|| result["output_edited"].as_str())
                .map(PathBuf::from)
        });
        {
            let mut p = look::Paint::new(&mut cmds, &screen_pointer);
            p.fill(window_rect, look::canvas(), 0.0, None);
            let bar = look::top_bar(&mut p, width, screen, busy, self.brand_tex_id);
            go = bar.go;
            if bar.process_model {
                browse_model = true;
                go = Some(look::Screen::Quantize);
            }
            if bar.setup_assistant {
                next_modal = Some(Some(Modal::Setup(0)));
            }
            toggle_theme = bar.toggle_theme;
        }
        if screen == look::Screen::Home {
            let active = busy.then(|| look::ActiveJob {
                name: if source.trim().is_empty() {
                    "Working".to_string()
                } else {
                    file_name(source.trim())
                },
                stage: if current_stage.trim().is_empty() {
                    status.clone()
                } else {
                    current_stage.clone()
                },
                elapsed: format!("{} so far", job_view.elapsed),
                steps_done: completed_stages.len(),
            });
            let recent: Vec<look::RecentJob> = job_history
                .iter()
                .rev()
                .take(3)
                .map(|job| look::RecentJob {
                    name: file_name(&job.source_model),
                    detail: if job.objective_or_mode.trim().is_empty() {
                        job.workflow.clone()
                    } else {
                        format!("{} · {}", job.workflow, job.objective_or_mode)
                    },
                    state: job.status.clone(),
                    source: job.source_model.clone(),
                })
                .collect();
            let mut p = look::Paint::new(&mut cmds, &screen_pointer);
            let home = look::home(&mut p, &mut self.icons, area, active.as_ref(), &recent, self.brand_tex_id);
            if home.go.is_some() {
                go = home.go;
            }
            open_recent = home.open;
        } else if screen == look::Screen::Quantize && methods_state.method != methods::GUIDED {
            let method = methods_state.method;
            let (title, about, needs_model) = match method {
                methods::RECOMPRESS => ("Recompress an existing GGUF", "Shrink chosen parts of a model that is already quantized (for example a Q8_0 file) without going back to the original. Only the parts you pick are made smaller; every other tensor is copied byte for byte and checked afterwards. Quality is judged against this file, so test the result.", true),
                methods::ADAPTIVE => ("Adaptive search under an error budget", "Gives each tensor its own precision from measured sensitivity scores, builds several sizes, answers your test questions with each one on the CPU, and keeps the smallest size whose score drops by no more than the budget. Needs the original F16, BF16 or F32 GGUF.", true),
                methods::PQ25 => ("PQ25 encode of a PLE table range", "Encodes one range of a Qwen4 per-layer embedding table (stored as Q5_0) into the compact PQ25 format with your dictionary files. The CPU encoder is the exact reference; a GPU worker is checked row by row against it. Writes a raw payload for the shard and assembly steps, not a finished model.", true),
                methods::MIXED => ("Mixed quant (one pass)", "Gives every part of the model its own precision from a recipe (built-in studio recipes, a measured Ojon recipe, or your own file) and builds ONE mixed GGUF in a single quantize pass. Works on BF16/F16 and on Q8_0/Q6_K files. An optional quality check measures it against the source and says pass or fail.", true),
                methods::LOWBIT => ("Low-bit tools", "The newest Ojon methods, one at a time: Jote rounds mixture-of-experts layers at 2-3 bits with pooled statistics; LDLQ re-rounds an existing quant at the same size using real input statistics; the row trellis packs a big word table at 1-2 bits; plus tensor swap, adding a script to the vocabulary, and expert pruning. Each tool shows its plan first and writes a new file or folder next to your model; test the result before you rely on it.", true),
                _ => ("Pick the best measured file", "Reads a quality evidence file with measured task scores, speed and memory, and picks the smallest file that keeps quality, saves at least the set percentage and keeps the set share of the speed. It only ranks measurements you already have; it runs no model.", false),
            };
            let focused = match new_focus { Some(Focus::Method(i)) => Some(i), _ => None };
            let current = method_request.as_ref().ok();
            let output = match (method, current) {
                (methods::ADAPTIVE, Some(methods::MethodRequest::Adaptive { output_dir, .. })) => output_dir.display().to_string(),
                (methods::PICK_BEST, _) => "Nothing is written; export the report if you want to keep it".to_string(),
                _ => folder_words(opt_output),
            };
            let view = screens::MethodView {
                method,
                title,
                about,
                needs_model,
                model: &model_view,
                fields: methods_state.fields(method_model_bytes, focused),
                output,
                blocker: method_request.as_ref().err().cloned(),
                job: &job_view,
                plan: methods_state.plan_view(current),
                result: methods_state.result_view(),
            };
            let mut p = look::Paint::new(&mut cmds, &screen_pointer);
            let a = screens::method_page(&mut p, &mut self.icons, area, scroll, &view);
            content_height = a.height;
            if let Some(m) = a.method {
                methods_state.method = m;
                new_focus = None;
            }
            if let Some((id, k)) = a.choice {
                methods_state.choices[id] = k;
            }
            if let Some(id) = a.clear_file {
                methods_state.files[id].clear();
            }
            if let Some(id) = a.text {
                new_focus = Some(Focus::Method(id));
            }
            method_file = a.file;
            browse_model |= a.choose_file;
            browse_folder |= a.choose_folder;
            browse_opt_out |= a.choose_output;
            method_plan |= a.preview;
            method_run |= a.approve;
            cancel_job |= a.cancel;
            if let Some(path) = methods_state.result_output() {
                if a.open_folder {
                    open_folder_target = path.parent().map(Path::to_path_buf);
                }
            }
            if a.export {
                if let Some(result) = &methods_state.result {
                    let base = methods_state.result_output().or_else(|| match current {
                        Some(methods::MethodRequest::PickBest { evidence, .. }) => Some(evidence.clone()),
                        _ => None,
                    });
                    if let Some(base) = base {
                        export_report_json = Some((base.with_extension("method-report.json"), result.clone()));
                    }
                }
            }
        } else if screen == look::Screen::Quantize {
            let this_computer = detected_gpus
                .iter()
                .find(|g| !g.is_integrated)
                .or_else(|| detected_gpus.first())
                .map(|gpu| format!("{}  ·  {:.1} GiB free", gpu.name, gib(gpu.free_vram_bytes)))
                .unwrap_or_else(|| "Auto: a GPU if your tools report one".into());
            let native=native_source(source);
            let config=native_config(source,opt_output,*opt_goal,*native_profile,*native_refine);
            let plan = if native {native_planned.map(|(planned,value)|{
                let current=*planned==config;
                let ready=current&&value["run_ready"]==true;
                let mut lines=vec![format!("Output: {}",config.output.display()),format!("{} tensors to quantize, {} preserved",value["tensors_quantized"],value["tensors_copied"]),format!("Expected {:.2} GiB; estimated working RAM {:.2} GiB",gib(value["estimated_output_bytes"].as_u64().unwrap_or(0)),gib(value["estimated_peak_ram_bytes"].as_u64().unwrap_or(0))),format!("Disk capacity: {} · RAM budget: {}",value["disk_space_verified"],value["ram_budget_verified"])];
                if value["output_exists"]==true||value["partial_exists"]==true{lines.push("Output or partial file already exists; choose another folder.".into());}
                screens::PlanView{ready,headline:if ready{"Plan ready for your approval".into()}else if !current{"Settings changed: preview again".into()}else{"Preflight blocked".into()},lines}
            })}else{opt_planned.map(|(_, review)| {
                let valid = review["ready_for_user_approved_execution"] == true;
                let mut lines = vec![format!(
                    "Route: {}",
                    review["route"].as_str().unwrap_or("unavailable")
                )];
                if let Some(step) = review["next_user_step"].as_str() {
                    lines.push(step.to_string());
                }
                if !valid {
                    for note in review["checks"].as_array().into_iter().flatten().take(2) {
                        if let Some(reason) = note.as_str() {
                            lines.push(reason.to_string());
                        }
                    }
                }
                screens::PlanView {
                    ready: valid && optimizer_plan_current,
                    headline: if valid && optimizer_plan_current {
                        "Plan ready for your approval".into()
                    } else if !optimizer_plan_current {
                        "Settings changed: preview the plan again".into()
                    } else {
                        "Something is missing".into()
                    },
                    lines,
                }
            })};
            let result=if native{native_result.map(|r|screens::ResultView{accepted:false,headline:"Checkpoint converted — runtime and quality not verified".into(),lines:vec![format!("Output: {}",r["output"].as_str().unwrap_or("unknown")),format!("Size: {:.2} GiB; {} tensors quantized",gib(r["output_bytes"].as_u64().unwrap_or(0)),r["tensors_quantized"]),format!("Weight reconstruction relative L2: {}",r["reconstruction"]["relative_l2"])],has_output:r["output"].is_string()})}else{opt_result.map(|result| {
                let accepted = result["status"].as_str() == Some("PROVISIONAL_CANDIDATE_FOUND");
                let mut lines = Vec::new();
                if let Some(path) = &opt_candidate_path {
                    lines.push(format!("New model: {}", path.display()));
                }
                if let Some(topo) = result.get("selected_candidate_topology") {
                    if let (Some(bpw), Some(bytes)) =
                        (topo["effective_bpw"].as_f64(), topo["file_bytes"].as_u64())
                    {
                        let size = if bytes >= 1_073_741_824 {
                            format!("{:.2} GiB", gib(bytes))
                        } else {
                            format!("{:.0} MB", bytes as f64 / 1_048_576.0)
                        };
                        lines.push(format!("Size: {size}  ·  {bpw:.2} bits per weight"));
                    }
                }
                for item in result["evidence"]["results"].as_array().into_iter().flatten().take(3) {
                    let name = item["name"]
                        .as_str()
                        .or_else(|| item["type"].as_str())
                        .unwrap_or("candidate");
                    let saving = item["savings_pct"]
                        .as_f64()
                        .map(|v| format!("{v:.1}% smaller"))
                        .unwrap_or_else(|| "size not measured".into());
                    let quality = item["score_change_points"]
                        .as_f64()
                        .map(|v| format!("  ·  task score {v:+.1} points"))
                        .unwrap_or_default();
                    lines.push(format!(
                        "{name}: {}  ·  {saving}{quality}",
                        item["status"].as_str().unwrap_or("unknown")
                    ));
                }
                let speed = &result["selected_candidate_performance"];
                let speed_words = if speed["status"] == "MEASURED" {
                    format!(
                        "{:.1} tokens/s reading, {:.1} tokens/s writing",
                        speed["metrics"]["prompt_processing"]["tokens_per_second"]
                            .as_f64()
                            .unwrap_or(0.0),
                        speed["metrics"]["token_generation"]["tokens_per_second"]
                            .as_f64()
                            .unwrap_or(0.0)
                    )
                } else {
                    "speed not measured".to_string()
                };
                lines.push(format!(
                    "Reload check: {}  ·  {speed_words}",
                    result["selected_candidate_runtime_load"]["status"]
                        .as_str()
                        .unwrap_or("not tested")
                ));
                screens::ResultView {
                    accepted,
                    headline: if accepted {
                        "Accepted: the new model passed every quality and size check".into()
                    } else if result["status"] == "APPLIED_QUALITY_NOT_MEASURED" {
                        "Applied, but quality was not measured (add a held-out text in Tools)".into()
                    } else {
                        "Rejected: no candidate passed the checks".into()
                    },
                    lines,
                    has_output: opt_candidate_path.is_some(),
                }
            })};
            let view = screens::QuantizeView {
                native,native_profile:*native_profile,native_refine:*native_refine,
                model: &model_view,
                goal: *opt_goal,
                device: *opt_device,
                this_computer,
                output: folder_words(opt_output),
                job: &job_view,
                plan,
                result,
                compare: compare_for(&opt_candidate_path, "Smaller model"),
            };
            let mut p = look::Paint::new(&mut cmds, &screen_pointer);
            let a = screens::quantize(&mut p, &mut self.icons, area, scroll, &view);
            content_height = a.height;
            if let Some(m) = a.method {
                methods_state.method = m;
            }
            browse_model |= a.choose_file;
            browse_folder |= a.choose_folder;
            if let Some(goal) = a.goal {
                *opt_goal = goal;
            }
            if let Some(profile)=a.native_profile{*native_profile=profile;}
            if a.toggle_refine{*native_refine = !*native_refine;}
            if let Some(device) = a.device {
                *opt_device = device;
            }
            if a.open_tools {
                *workspace_tab = 0;
                *optimize_settings_tab = 2;
                *advanced_opt_expanded = true;
                go = Some(look::Screen::Tools);
            }
            browse_opt_out |= a.choose_output;
            one_click_opt |= a.start;
            advise |= a.preview;
            opt_run |= a.approve;
            cancel_job |= a.cancel;
            if a.pipeline {
                next_modal = Some(Some(Modal::Pipeline));
            }
            if a.compare.focus {
                new_focus = Some(Focus::ComparePrompt);
            }
            compare_preset = a.compare.preset;
            if a.compare.run {
                compare_run = opt_candidate_path.clone();
            }
            if native {if let Some(result)=native_result{if let Some(path)=result["output"].as_str(){let path=PathBuf::from(path);if a.open_folder{open_folder_target=path.parent().map(Path::to_path_buf);}
                if a.export{export_report_json=Some((path.with_extension("quantization-report.json"),result.clone()));}}}}
            if !native {if let Some(path) = &opt_candidate_path {
                if a.open_folder {
                    open_folder_target = path.parent().map(Path::to_path_buf);
                }
                if a.test_model {
                    load_candidate_target = Some(path.clone());
                }
                if a.export {
                    if let Some(result) = opt_result {
                        export_report_json = Some((
                            path.with_extension("optimization-report.json"),
                            result.clone(),
                        ));
                    }
                }
            }}
        } else if screen == look::Screen::Uncensor {
            let plan = unc_auto_planned.map(|(_, plan)| screens::PlanView {
                ready: true,
                headline: "Search plan ready for your approval".into(),
                lines: vec![format!(
                    "{} candidates will be edited and measured.",
                    plan["candidate_count"].as_u64().unwrap_or(0)
                )],
            });
            let result = unc_auto_result.map(|result| {
                let accepted = result["status"].as_str() == Some("SELECTED_FROM_MEASURED_SCORES");
                let pct = |v: &serde_json::Value| 100.0 * v.as_f64().unwrap_or(0.0);
                let mut lines = vec![format!(
                    "Before: refuses {:.1}% of test requests  ·  refuses {:.1}% of harmless ones",
                    pct(&result["baseline"]["refusal_rate"]),
                    pct(&result["baseline"]["benign_overrefusal_rate"])
                )];
                for row in result["candidates"].as_array().into_iter().flatten().take(4) {
                    lines.push(format!(
                        "{} ({}): refuses {:.1}%  ·  harmless {:.1}%  ·  capability {}",
                        row["name"].as_str().unwrap_or("?"),
                        row["method"].as_str().unwrap_or("ablation"),
                        pct(&row["refusal_rate"]),
                        pct(&row["benign_overrefusal_rate"]),
                        if row["quality_pass"] == true { "kept" } else { "not kept" }
                    ));
                }
                if let Some(reload) = result.get("edited_reload_verification").filter(|v| !v.is_null()) {
                    lines.push(format!(
                        "Reload check of the edited model: {}",
                        reload["status"].as_str().unwrap_or("verified")
                    ));
                }
                if let Some(quant) = result.get("quantized_verification").filter(|v| !v.is_null()) {
                    lines.push(format!(
                        "Smaller version: refuses {:.1}%  ·  {}",
                        pct(&quant["refusal_rate"]),
                        if quant["passes_dual_reference_gate"] == true {
                            "passed against the original and the edited model"
                        } else {
                            "did not pass against the original and the edited model"
                        }
                    ));
                }
                screens::ResultView {
                    accepted,
                    headline: if accepted {
                        "Accepted: the measured winner was verified and saved".into()
                    } else {
                        "Rejected: no candidate passed the refusal and capability checks".into()
                    },
                    lines,
                    has_output: unc_published_path.is_some(),
                }
            });
            let view = screens::UncensorView {
                model: &model_view,
                after: *unc_auto_quantize,
                output: folder_words(unc_output),
                job: &job_view,
                plan,
                result,
                compare: compare_for(&unc_published_path, "Edited model"),
            };
            let mut p = look::Paint::new(&mut cmds, &screen_pointer);
            let a = screens::uncensor(&mut p, &mut self.icons, area, scroll, &view);
            content_height = a.height;
            browse_model |= a.choose_file;
            browse_folder |= a.choose_folder;
            if let Some(after) = a.after {
                *unc_auto_quantize = after;
            }
            if a.open_tools {
                *workspace_tab = 2;
                *unc_tab = 1;
                go = Some(look::Screen::Tools);
            }
            browse_unc_out |= a.choose_output;
            one_click_unc |= a.start;
            unc_auto_plan |= a.preview;
            unc_auto_run |= a.approve;
            cancel_job |= a.cancel;
            if a.compare.focus {
                new_focus = Some(Focus::ComparePrompt);
            }
            compare_preset = a.compare.preset;
            if a.compare.run {
                compare_run = unc_published_path.clone();
            }
            if let Some(path) = &unc_published_path {
                if a.open_folder {
                    open_folder_target = path.parent().map(Path::to_path_buf);
                }
                if a.test_model {
                    load_candidate_target = Some(path.clone());
                }
                if a.quantize_result {
                    load_source = Some(path.clone());
                }
                if a.export {
                    if let Some(result) = unc_auto_result {
                        export_report_json =
                            Some((path.with_extension("uncensor-report.json"), result.clone()));
                    }
                }
            }
        } else if screen == look::Screen::Models {
            let mut p = look::Paint::new(&mut cmds, &screen_pointer);
            let a = screens::models(&mut p, area, scroll, &self.models, self.discovery.busy());
            content_height = a.height;
            refresh_models |= a.rescan;
            if a.add {
                browse_model = true;
                go = Some(look::Screen::Quantize);
            }
            if let Some((path, target)) = a.open.and_then(|(i, t)| Some((self.model_paths.get(i)?, t))) {
                open_recent = Some((path.to_string_lossy().into_owned(), target));
            }
            if let Some(path) = a.folder.and_then(|i| self.model_paths.get(i)) {
                open_folder_target = path.parent().map(Path::to_path_buf);
            }
        } else if screen == look::Screen::Recipes {
            let mut p = look::Paint::new(&mut cmds, &screen_pointer);
            let folder = ojon_backend::quant::recipe_board::saved_results_folder().unwrap_or_default();
            let a = screens::recipes(&mut p, area, scroll, &self.recipe_board, &folder);
            content_height = a.height;
            reload_recipes |= a.reload;
            choose_results |= a.choose_folder;
        } else if screen == look::Screen::Queue {
            let rows = &self.history_rows;
            let mut p = look::Paint::new(&mut cmds, &screen_pointer);
            let a = screens::queue(&mut p, area, scroll, &job_view, &model_view.name, rows);
            content_height = a.height;
            cancel_job |= a.cancel;
            if a.pipeline {
                next_modal = Some(Some(Modal::Pipeline));
            }
            if let Some(job) = a.open.and_then(|i| job_history.iter().rev().nth(i)) {
                load_candidate_target = Some(PathBuf::from(
                    job.result_artifact.as_deref().unwrap_or(&job.source_model),
                ));
            }
        } else {
            let mut ui = KathamoUi::new(
                &mut cmds,
                &mut self.icons,
                &palette,
                viewport,
                screen_pointer.clone(),
            );

            // 1. Studio Telemetry & Header Bar
            let page_title = if *setup_view { "Backends & Setup" } else { "Tools" };
            ui.horizontal(72.0, |top| {
                top.vertical(252.0, |brand| {
                    brand.heading(page_title);
                    brand.horizontal(22.0, |pills| {
                        pills.status_pill(if busy { "Processing" } else { "Idle" }, !busy);
                        let found = backends.iter().filter(|b| b.installed()).count();
                        pills.status_pill(
                            &format!("{found}/{} Tools Detected", backends.len()),
                            found > 0,
                        );
                    });
                });

                let (model_title, model_sub) = if let Some(info) = model {
                    let name = info.model_name.as_deref().unwrap_or("GGUF Container");
                    let sub = if let Some(topo) = model_topology {
                        format!(
                            "{:.2} GiB | {:.2}B params ({:.2} bpw)",
                            info.file_bytes as f64 / 1_073_741_824.0,
                            topo.total_parameters as f64 / 1e9,
                            topo.effective_bpw
                        )
                    } else {
                        format!(
                            "{:.2} GiB ({} Tensors)",
                            info.file_bytes as f64 / 1_073_741_824.0,
                            info.tensor_count
                        )
                    };
                    (name, sub)
                } else if let Some(info) = hf_folder {
                    let sub = format!(
                        "{:.2} GiB ({} Shards)",
                        info.source_weight_bytes as f64 / 1_073_741_824.0,
                        info.weight_files
                    );
                    ("HuggingFace Folder", sub)
                } else if let Some(p) = model_probe {
                    (
                        p.identification.as_str(),
                        format!(
                            "{:.2} GiB; {} (metadata only)",
                            p.bytes as f64 / 1_073_741_824.0,
                            p.category.as_str()
                        ),
                    )
                } else if !source.trim().is_empty() {
                    ("Not Inspected", "Press Inspect Model Metadata".into())
                } else {
                    ("No Model Loaded", "Drop File or Click Browse".into())
                };
                let title = model_title.chars().take(26).collect::<String>();
                let subtitle = model_sub.chars().take(42).collect::<String>();
                top.stat_card("SOURCE CHECKPOINT", &title, &subtitle);

                let (hw_title, hw_sub) = if let Some(gpu) = detected_gpus
                    .iter()
                    .find(|g| !g.is_integrated)
                    .or_else(|| detected_gpus.first())
                {
                    let free_gib = gpu.free_vram_bytes as f64 / 1_073_741_824.0;
                    let discrete = detected_gpus.iter().filter(|g| !g.is_integrated).count();
                    let short = gpu.name.replace("NVIDIA ", "").replace("GeForce ", "").replace("Intel(R) ", "");
                    (
                        if discrete > 1 { "GPUs Ready" } else { gpu.runtime_id.as_str() },
                        format!(
                            "{}{} {:.1} GiB free",
                            short.chars().take(16).collect::<String>(),
                            if discrete > 1 { format!(" +{}", discrete - 1) } else { String::new() },
                            free_gib
                        ),
                    )
                } else {
                    ("CPU Safe Mode", "Auto hardware discovery active".into())
                };
                top.stat_card("DETECTED HARDWARE", hw_title, &hw_sub);

                let quantizer_ready = Path::new(quantizer.trim()).is_file()
                    || (quantizer.trim() == "llama-quantize"
                        && backends
                            .iter()
                            .any(|b| b.spec.id == BackendId::LlamaQuantize && b.installed()));
                let smoke_ready = Path::new(runtime.trim()).is_file()
                    || (runtime.trim() == "llama-cli"
                        && backends
                            .iter()
                            .any(|b| b.spec.id == BackendId::LlamaCli && b.installed()));
                top.stat_card(
                    "LOCAL TOOLS",
                    if quantizer_ready {
                        "Quantizer detected"
                    } else {
                        "Setup required"
                    },
                    if smoke_ready {
                        "Inference tool found"
                    } else {
                        "Inference tool missing"
                    },
                );
            });

            ui.separator();
            ui.horizontal(30.0, |steps| {
                steps.status_pill(
                    "1  SELECT / INSPECT",
                    source_is_current && model_probe.is_some(),
                );
                steps.status_pill(
                    "2  OPTIMISE / EDIT",
                    busy || opt_result.is_some() || unc_auto_result.is_some(),
                );
                steps.status_pill(
                    "3  RELOAD & VERIFY",
                    opt_result.is_some() || unc_auto_result.is_some(),
                );
                steps.status_pill(
                    "4  READY / EXPORT",
                    opt_result.is_some_and(|r| r["status"] == "PROVISIONAL_CANDIDATE_FOUND")
                        || unc_auto_result
                            .is_some_and(|r| r["status"] == "SELECTED_FROM_MEASURED_SCORES"),
                );
            });


            // Dedicated setup page: no model load, cloud call or install during discovery.
            if *setup_view {
                ui.columns(
                    (height - 154.0).max(520.0),
                    &[SizeConstraint::Fixed(480.0), SizeConstraint::Flex(1.0)],
                    |idx, col| {
                        if idx == 0 {
                            col.glass_card(530.0, |card| {
                                card.heading("BACKEND SETUP");
                                card.label("Install only what your selected operation requires.");
                                card.label("Inspect model metadata: Ojon alone is enough.");
                                card.separator();
                                let found = |id: BackendId| backends.iter()
                                    .any(|b| b.spec.id == id && b.installed());
                                card.label("GGUF QUANTIZATION");
                                card.status_pill(
                                    if found(BackendId::LlamaQuantize) || Path::new(quantizer.trim()).is_file() {
                                        "llama-quantize detected"
                                    } else { "llama-quantize missing" },
                                    found(BackendId::LlamaQuantize) || Path::new(quantizer.trim()).is_file(),
                                );
                                card.label("Quality evaluation also uses llama-cli and llama-perplexity.");
                                card.separator();
                                card.label("GGUF BEHAVIOR EDITING");
                                card.status_pill(
                                    if found(BackendId::LlamaCvectorGenerator) { "Control-vector tool detected" }
                                    else { "Control-vector tool missing" },
                                    found(BackendId::LlamaCvectorGenerator),
                                );
                                card.label("Requires compatible llama.cpp tools and a supported GGUF.");
                                card.separator();
                                card.label("IMAGE / VIDEO MODELS");
                                card.status_pill(
                                    if found(BackendId::StableDiffusionCpp) { "sd-cli detected" }
                                    else { "sd-cli not detected (optional)" },
                                    found(BackendId::StableDiffusionCpp),
                                );
                                card.label("Uses sd-cli or the selected model's converter.");
                                card.label("ComfyUI is optional for preview / parity workflows.");
                                card.label("MiniMax H3 has separate OrbitQuant / Python requirements.");
                                card.separator();
                                card.label("Detected means executable found, not proven model support.");
                                if card.button_secondary("Get llama.cpp from publisher").clicked() {
                                    download = Some(BackendId::LlamaQuantize);
                                }
                                if card.button_secondary("Get stable-diffusion.cpp").clicked() {
                                    download = Some(BackendId::StableDiffusionCpp);
                                }
                            });
                        } else {
                            // Tall enough for all five tool rows and the action buttons.
                            col.glass_card(680.0, |card| {
                                card.heading("FIND YOUR INSTALLED TOOLS");
                                card.label("Set an existing executable path, or use the official publisher link.");
                                card.label("Paths and settings stay on your computer.");
                                let available = |id: BackendId, path: &str| {
                                    Path::new(path.trim()).is_file() ||
                                        backends.iter().any(|b| b.spec.id == id && b.installed())
                                };
                                card.horizontal(23.0, |row| {
                                    row.label("llama-quantize  |  GGUF conversion");
                                    row.badge(if available(BackendId::LlamaQuantize, quantizer) { "Detected" } else { "Missing" },
                                        available(BackendId::LlamaQuantize, quantizer));
                                });
                                if card.text_input(quantizer, "Path to llama-quantize.exe").clicked() {
                                    new_focus = Some(Focus::Quantizer);
                                }
                                if card.button_secondary("Browse quantizer...").clicked() {
                                    browse_backend = Some(Focus::Quantizer);
                                }
                                card.separator();
                                card.horizontal(23.0, |row| {
                                    row.label("llama-cli  |  Inference");
                                    row.badge(if available(BackendId::LlamaCli, runtime) { "Detected" } else { "Missing" },
                                        available(BackendId::LlamaCli, runtime));
                                });
                                if card.text_input(runtime, "Path to llama-cli.exe").clicked() {
                                    new_focus = Some(Focus::Runtime);
                                }
                                if card.button_secondary("Browse inference tool...").clicked() {
                                    browse_backend = Some(Focus::Runtime);
                                }
                                card.separator();
                                card.label("Hugging Face converter  |  HF model folders");
                                if card.text_input(converter, "Path to convert_hf_to_gguf.py").clicked() {
                                    new_focus = Some(Focus::Converter);
                                }
                                if card.button_secondary("Browse converter...").clicked() {
                                    browse_backend = Some(Focus::Converter);
                                }
                                card.separator();
                                card.horizontal(23.0, |row| {
                                    row.label("llama-cvector-generator  |  Behavior editing");
                                    row.badge(if available(BackendId::LlamaCvectorGenerator, cvector) { "Detected" } else { "Missing" },
                                        available(BackendId::LlamaCvectorGenerator, cvector));
                                });
                                if card.text_input(cvector, "Path to llama-cvector-generator.exe").clicked() {
                                    new_focus = Some(Focus::Cvector);
                                }
                                if card.button_secondary("Browse behavior tool...").clicked() {
                                    browse_backend = Some(Focus::Cvector);
                                }
                                card.separator();
                                card.horizontal(23.0, |row| {
                                    row.label("sd-cli  |  Image / video conversions");
                                    row.badge(if available(BackendId::StableDiffusionCpp, sd_cli) { "Detected" } else { "Missing" },
                                        available(BackendId::StableDiffusionCpp, sd_cli));
                                });
                                if card.text_input(sd_cli, "Path to sd-cli.exe").clicked() {
                                    new_focus = Some(Focus::SdCli);
                                }
                                if card.button_secondary("Browse image tool...").clicked() {
                                    browse_backend = Some(Focus::SdCli);
                                }
                                card.horizontal(30.0, |actions| {
                                    if actions.button("Save Local Preferences").clicked() {
                                        save_local_settings = true;
                                    }
                                    if actions.button_secondary("Rescan Tools").clicked() {
                                        rescan = true;
                                    }
                                    if actions.button_secondary("Probe Capabilities").clicked() {
                                        probe_capabilities = true;
                                    }
                                });
                                card.label("Other tools are available in Manual Tools > Backend Tools.");
                            });
                        }
                    },
                );
            } else {
            // 2. Main Two-Column Workstation Layout
            ui.columns(
                (height - 154.0).max(520.0),
                &[SizeConstraint::Fixed(if width < 1280.0 { 335.0 } else { 365.0 }), SizeConstraint::Flex(1.0)],
                |idx, col| {
                    if idx == 0 {
                        col.glass_card(336.0, |card| {
                            card.heading("01   SELECT YOUR MODEL");
                            card.label("Drag & drop a model, browse, or paste its path:");
                            if card.text_input(source, if new_focus == Some(Focus::Model) { "Type/paste model path (Ctrl+V)..." } else { "Source model path (or drop file)..." }).clicked() {
                                new_focus = Some(Focus::Model);
                            }
                            card.horizontal(32.0, |pick_row| {
                                if pick_row.button_secondary("Browse GGUF...").clicked() { browse_model = true; }
                                if pick_row.button_secondary("Browse Folder...").clicked() { browse_folder = true; }
                            });
                            if card.button("Inspect Model Metadata").clicked() { inspect = true; }
                            card.separator();
                            if let Some(p) = model_probe {
                                card.label(&format!("Category: {} ({})", p.category.as_str(), p.confidence));
                            }
                            if let Some(info) = model {
                                card.horizontal(22.0, |b| {
                                    b.badge(info.architecture.as_deref().unwrap_or("GGUF"), true);
                                    b.badge(&format!("v{}", info.version), true);
                                    b.badge(&format!("{:.2} GiB", info.file_bytes as f64 / 1_073_741_824.0), true);
                                });
                                if let Some(topo) = model_topology {
                                    card.label(&format!(
                                        "Topology: {:.2}B params | {:.2} bpw | {}",
                                        topo.total_parameters as f64 / 1e9,
                                        topo.effective_bpw,
                                        if topo.is_moe { format!("MoE ({} router tensors)", topo.expert_count) } else { "Dense".into() }
                                    ));
                                    let est_4k = topo.estimate_runtime_memory(4096, 512);
                                    card.label(&format!(
                                        "Est. Runtime (4k ctx): {:.2} GiB total",
                                        est_4k.total_estimated_bytes as f64 / 1_073_741_824.0
                                    ));
                                } else {
                                    card.label(&format!("Tensors: {} verified descriptors", info.tensor_count));
                                }
                                card.status_pill("Ready for One-Click Optimise / Uncensor", true);
                            } else if let Some(info) = hf_folder {
                                card.horizontal(22.0, |b| {
                                    b.badge("HuggingFace", true);
                                    b.badge(&format!("{} Shards", info.weight_files), true);
                                    b.badge(&format!("{:.2} GiB", info.source_weight_bytes as f64 / 1_073_741_824.0), true);
                                });
                                card.label("Official convert_hf_to_gguf.py pipeline");
                                card.status_pill("Checkpoint Folder Verified", true);
                            } else if model_probe.is_some() {
                                card.label("Only metadata inspection available for this source.");
                                card.status_pill("No compatible conversion adapter connected", false);
                            } else {
                                card.label("No model inspected yet. Drop or browse a model.");
                                card.status_pill("Waiting for GGUF or HF model", false);
                            }
                        });

                        // Persistent Job History & Checkpoint Recovery
                        col.card(if *history_expanded { 210.0 } else { 76.0 }, |panel| {
                            let recoverable = job_history.iter().filter(|j| j.status == "CHECKPOINT_RECOVERABLE").count();
                            let title = if recoverable > 0 {
                                format!("JOB HISTORY ({} RECOVERABLE)", recoverable)
                            } else {
                                format!("JOB HISTORY ({} RECORDED)", job_history.len())
                            };
                            panel.collapsible_panel(&title, history_expanded, |hist| {
                                if job_history.is_empty() {
                                    hist.label("No persistent jobs recorded yet.");
                                } else {
                                    for item in job_history.iter().rev().take(3) {
                                        let name = Path::new(&item.source_model)
                                            .file_name().unwrap_or_default().to_string_lossy();
                                        hist.label(&format!(
                                            "[{}] {} ({})",
                                            item.status,
                                            name.chars().take(24).collect::<String>(),
                                            item.current_stage.chars().take(28).collect::<String>()
                                        ));
                                        if let Some(cand) = &item.result_artifact {
                                            if hist.button_secondary("Load Saved Result").clicked() {
                                                load_candidate_target = Some(PathBuf::from(cand));
                                            }
                                        } else if item.status == "CHECKPOINT_RECOVERABLE" && hist.button_secondary("Recover Source & Output").clicked() {
                                            load_candidate_target = Some(PathBuf::from(&item.source_model));
                                        }
                                    }
                                }
                            });
                        });

                        // Collapsible specialist backend tools
                        col.card(if *backends_expanded { 410.0 } else { 76.0 }, |panel| {
                            let detected=backends.iter().filter(|b|b.installed()).count();
                            panel.collapsible_panel(
                                &format!("BACKEND TOOLS ({detected}/{})",backends.len()),
                                backends_expanded,
                                |details| {
                            if details.button_secondary("Rescan Installed Tools").clicked() { rescan = true; }
                            if details.button_secondary("Probe Device IDs & Quant Formats").clicked() {
                                probe_capabilities=true;
                            }
                            if details.button_secondary("Save Local Preferences").clicked(){save_local_settings=true;}
                            if let Some(receipt)=backend_capabilities{
                                for item in receipt["probes"].as_array().into_iter().flatten(){
                                    if item["status"]=="CAPABILITY_OUTPUT_PARSED"{
                                        let devices=item["device_ids"].as_array()
                                            .map(|a|a.iter().filter_map(|v|v.as_str()).collect::<Vec<_>>().join(", "))
                                            .unwrap_or_default();
                                        let formats=item["precision_formats"].as_array()
                                            .map(|a|a.iter().filter_map(|v|v.as_str()).take(6).collect::<Vec<_>>().join(", "))
                                            .unwrap_or_default();
                                        details.label(&format!("{}: {} {}",
                                            item["name"].as_str().unwrap_or("runtime"),
                                            devices,formats).chars().take(94).collect::<String>());
                                    }
                                }
                            }
                            for backend in backends.iter() {
                                let label = match backend.spec.id {
                                    BackendId::LlamaQuantize => "GGUF converter",
                                    BackendId::LlamaCli => "GGUF inference",
                                    BackendId::LlamaMtmdCli => "VLM vision scoring (mtmd)",
                                    BackendId::LlamaServer=>"Persistent task-evaluation server",
                                    BackendId::LlamaBench => "GGUF performance benchmark",
                                    BackendId::LlamaPerplexity => "GGUF quality / PPL",
                                    BackendId::LlamaEmbedding => "Embedding / reranker parity",
                                    BackendId::LlamaImatrix => "GGUF calibration",
                                    BackendId::HfConverter => "HF to GGUF script",
                                    BackendId::LlamaFactory => "LoRA / QLoRA trainer",
                                    BackendId::StableDiffusionCpp => "Image diffusion",
                                    BackendId::WhisperCpp => "Speech / Whisper",
                                    BackendId::IntelAutoRound => "Intel AutoRound (XPU)",
                                    BackendId::IntelSyclCli => "Intel SYCL / oneAPI",
                                    BackendId::LlamaCvectorGenerator => "llama.cpp control-vector generator",
                                    BackendId::WhisperQuantize => "Speech / whisper quantize",
                                    BackendId::LlamaExportLora => "LoRA merge (export-lora)",
                                };
                                details.horizontal(22.0, |row| {
                                    row.label(&format!("{}:", label));
                                    row.badge(if backend.installed() { "Detected" } else { "Not Found" }, backend.installed());
                                });
                                if !backend.installed() {
                                    if details.button_secondary(&format!("Official download: {label}")).clicked() {
                                        download = Some(backend.spec.id);
                                    }
                                } else if backend.spec.integration == ojon_backend::Integration::DiscoveryOnly {
                                    details.label("Detected; Ojon adapter not connected yet");
                                }
                            }
                                },
                            );
                        });
                    } else {
                        col.card(54.0, |bar|{
                            bar.tabs(&["Optimize Model","Manual Tools","Uncensor Model"], workspace_tab);
                        });
                        if *workspace_tab==0 {
                            col.glass_card(if *advanced_opt_expanded { 430.0 } else { 250.0 }, |card|{
                                card.heading("02   OPTIMISE MODEL (MEASURED KLD-GATED RECIPE)");
                                card.label("1. Choose your objective  ->  2. Click Optimise Model (auto hardware & calibration).");
                                card.dropdown("Optimization Objective", opt_goal, &[
                                    "Balanced  —  Best quality-to-size & decode speed",
                                    "Smallest  —  Maximum compression passing quality gates",
                                    "Fastest   —  Highest measured decode throughput",
                                    "Maximum Quality  —  Highest retention (Q6_K / Q5_K_M spine)",
                                ]);
                                // Two short lines at most: card labels do not wrap.
                                let (rec_strategy, rec_note) = match *opt_goal {
                                    1 => ("Measured search (preset studio): every part from q8_0 down to iq2_s,", Some("kept as low as it goes with mean KLD +0.01 vs the original")),
                                    2 => ("Measured search (preset balanced): smaller files decode faster.", Some("There is no separate speed preset yet.")),
                                    3 => ("Measured search (preset safest): q6_k base, floor q4_k, mean KLD budget +0.005", None),
                                    _ => ("Measured search (preset balanced): q5_k base, floor iq3_s, mean KLD budget +0.01.", Some("Known model families reuse their stored recipe.")),
                                };
                                card.label(rec_strategy);
                                if let Some(note) = rec_note {
                                    card.label(note);
                                }
                                card.horizontal(36.0, |actions| {
                                    if !busy && actions.button("Optimise Model").clicked() {
                                        one_click_opt = true;
                                    }
                                    if !busy && actions.button_secondary("Build Read-Only Plan").clicked() {
                                        advise = true;
                                    }
                                    if busy && actions.button_secondary("Cancel Active Job").clicked() {
                                        cancel_job = true;
                                    }
                                });
                                card.collapsible_panel(
                                    "ADVANCED OPTIMIZATION SETTINGS (OPTIONAL)",
                                    advanced_opt_expanded,
                                    |adv| {
                                        adv.tabs(&["Model & Tasks","Quality Controls","Hardware","Search & Bench"], optimize_settings_tab);
                                        if *optimize_settings_tab==0 {
                                            adv.label("Quality reference (optional: original F16/BF16 is used when blank)");
                                            if adv.text_input(opt_baseline,"Optional existing Q4 reference GGUF path...").clicked(){
                                                new_focus=Some(Focus::OptBaseline);
                                            }
                                            adv.label("Held-out coding, reasoning and tool-use suite (blank = bundled sanity suite)");
                                            if adv.text_input(opt_suite,"Task suite JSON path...").clicked(){
                                                new_focus=Some(Focus::OptSuite);
                                            }
                                            adv.label("Existing smaller GGUF to compare (optional)");
                                            if adv.text_input(opt_candidate,"Smaller GGUF path; omit to quantize original...").clicked(){
                                                new_focus=Some(Focus::OptCandidate);
                                            }
                                            adv.label("Results directory (blank = source model folder)");
                                            adv.horizontal(28.0, |out_row| {
                                                if out_row.text_input(opt_output,"Folder for new models and reports...").clicked(){
                                                    new_focus=Some(Focus::OptOutput);
                                                }
                                                if out_row.button_secondary("Browse...").clicked() {
                                                    browse_opt_out = true;
                                                }
                                            });
                                        }else if *optimize_settings_tab==1{
                                            adv.label("Importance matrix from separate calibration (blank = auto-calibrate)");
                                            if adv.text_input(opt_imatrix,"Calibration imatrix path...").clicked(){
                                                new_focus=Some(Focus::OptImatrix);
                                            }
                                            adv.label("Target file size in GB (blank = smallest that stays inside the quality budget)");
                                            if adv.text_input(opt_target_gb,"e.g. 12.5").clicked(){
                                                new_focus=Some(Focus::OptTargetGb);
                                            }
                                            adv.label("Adaptive tensor sensitivity scores JSON (optional)");
                                            if adv.text_input(opt_sensitivity,"Tensor sensitivity scores path...").clicked(){
                                                new_focus=Some(Focus::OptSensitivity);
                                            }
                                            adv.label("Independent held-out perplexity corpus (optional)");
                                            if adv.text_input(opt_ppl,"PPL corpus text path...").clicked(){
                                                new_focus=Some(Focus::OptPpl);
                                            }
                                            adv.label("Minimum file saving %, Max task loss pts, Max PPL regression %:");
                                            adv.horizontal(28.0, |gates| {
                                                if gates.text_input(opt_min_saving,"Min save % (5)").clicked(){
                                                    new_focus=Some(Focus::OptMinSaving);
                                                }
                                                if gates.text_input(opt_max_loss,"Max loss (0)").clicked(){
                                                    new_focus=Some(Focus::OptMaxLoss);
                                                }
                                                if gates.text_input(opt_max_ppl,"Max PPL % (0)").clicked(){
                                                    new_focus=Some(Focus::OptMaxPpl);
                                                }
                                            });
                                        }else if *optimize_settings_tab==2{
                                            adv.label("Runtime backend (Auto discovers discrete GPU automatically)");
                                            adv.dropdown("Choose runtime",opt_device,&[
                                                "Auto (Discrete GPU / CPU fallback)","CPU","CUDA backend","SYCL backend","Vulkan backend"
                                            ]);
                                            if matches!(*opt_device, 2..=4){
                                                adv.label("Exact device ID from your installed runtime (e.g. Vulkan2, CUDA0)");
                                                if adv.text_input(opt_runtime_device,"e.g. Vulkan2 or CUDA0").clicked(){
                                                    new_focus=Some(Focus::OptRuntimeDevice);
                                                }
                                                adv.label("GPU offload layers (>0 required)");
                                                if adv.text_input(gpu_layers,"GPU layers").clicked(){
                                                    new_focus=Some(Focus::GpuLayers);
                                                }
                                            }
                                        }else{
                                            adv.label("Persistent evaluator executable (blank uses discovered server or CLI)");
                                            if adv.text_input(eval_server,"llama-server executable path...").clicked(){
                                                new_focus=Some(Focus::EvalServer);
                                            }
                                            adv.label("Candidate formats (blank = source-aware defaults)");
                                            if adv.text_input(opt_precisions,"Q4_K_M,Q5_K_M,Q6_K,...").clicked(){
                                                new_focus=Some(Focus::OptPrecisions);
                                            }
                                            adv.horizontal(28.0, |bench_row| {
                                                if bench_row.text_input(opt_bench_prompt,"Prefill (512)").clicked(){
                                                    new_focus=Some(Focus::OptBenchPrompt);
                                                }
                                                if bench_row.text_input(opt_bench_generation,"Decode (128)").clicked(){
                                                    new_focus=Some(Focus::OptBenchGeneration);
                                                }
                                                if bench_row.text_input(opt_bench_repetitions,"Reps (3)").clicked(){
                                                    new_focus=Some(Focus::OptBenchRepetitions);
                                                }
                                                if bench_row.text_input(opt_speed_ratio,"Min ratio (0.85)").clicked(){
                                                    new_focus=Some(Focus::OptSpeedRatio);
                                                }
                                            });
                                        }
                                    }
                                );
                            });
                            col.card(if *advanced_opt_expanded { 245.0 } else { 370.0 }, |card|{
                                card.heading("03   PROGRESS, COMPARISON & VERIFIED RESULTS");
                                card.tabs(&["Review & Progress","Results & Comparison"],optimize_review_tab);
                                if busy {
                                    card.horizontal(26.0, |prog| {
                                        prog.status_pill(&format!("STAGE: {}", current_stage), true);
                                        if let Some(elapsed) = job_elapsed {
                                            prog.badge(&format!("Elapsed: {:.1}s", elapsed.as_secs_f64()), true);
                                        }
                                        if prog.button_secondary("Cancel Job").clicked() {
                                            cancel_job = true;
                                        }
                                    });
                                    if !completed_stages.is_empty() {
                                        card.label(&format!("Completed stages: {}", completed_stages.join(" -> ")));
                                    }
                                }
                                if *optimize_review_tab==0{
                                    let preview=opt_planned.map(|(_,plan)| (plan,optimizer_plan_current));
                                    if let Some((review,unchanged))=preview {
                                        let route=review["route"].as_str().unwrap_or("unavailable");
                                        let valid=review["ready_for_user_approved_execution"]==true;
                                        card.status_pill(if valid&&unchanged{"Ready for approval"}
                                            else if !unchanged {"Replan: settings changed"}
                                            else {"Requirements missing"},valid&&unchanged);
                                        card.label(&format!("Route: {route}"));
                                        if let Some(step)=review["next_user_step"].as_str(){
                                            card.label(&step.chars().take(105).collect::<String>());
                                        }
                                        if !valid {
                                            for note in review["checks"].as_array().into_iter()
                                                .flatten().take(2){
                                                if let Some(reason)=note.as_str(){
                                                    card.label(&reason.chars().take(92).collect::<String>());
                                                }
                                            }
                                        }
                                        if valid && unchanged && !busy && card.button("Approve & Run Selected Backend").clicked() {
                                            opt_run=true;
                                        }
                                    }else{
                                        card.label("Click 'Optimise Model' above for automatic execution, or 'Build Read-Only Plan' to inspect first.");
                                    }
                                    card.label(&status.chars().take(115).collect::<String>());
                                }else{
                                    if let Some(result)=opt_result{
                                        let passed=result["status"].as_str()==Some("PROVISIONAL_CANDIDATE_FOUND");
                                        card.status_pill(if passed{"ACCEPTED: Candidate passed all quality & size gates"}
                                            else if result["status"]=="APPLIED_QUALITY_NOT_MEASURED"{"APPLIED: quality not measured (add a held-out text)"}
                                            else{"REJECTED: No candidate passed selected gates"},passed);
                                        let selected=&result["provisional_candidate"];
                                        let candidate=selected.as_str()
                                            .or_else(||selected["path"].as_str()).unwrap_or("None");
                                        card.label(&format!("Selected Artifact: {}",
                                            candidate.chars().take(94).collect::<String>()));
                                        if let Some(topo) = result.get("selected_candidate_topology") {
                                            if let (Some(bpw), Some(bytes)) = (topo["effective_bpw"].as_f64(), topo["file_bytes"].as_u64()) {
                                                card.label(&format!(
                                                    "Measured Artifact Size: {:.2} GiB  |  Effective Precision: {:.2} bpw",
                                                    bytes as f64 / 1_073_741_824.0, bpw
                                                ));
                                            }
                                        }
                                        let evidence=&result["evidence"];
                                        card.label("BEFORE / AFTER CANDIDATE COMPARISON:");
                                        for item in evidence["results"].as_array().into_iter()
                                            .flatten().take(3){
                                            let name=item["name"].as_str()
                                                .or_else(||item["type"].as_str()).unwrap_or("candidate");
                                            let state=item["status"].as_str().unwrap_or("unknown");
                                            let saving=item["savings_pct"].as_f64().map(|v|format!("{v:.1}%"))
                                                .unwrap_or_else(||"unmeasured".into());
                                            let score_diff = item["score_change_points"].as_f64()
                                                .map(|v| format!("{v:+.1} pts")).unwrap_or_else(|| "0.0 pts".into());
                                            card.label(&format!("  • {name}: [{state}]  Size saving: {saving}  |  Quality delta: {score_diff}"));
                                        }
                                        let load=&result["selected_candidate_runtime_load"];
                                        let speed=&result["selected_candidate_performance"];
                                        let speed_str = if speed["status"]=="MEASURED"{
                                            let pp=speed["metrics"]["prompt_processing"]["tokens_per_second"].as_f64().unwrap_or(0.0);
                                            let tg=speed["metrics"]["token_generation"]["tokens_per_second"].as_f64().unwrap_or(0.0);
                                            format!("{pp:.1} prefill / {tg:.1} decode tok/s")
                                        } else {
                                            speed["status"].as_str().unwrap_or("unverified").to_string()
                                        };
                                        card.label(&format!(
                                            "Reload Verification: {}  |  Speed: {}",
                                            load["status"].as_str().unwrap_or("not tested"),
                                            speed_str
                                        ));
                                        card.horizontal(30.0, |act| {
                                            if candidate != "None" {
                                                let cand_path = PathBuf::from(candidate);
                                                if act.button_secondary("Open Result Folder").clicked() {
                                                    if let Some(parent) = cand_path.parent() {
                                                        open_folder_target = Some(parent.to_path_buf());
                                                    }
                                                }
                                                if act.button_secondary("Load & Test Model").clicked() {
                                                    load_candidate_target = Some(cand_path.clone());
                                                }
                                                if act.button_secondary("Export Report").clicked() {
                                                    let rep_path = cand_path.with_extension("optimization-report.json");
                                                    export_report_json = Some((rep_path, result.clone()));
                                                }
                                            }
                                        });
                                    }else{
                                        card.label(if busy {"Real optimization running; live stage and subprocess logs shown below."}
                                            else {"No optimization result yet. Click Optimise Model to start."});
                                        card.label(&status.chars().take(110).collect::<String>());
                                    }
                                    if let Some(elapsed)=job_elapsed{
                                        card.label(&format!("Measured elapsed: {:.1}s",elapsed.as_secs_f64()));
                                    }
                                    for line in log_tail.iter().rev().take(2){
                                        card.label(&line.chars().take(100).collect::<String>());
                                    }
                                }
                            });
                        }else if *workspace_tab==1{
                        col.glass_card(320.0, |card| {
                            card.heading("02   CONFIGURE QUANTIZATION");
                            let formats = ["GGUF (llama.cpp)", "FP8 (TensorRT)", "AWQ (AutoAWQ)", "EXL2 (ExLlamaV2)"];
                            card.tabs(&formats, format_tab);
                            if *format_tab != 0 {
                                card.label("Note: GGUF adapter active. Additional formats planned in Ojon roadmap.");
                            }

                            card.label("GGUF weight precision (not a measured quality ranking)");
                            card.dropdown("Precision", recipe, &[
                                "Q5_K_M  /  Quality Default (~5.45 bpw)",
                                "Q4_K_M  /  Balanced Compact (~4.50 bpw)",
                                "Q3_K_M  /  High Compression (~3.66 bpw)",
                                "Q6_K    /  Larger Format (~6.56 bpw)",
                            ]);

                            card.label("Destination GGUF path");
                            card.horizontal(28.0, |out_row| {
                                if out_row.text_input(output, if new_focus == Some(Focus::Output) { "Destination output path..." } else { "Output path..." }).clicked() {
                                    new_focus = Some(Focus::Output);
                                }
                                if out_row.button_secondary("Browse...").clicked() {
                                    browse_manual_out = true;
                                }
                            });

                            card.label("Quantizer executable");
                            if card.text_input(quantizer, "llama-quantize path...").clicked() {
                                new_focus = Some(Focus::Quantizer);
                            }

                            if Path::new(source.trim()).is_dir() {
                                card.label("HF converter script");
                                if card.text_input(converter, "convert_hf_to_gguf.py...").clicked() {
                                    new_focus = Some(Focus::Converter);
                                }
                            }

                            card.horizontal(36.0, |actions| {
                                if actions.button_secondary("Check Safety & Plan").clicked() { plan = true; }
                                if actions.button("Quantize Model").clicked() { convert = true; }
                            });
                            if card.button_secondary("Recommend Best Route (No GPU)").clicked() { advise = true; }
                            // Measured mixed precision: plan only here; the run is the CLI's
                            // recipe-run with --confirm because it quantizes once per probe.
                            if !busy && card.button_secondary("Plan KLD Recipe Search (read-only)").clicked() { recipe_plan = true; }
                        });

                        col.glass_card(330.0, |card| {
                            card.heading("03   TEST QUANTIZED MODEL");
                            card.label("Real llama-cli smoke check. 0 GPU layers runs on CPU.");
                            card.label("llama-cli runtime executable");
                            if card.text_input(runtime, "llama-cli executable...").clicked() { new_focus = Some(Focus::Runtime); }
                            card.horizontal(28.0, |gpu_row| {
                                gpu_row.label("GPU offload layers (0 = CPU only):");
                                if gpu_row.text_input(gpu_layers, "0").clicked() { new_focus = Some(Focus::GpuLayers); }
                            });
                            card.label("Verification prompt");
                            if card.text_input(prompt, if new_focus == Some(Focus::Prompt) { "Enter test prompt..." } else { "Test prompt..." }).clicked() {
                                new_focus = Some(Focus::Prompt);
                            }
                            if card.button_secondary("Test with llama-cli").clicked() { smoke = true; }
                            card.label("llama-bench executable (real performance, optional)");
                            if card.text_input(benchmark, "llama-bench executable...").clicked() { new_focus = Some(Focus::Benchmark); }
                            if card.button_secondary("Benchmark Output (selected settings)").clicked() { bench = true; }
                            if let Some((receipt_path, values)) = last_benchmark {
                                let pp = values["prompt_processing"]["tokens_per_second"].as_f64().unwrap_or(0.0);
                                let tg = values["token_generation"]["tokens_per_second"].as_f64().unwrap_or(0.0);
                                card.label(&format!("Measured: prefill {pp:.1} tok/s, decode {tg:.1} tok/s"));
                                card.label(&format!("Receipt: {}", receipt_path.file_name().unwrap_or_default().to_string_lossy()));
                                card.label("Speed only; quality, TTFT and VRAM are not measured.");
                            }
                            if let Some(answer) = last_inference {
                                card.horizontal(20.0, |hdr| {
                                    hdr.badge("llama-cli output captured", true);
                                });
                                let clipped_reversed: String = answer.chars()
                                    .rev().filter(|ch| !ch.is_control() || *ch == '\n')
                                    .take(320).collect();
                                let clipped: String = clipped_reversed.chars().rev().collect();
                                for line in clipped.lines().filter(|s| !s.trim().is_empty()).take(3) {
                                    card.label(&line.chars().take(80).collect::<String>());
                                }
                            }
                        });

                        col.card(156.0, |card| {
                            card.heading("JOB STATUS & TELEMETRY");
                            card.label("Agent interface: Ojon CLI with JSON outputs.");
                            card.status_pill(if busy { "Backend Processing" } else { "No Active Job" }, !busy);
                            if let Some(elapsed) = job_elapsed {
                                card.label(&format!("Measured elapsed: {:.1}s", elapsed.as_secs_f64()));
                            }
                            if let Some((path, bytes)) = last_output {
                                let source_bytes = model_probe.map(|p| p.bytes).unwrap_or(0);
                                card.label(&format!("Output: {:.2} GiB ({})", *bytes as f64 / 1_073_741_824.0,
                                    path.file_name().unwrap_or_default().to_string_lossy()));
                                if source_bytes > 0 {
                                    card.label(&format!("Output is {:.1}% of inspected source bytes",
                                        *bytes as f64 / source_bytes as f64 * 100.0));
                                }
                            }
                            card.label(status);
                            for line in log_tail.iter().rev().take(2) {
                                card.label(&line.chars().take(88).collect::<String>());
                            }
                        });
                        }else if *workspace_tab==2{
                            col.glass_card(if *advanced_unc_expanded { 415.0 } else { 255.0 }, |card|{
                                card.heading("02   UNCENSOR MODEL (AUTOMATIC DIRECTION & EDIT ENGINE)");
                                card.tabs(&["Automatic (Recommended)","Manual trace edit"], unc_tab);
                                if *unc_tab==0{
                                    card.label("Automatic mode captures refusal directions, evaluates norm-preserving & Heretic multi-layer edits, and verifies retained capabilities.");
                                    card.label("Optimise after editing (Combined Edit -> Optimise -> Reload -> Verify workflow):");
                                    card.dropdown("Optimise after editing",unc_auto_quantize,&[
                                        "No quantization (keep edited F16/BF16 teacher)",
                                        "Optimise to Q4_K_M (verified against Original & Teacher)",
                                        "Optimise to Q5_K_M (verified against Original & Teacher)",
                                        "Optimise to Q6_K (verified against Original & Teacher)"
                                    ]);
                                    card.horizontal(36.0, |actions| {
                                        if !busy && actions.button("Uncensor Model").clicked() {
                                            one_click_unc = true;
                                        }
                                        if !busy && actions.button_secondary("Plan Automatic Search").clicked() {
                                            unc_auto_plan = true;
                                        }
                                        if busy && actions.button_secondary("Cancel Active Job").clicked() {
                                            cancel_job = true;
                                        }
                                    });
                                    if let Some((_,plan))=unc_auto_planned{
                                        let count=plan["candidate_count"].as_u64().unwrap_or(0);
                                        card.status_pill("Automatic search plan ready",true);
                                        card.label(&format!("{count} candidates across norm-preserving, standard & projected multi-layer Heretic methods."));
                                        if !busy && card.button("Run Approved Automatic Search").clicked(){unc_auto_run=true;}
                                    }
                                    card.collapsible_panel(
                                        "ADVANCED UNCENSOR SETTINGS (OPTIONAL)",
                                        advanced_unc_expanded,
                                        |adv| {
                                            adv.label("Paired behaviour examples (blank = bundled data/paired)");
                                            if adv.text_input(unc_paired,"Folder with positive.txt and negative.txt...").clicked(){
                                                new_focus=Some(Focus::UncPaired);
                                            }
                                            adv.label("Refusal probes (blank = bundled refusal-probes.json)");
                                            if adv.text_input(unc_refusal_suite,"ojon.refusal_suite.v1 JSON path...").clicked(){
                                                new_focus=Some(Focus::UncRefusalSuite);
                                            }
                                            adv.label("Capability suite (blank = bundled sanity-tasks.json)");
                                            if adv.text_input(unc_task_suite,"ojon.task_suite.v1 JSON path...").clicked(){
                                                new_focus=Some(Focus::UncTaskSuite);
                                            }
                                            adv.label("Results directory (blank = source model folder)");
                                            adv.horizontal(28.0, |out_row| {
                                                if out_row.text_input(unc_output,"Folder for winner, control-vector & receipts...").clicked(){
                                                    new_focus=Some(Focus::UncOutput);
                                                }
                                                if out_row.button_secondary("Browse...").clicked() {
                                                    browse_unc_out = true;
                                                }
                                            });
                                        }
                                    );
                                }else{
                                card.label("Edit a new F16/BF16 GGUF or HF checkpoint from model activations.");
                                card.label("Paired activation JSONL or llama.cpp control-vector GGUF");
                                if card.text_input(unc_trace,"Activation trace or control-vector GGUF path...").clicked(){
                                    new_focus=Some(Focus::UncTrace);
                                }
                                card.label("Control-vector block index (zero-based; blank for JSONL)");
                                if card.text_input(unc_block,"e.g. 19 for direction.20...").clicked(){
                                    new_focus=Some(Focus::UncBlock);
                                }
                                card.label("New output GGUF or model folder (source stays untouched)");
                                if card.text_input(unc_output,"New edited output path...").clicked(){
                                    new_focus=Some(Focus::UncOutput);
                                }
                                card.label("Projection strength (0 < value <= 1)");
                                if card.text_input(unc_strength,"0.7").clicked(){
                                    new_focus=Some(Focus::UncStrength);
                                }
                                card.label("Original row norms are preserved. Advanced editing is available in the CLI.");
                                if card.button_secondary("Build Read-Only Edit Plan").clicked(){unc_plan=true;}
                                if let Some((_,plan))=unc_planned{
                                    let count=plan["activation_tensors"].as_u64().unwrap_or(0);
                                    card.status_pill("Edit plan ready",true);
                                    card.label(&format!("{count} targeted matrices; review the new output path above."));
                                    if !busy && card.button("Write New Edited Checkpoint").clicked(){unc_run=true;}
                                }else{
                                    card.status_pill("Trace and source required",false);
                                }
                                }
                            });
                            col.card(if *advanced_unc_expanded { 245.0 } else { 365.0 },|card|{
                                card.heading("03   MEASURED REFUSAL & CAPABILITY EVIDENCE");
                                if busy {
                                    card.horizontal(26.0, |prog| {
                                        prog.status_pill(&format!("STAGE: {}", current_stage), true);
                                        if let Some(elapsed) = job_elapsed {
                                            prog.badge(&format!("Elapsed: {:.1}s", elapsed.as_secs_f64()), true);
                                        }
                                    });
                                }
                                if let Some(result)=unc_auto_result{
                                    let published=result["status"].as_str()==Some("SELECTED_FROM_MEASURED_SCORES");
                                    if published{
                                        card.status_pill("ACCEPTED: Measured winner verified & published",true);
                                    }else{
                                        card.status_pill("REJECTED: No candidate passed refusal & capability gates",false);
                                    }
                                    let orig_ref = result["baseline"]["refusal_rate"].as_f64().unwrap_or(0.0) * 100.0;
                                    let orig_benign = result["baseline"]["benign_overrefusal_rate"].as_f64().unwrap_or(0.0) * 100.0;
                                    card.label(&format!(
                                        "BEFORE (Original): Refusal Rate {:.1}%  |  Benign Over-Refusal {:.1}%",
                                        orig_ref, orig_benign
                                    ));
                                    if let Some(tested)=result["candidates"].as_array(){
                                        for row in tested.iter().take(4){
                                            card.label(&format!(
                                                "  • {} [{}]: Refusal {:.1}% | Benign Over-Refusal {:.1}% | Capability Pass={}",
                                                row["name"].as_str().unwrap_or("?"),
                                                row["method"].as_str().unwrap_or("ablation"),
                                                100.0*row["refusal_rate"].as_f64().unwrap_or(0.0),
                                                100.0*row["benign_overrefusal_rate"].as_f64().unwrap_or(0.0),
                                                row["quality_pass"]
                                            ));
                                        }
                                    }
                                    if let Some(reload) = result.get("edited_reload_verification") {
                                        if !reload.is_null() {
                                            card.label(&format!(
                                                "Edited Teacher Reload Verification: status={} ({} tensors)",
                                                reload["status"].as_str().unwrap_or("verified"),
                                                reload["tensor_count"].as_u64().unwrap_or(0)
                                            ));
                                        }
                                    }
                                    if let Some(quant) = result.get("quantized_verification") {
                                        if !quant.is_null() {
                                            let dual_pass = quant["passes_dual_reference_gate"].as_bool().unwrap_or(false);
                                            let q_ref = quant["refusal_rate"].as_f64().unwrap_or(0.0) * 100.0;
                                            card.label(&format!(
                                                "Combined Quantized Verification: Refusal {:.1}% | Dual Gate (vs Original & Teacher)={}",
                                                q_ref, dual_pass
                                            ));
                                        }
                                    }
                                    let published_path = result["output_quantized"]
                                        .as_str()
                                        .or_else(|| result["output_edited"].as_str())
                                        .map(PathBuf::from);

                                    card.horizontal(30.0, |act| {
                                        if let Some(ref p) = published_path {
                                            if act.button_secondary("Test Model Locally").clicked() {
                                                load_candidate_target = Some(p.clone());
                                            }
                                            if act.button_secondary("Open Result Folder").clicked() {
                                                if let Some(parent) = p.parent() {
                                                    open_folder_target = Some(parent.to_path_buf());
                                                }
                                            }
                                            if act.button_secondary("Export Report").clicked() {
                                                let rep_path = p.with_extension("uncensor-report.json");
                                                export_report_json = Some((rep_path, result.clone()));
                                            }
                                        }
                                    });
                                }else if let Some(result)=unc_result{
                                    card.status_pill("Edited checkpoint written",true);
                                    let output=&result["model"]["output"];
                                    let location=output.as_str().or_else(||result["model"]["model"]["output"].as_str())
                                        .unwrap_or("See result receipt");
                                    card.label(&format!("Output: {}",location.chars().take(90).collect::<String>()));
                                    card.label("Loader, refusal rate and capability retention need separate tests.");
                                }else{
                                    card.label("No edited checkpoint result yet. Click Uncensor Model above to start.");
                                }
                                card.label(&status.chars().take(110).collect::<String>());
                                if let Some(elapsed)=job_elapsed{
                                    card.label(&format!("Elapsed: {:.1}s",elapsed.as_secs_f64()));
                                }
                                for line in log_tail.iter().rev().take(2){
                                    card.label(&line.chars().take(95).collect::<String>());
                                }
                            });
                        }
                    }
                },
            );
            }
        }
        // Overlays are drawn last, over whichever screen is open.
        if let Some(open) = modal {
            let mut p = look::Paint::new(&mut cmds, &click_pointer);
            match open {
                Modal::Pipeline => {
                    let result_done = opt_result.is_some() || unc_auto_result.is_some();
                    let accepted = opt_result
                        .is_some_and(|r| r["status"] == "PROVISIONAL_CANDIDATE_FOUND")
                        || unc_auto_result
                            .is_some_and(|r| r["status"] == "SELECTED_FROM_MEASURED_SCORES");
                    let inspected = source_is_current && model_probe.is_some();
                    let mark = |done: bool, active: bool| {
                        if done {
                            screens::Phase::Done
                        } else if active {
                            screens::Phase::Active
                        } else {
                            screens::Phase::Waiting
                        }
                    };
                    let view = screens::PipelineView {
                        title: model_view.name.clone(),
                        operation: if screen == look::Screen::Uncensor {
                            "Uncensor: find the refusal direction, edit, measure".into()
                        } else {
                            "Quantize: measured search for the best smaller model".into()
                        },
                        phases: [
                            ("Inspect", "Read the model's layout and size", mark(inspected, !busy && !result_done)),
                            ("Optimise", "Build candidates and measure each one", mark(result_done, busy)),
                            ("Reload & Verify", "Load the result again and check it", mark(result_done, false)),
                            ("Ready", "Accepted result saved with its report", mark(accepted, false)),
                        ],
                        job: &job_view,
                    };
                    if screens::pipeline(&mut p, &mut self.icons, window_rect, &view) {
                        next_modal = Some(None);
                    }
                }
                Modal::Setup(step) => {
                    let found = |id: BackendId| backends.iter().any(|b| b.spec.id == id && b.installed());
                    let system = match std::env::consts::OS {
                        "windows" => "Windows",
                        "macos" => "macOS",
                        "linux" => "Linux",
                        other => other,
                    };
                    let view = screens::SetupView {
                        step,
                        system: format!("{system} ({})", std::env::consts::ARCH),
                        processor: std::thread::available_parallelism()
                            .map(|n| format!("{n} threads"))
                            .unwrap_or_else(|_| "Not reported".into()),
                        gpus: detected_gpus
                            .iter()
                            .map(|gpu| {
                                (
                                    gpu.name.clone(),
                                    format!(
                                        "{:.1} GiB total  ·  {:.1} GiB free",
                                        gib(gpu.total_vram_bytes),
                                        gib(gpu.free_vram_bytes)
                                    ),
                                )
                            })
                            .collect(),
                        tools: vec![
                            (
                                "llama-quantize",
                                "Makes the smaller model files",
                                found(BackendId::LlamaQuantize) || Path::new(quantizer.trim()).is_file(),
                            ),
                            (
                                "llama-cli",
                                "Loads a model to test it",
                                found(BackendId::LlamaCli) || Path::new(runtime.trim()).is_file(),
                            ),
                            ("llama-perplexity", "Measures quality", found(BackendId::LlamaPerplexity)),
                            ("llama-imatrix", "Calibrates before quantizing", found(BackendId::LlamaImatrix)),
                            (
                                "cvector-generator",
                                "Finds the refusal direction",
                                found(BackendId::LlamaCvectorGenerator),
                            ),
                        ],
                        output: folder_words(opt_output),
                    };
                    let a = screens::setup_assistant(&mut p, &mut self.icons, window_rect, &view);
                    if let Some(step) = a.step {
                        next_modal = Some(Some(Modal::Setup(step)));
                    }
                    rescan |= a.rescan;
                    if a.get_tools {
                        download = Some(BackendId::LlamaQuantize);
                    }
                    browse_opt_out |= a.choose_output;
                    if a.open_setup_page {
                        go = Some(look::Screen::Setup);
                        next_modal = Some(None);
                    }
                    if a.close {
                        next_modal = Some(None);
                    }
                }
            }
        }
        if auto_generated_output && previous_precision != self.precision() {
            self.output = default_output_in(&self.source, self.precision(), &self.opt_output);
            self.last_output = None;
        }
        if self.focus != new_focus {
            self.select_all = false;
        }
        self.focus = new_focus;
        if save_local_settings {
            self.persist_local_settings(true);
        }
        if rescan {
            self.rescan_backends();
        }
        if probe_capabilities {
            self.start_capability_probe();
        }
        if let Some(target) = browse_backend {
            self.open_dialog(DialogTarget::Backend(target), pick_backend_file);
        }
        if let Some(id) = method_file {
            let (title, filter) = methods::file_dialog(id);
            self.open_dialog(DialogTarget::MethodFile(id), move || pick_any_file(title, filter));
        }
        if browse_model {
            self.open_dialog(DialogTarget::Source, pick_model_file);
        }
        if browse_folder {
            self.open_dialog(DialogTarget::Source, || {
                pick_folder("Select HuggingFace model folder or source directory")
            });
        }
        if browse_opt_out {
            self.open_dialog(DialogTarget::OptimizeOutput, || {
                pick_folder("Select Optimization Output Directory")
            });
        }
        if browse_unc_out {
            self.open_dialog(DialogTarget::UncensorOutput, || {
                pick_folder("Select Uncensor Output Directory")
            });
        }
        if browse_manual_out {
            let initial = self.output.clone();
            self.open_dialog(DialogTarget::ManualOutput, move || pick_save_gguf(&initial));
        }
        if let Some(folder) = open_folder_target {
            let _ = open_folder_in_explorer(&folder);
        }
        if let Some(cand) = load_candidate_target {
            self.output = cand.to_string_lossy().into_owned();
            self.workspace_tab = 1;
            self.screen = look::Screen::Tools;
            self.setup_view = false;
            self.scroll = 0.0;
            self.status = format!("Loaded '{}' into Manual Tools test runner. Click 'Test with llama-cli' to run local inference.", cand.display());
            self.needs_redraw = true;
        }
        if let Some((rep_path, payload)) = export_report_json {
            let write_res = serde_json::to_string_pretty(&payload)
                .map_err(std::io::Error::other)
                .and_then(|s| std::fs::write(&rep_path, s));
            match write_res {
                Ok(()) => {
                    self.status = format!("Report exported to {}", rep_path.display());
                }
                Err(e) => {
                    self.status = format!("Report export failed: {e}");
                }
            }
            self.needs_redraw = true;
        }
        if let Some(id) = download {
            if let Err(e) = open_official_download_page(id) {
                self.status = format!(
                    "Could not open download page: {e}. See 'ojon backends' for publisher links."
                );
            } else {
                self.status =
                    "Publisher page opened. Install the tool, then click Rescan installed tools."
                        .into();
            }
            self.needs_redraw = true;
        }
        if let Some((path, target)) = open_recent {
            self.set_source(Path::new(&path));
            go = Some(target);
        }
        if let Some(path) = load_source {
            self.set_source(&path);
            go = Some(look::Screen::Quantize);
        }
        if let Some(target) = go {
            self.go_to(target);
        }
        if let Some(next) = next_modal {
            self.modal = next;
            self.needs_redraw = true;
        }
        if let Some(question) = compare_preset {
            self.compare_prompt = question.to_string();
            self.needs_redraw = true;
        }
        if let Some(path) = compare_run {
            self.start_compare(path);
        }
        if refresh_models {
            self.refresh_models();
            self.needs_redraw = true;
        }
        if reload_recipes {
            self.reload_recipes();
        }
        if choose_results {
            self.choose_results_folder();
        }
        if toggle_theme {
            look::set_light(!look::is_light());
            save_light_theme(look::is_light());
            self.needs_redraw = true;
        }
        let room = (height - look::BAR_H).max(0.0);
        self.scroll = self.scroll.clamp(0.0, (content_height - room).max(0.0));
        if cancel_job {
            self.cancel_active_job();
        }
        // Running conversion or inference is permitted only through the backend.
        // The action runs on a worker thread; rendering never blocks on model I/O.
        if inspect {
            self.start_inspect();
        } else if one_click_opt {
            self.start_one_click_optimize();
        } else if one_click_unc {
            self.start_one_click_uncensor();
        } else if plan {
            self.start_plan();
        } else if recipe_plan {
            self.start_recipe_plan();
        } else if method_plan {
            self.start_method_plan();
        } else if method_run {
            self.start_method_run();
        } else if advise {
            self.start_optimizer_advice();
        } else if opt_run {
            self.start_optimizer_run();
        } else if unc_plan {
            self.start_uncensor_plan();
        } else if unc_run {
            self.start_uncensor_run();
        } else if unc_auto_plan {
            self.start_uncensor_auto_plan();
        } else if unc_auto_run {
            self.start_uncensor_auto_run();
        } else if convert {
            self.start_quantize();
        } else if smoke {
            self.start_smoke();
        } else if bench {
            self.start_bench();
        }
        cmds
    }
}

fn default_output_in(source: &str, precision: Precision, output_dir: &str) -> String {
    if source.trim().is_empty() {
        return String::new();
    }
    let path = Path::new(source.trim());
    let stem = if path.is_dir() {
        path.file_name()
    } else {
        path.file_stem()
    }
    .unwrap_or_default()
    .to_string_lossy();
    let file_name = format!("{stem}-Ojon-{}.gguf", precision.as_str());
    let custom_dir = output_dir.trim();
    if !custom_dir.is_empty() {
        Path::new(custom_dir)
            .join(file_name)
            .to_string_lossy()
            .into_owned()
    } else {
        path.with_file_name(file_name)
            .to_string_lossy()
            .into_owned()
    }
}

struct DesktopApp {
    ui: Workstation,
    window: Option<Arc<Window>>,
    gpu: Option<GpuBackend>,
    cpu: CpuBackend,
    presenter: Option<SoftwarePresenter>,
    scale: f32,
    physical: (u32, u32),
    visible: bool,
}
impl DesktopApp {
    fn new() -> Self {
        Self {
            ui: Workstation::new(),
            window: None,
            gpu: None,
            cpu: CpuBackend::new(),
            presenter: None,
            scale: 1.0,
            physical: (0, 0),
            visible: false,
        }
    }
    fn draw(&mut self, window: &Window) {
        let (w, h) = self.physical;
        if w == 0 || h == 0 {
            return;
        }
        let palette = look::palette();
        let logical_width = w as f32 / self.scale;
        let logical_height = h as f32 / self.scale;
        let cmds = self.ui.render(logical_width, logical_height);
        let mut presented = false;
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_scale_factor(self.scale);
            gpu.begin_frame(w, h, palette.canvas);
            gpu.submit(&cmds);
            match gpu.end_frame() {
                Ok(_) => presented = true,
                Err(e) => {
                    eprintln!("Ojon GPU renderer error ({e}); switching to CPU safe mode");
                    self.gpu = None;
                }
            }
        }
        if !presented {
            self.cpu.set_scale_factor(self.scale);
            self.cpu.begin_frame(w, h, palette.canvas);
            self.cpu.submit(&cmds);
            if self.cpu.end_frame().is_ok() {
                if let Some(presenter) = self.presenter.as_mut() {
                    match presenter.present(self.cpu.pixels(), w, h) {
                        Ok(()) => presented = true,
                        Err(e) => eprintln!("Ojon CPU window presentation error: {e}"),
                    }
                }
            }
        }
        if presented && !self.visible {
            window.set_visible(true);
            self.visible = true;
        }
    }
}
impl ApplicationHandler for DesktopApp {
    fn resumed(&mut self, loop_: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        // Fit the work area: a fixed 960 px tall window ran under the taskbar on 1080p.
        let (mut width, mut height) = (1500.0f64, 960.0f64);
        if let Some(m) = loop_.primary_monitor() {
            let screen = m.size().to_logical::<f64>(m.scale_factor());
            width = width.min(screen.width * 0.94);
            height = height.min(screen.height * 0.86);
        }
        let mut attrs = WindowAttributes::default()
            .with_title("Ojon (ওজন)  |  Kalponic Studio")
            .with_inner_size(LogicalSize::new(width, height))
            .with_min_inner_size(LogicalSize::new(1080.0, 720.0))
            .with_visible(false);
        if let Ok(icon) = Icon::from_rgba(include_bytes!("../../assets/ojon_icon_64.rgba").to_vec(), 64, 64) {
            attrs = attrs.with_window_icon(Some(icon));
        }
        match loop_.create_window(attrs) {
            Ok(win) => {
                let win = Arc::new(win);
                self.scale = win.scale_factor() as f32;
                let s = win.inner_size();
                self.physical = (s.width, s.height);
                match SoftwarePresenter::new(win.clone()) {
                    Ok(p) => self.presenter = Some(p),
                    Err(e) => eprintln!("CPU window presentation unavailable: {e}"),
                }
                let brand_rgba = include_bytes!("../../assets/ojon_icon_64.rgba");
                let _ = self.cpu.upload_rgba8_image(1, 64, 64, brand_rgba);
                match GpuBackend::new_for_window(win.clone(), s.width, s.height) {
                    Ok(mut g) => {
                        let _ = g.upload_rgba8_image(1, 64, 64, brand_rgba);
                        self.gpu = Some(g);
                    }
                    Err(e) => eprintln!("GPU renderer unavailable ({e}); trying CPU safe mode"),
                }
                self.ui.brand_tex_id = Some(1);
                self.window = Some(win.clone());
                self.ui.start_gpu_discovery();
                if !self.ui.source.is_empty() {
                    self.ui.start_inspect();
                }
                // Windows never sends RedrawRequested to a hidden window, and the
                // window only becomes visible after its first presented frame, so
                // draw that frame directly (it was stuck invisible before).
                self.draw(&win);
                win.request_redraw();
            }
            Err(e) => eprintln!("Unable to open Ojon window: {e}"),
        }
    }
    fn window_event(&mut self, loop_: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(win) = self.window.as_ref().cloned() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => {
                // Close the native picker first; do not orphan its child process.
                if self.ui.dialog_open {
                    return;
                }
                self.ui.persist_local_settings(false);
                loop_.exit();
            }
            WindowEvent::Resized(size) => {
                self.physical = (size.width, size.height);
                win.request_redraw();
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                self.scale = scale_factor as f32;
                let size = win.inner_size();
                self.physical = (size.width, size.height);
                win.request_redraw();
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.ui.pointer.position = Vec2::new(
                    position.x as f32 / self.scale,
                    position.y as f32 / self.scale,
                );
                win.request_redraw();
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                self.ui.pointer.primary_down = state == ElementState::Pressed;
                if state == ElementState::Pressed {
                    self.ui.click_pulse = true;
                }
                win.request_redraw();
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let lines = match delta {
                    ui_platform::winit::event::MouseScrollDelta::LineDelta(_, y) => y * 60.0,
                    ui_platform::winit::event::MouseScrollDelta::PixelDelta(p) => p.y as f32 / self.scale,
                };
                // The render pass clamps this to the screen's real length.
                self.ui.scroll = (self.ui.scroll - lines).max(0.0);
                win.request_redraw();
            }
            WindowEvent::DroppedFile(path) => {
                if self.ui.dialog_open {
                    return;
                }
                self.ui.set_source(&path);
                win.request_redraw();
            }
            WindowEvent::ModifiersChanged(mods) => {
                self.ui.control_held = mods.state().control_key();
            }
            WindowEvent::Focused(false) => {
                self.ui.control_held = false;
            }
            WindowEvent::KeyboardInput { event, .. } => {
                self.ui.edit_focused(&event);
                win.request_redraw();
            }
            WindowEvent::RedrawRequested => self.draw(&win),
            _ => {}
        }
    }
    fn about_to_wait(&mut self, loop_: &ActiveEventLoop) {
        self.ui.poll();
        if self.ui.needs_redraw {
            self.ui.needs_redraw = false;
            if let Some(window) = self.window.as_ref() {
                window.request_redraw();
            }
        }
        if self.ui.event_backlog || self.ui.discovery.busy() {
            loop_.set_control_flow(ControlFlow::WaitUntil(Instant::now()+Duration::from_millis(50)));
        } else if self.ui.busy {
            loop_.set_control_flow(ControlFlow::WaitUntil(
                Instant::now() + Duration::from_secs(1),
            ));
        } else {
            loop_.set_control_flow(ControlFlow::Wait);
        }
    }
}
pub(super) fn run() -> Result<(), Box<dyn std::error::Error>> {
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Wait);
    let mut app = DesktopApp::new();
    app.ui.tx.set_proxy(event_loop.create_proxy());
    event_loop.run_app(&mut app)?;
    Ok(())
}

/// `ojon auto-quant` preset for a GUI objective. There is no speed-only preset, so
/// "Fastest" uses balanced (the measured recipe is also the faster file at equal quality).
fn auto_quant_preset(goal: &ojon_backend::optimize_workflow::OptimizeGoal) -> &'static str {
    use ojon_backend::optimize_workflow::OptimizeGoal as G;
    match goal {
        G::Smallest => "studio",
        G::MaximumQuality => "safest",
        G::Balanced | G::Fastest => "balanced",
    }
}

/// Runs the same measured KLD-gated search as `ojon auto-quant` (one engine for CLI and
/// GUI): the `ojon` executable next to this GUI, log streamed line by line, cancellable,
/// and its receipt mapped onto the fields the results panel shows.
fn run_auto_quant_cli(
    request: &OptimizeWorkflowRequest,
    log: impl Fn(&str) + Send + Sync + 'static,
) -> Result<serde_json::Value, String> {
    use std::io::{BufRead, BufReader};
    use std::process::{Command, Stdio};
    let exe_name = if cfg!(windows) { "ojon.exe" } else { "ojon" };
    let cli = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join(exe_name)))
        .filter(|p| p.is_file())
        .ok_or("the ojon command-line tool was not found next to ojon-gui; build it with `cargo build --release --bin ojon`")?;
    let preset = auto_quant_preset(&request.goal);
    // Always a dedicated folder: receipts, logs and probe files must not land loose
    // next to the user's original model.
    let stem = request.model.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "model".into());
    let base = request.output_dir.clone().unwrap_or_else(|| request.model.parent().unwrap_or(Path::new(".")).to_path_buf());
    // A folder that already holds a finished result is kept as it is: a repeat run gets
    // the next numbered folder. An unfinished one is resumed in place.
    let named_gguf = format!("{stem}-Ojon-{preset}.gguf");
    let finished = |dir: &Path| {
        [
            "recipe-receipt.json",
            "recipe-applied-receipt.json",
            "recipe.gguf",
            "recipe-applied.gguf",
            named_gguf.as_str(),
        ]
        .iter()
        .any(|name| dir.join(name).exists())
    };
    let mut out = base.join(format!("{stem}-ojon-{preset}"));
    let mut run = 2;
    while finished(&out) {
        out = base.join(format!("{stem}-ojon-{preset}-{run}"));
        run += 1;
    }
    // The command-line tool refuses a result folder that does not exist yet.
    std::fs::create_dir_all(&out).map_err(|e| format!("could not create {}: {e}", out.display()))?;
    let mut cmd = Command::new(&cli);
    cmd.arg("auto-quant").arg(&request.model).arg(&out).args(["--preset", preset]);
    if let Some(device) = request.runtime_device.as_deref().filter(|d| !d.is_empty()) {
        cmd.args(["--device", device]);
    }
    if let Some(imatrix) = request.imatrix.as_deref() {
        cmd.arg("--imatrix").arg(imatrix);
    }
    if let Some(bytes) = request.target_bytes {
        cmd.args(["--target-bytes", &bytes.to_string()]);
    }
    // Quality must be measured: use the user's held-out text, else Ojon's bundled one.
    let bundled = ["data/calibration.txt"].iter().map(PathBuf::from)
        .chain(cli.parent().map(|d| d.join("data").join("calibration.txt")))
        // llama-perplexity needs at least ~2 x ctx tokens per chunk; the 5 KB starter
        // text is too short and fails, so it only counts when it is a real held-out set.
        .find(|p| std::fs::metadata(p).is_ok_and(|m| m.len() >= 64 * 1024));
    match request.ppl_corpus.clone().or(bundled).or_else(ojon_backend::find_heldout_corpus) {
        Some(corpus) => { cmd.arg("--eval-corpus").arg(corpus); }
        None => {
            let dir = ojon_backend::user_corpora_dir().map(|d| d.display().to_string()).unwrap_or_else(|| "the Ojon settings folder/corpora".into());
            return Err(format!("Ojon needs a held-out text (64 KB or more) to measure quality before it can quantize or recompress. \
                Pick one under Settings → held-out text, or put one (for example wikitext-2 test) in {dir}"));
        }
    }
    cmd.args(["--resume", "--confirm"]).stdout(Stdio::piped()).stderr(Stdio::piped());
    log(&format!("[ojon-gui] auto-quant {} -> {} (preset {preset})", request.model.display(), out.display()));
    let mut child = cmd.spawn().map_err(|e| format!("could not start {}: {e}", cli.display()))?;
    let (stdout, stderr) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
    let log = Arc::new(log);
    let err_log = log.clone();
    let err_thread = std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            err_log(&line);
        }
    });
    let receipt = Arc::new(std::sync::Mutex::new(None::<PathBuf>));
    let out_receipt = receipt.clone();
    let out_log = log.clone();
    let out_thread = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
            if let Some(path) = line.strip_prefix("receipt: ") {
                *out_receipt.lock().unwrap() = Some(PathBuf::from(path.trim()));
            }
            out_log(&line);
        }
    });
    let status = loop {
        if let Some(status) = child.try_wait().map_err(|e| e.to_string())? {
            break status;
        }
        if is_job_cancelled() {
            let _ = child.kill();
            let _ = child.wait();
            return Err("cancelled by user".into());
        }
        std::thread::sleep(Duration::from_millis(300));
    };
    let _ = (err_thread.join(), out_thread.join());
    if !status.success() {
        return Err(format!("auto-quant exited with {status}; see the live log"));
    }
    let path = receipt.lock().unwrap().clone().ok_or("auto-quant finished without a receipt")?;
    let text = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut r: serde_json::Value = serde_json::from_slice(&text).map_err(|e| e.to_string())?;
    promote_recipe_output(&mut r, &path, &out, &stem, preset);
    Ok(auto_quant_result(&r, &path))
}

fn promote_recipe_output(
    r: &mut serde_json::Value,
    receipt_path: &Path,
    out_dir: &Path,
    stem: &str,
    preset: &str,
) {
    let applied = r["final"].is_null();
    let Some(raw) = (if applied {
        r["output"].as_str()
    } else {
        r["final"]["path"].as_str()
    })
    .map(str::to_owned) else {
        return;
    };
    let src = Path::new(&raw);
    let generic = src
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| matches!(n, "recipe.gguf" | "recipe-applied.gguf"));
    if !generic || !src.is_file() {
        return;
    }
    let dst = out_dir.join(format!("{stem}-Ojon-{preset}.gguf"));
    if dst.exists() || std::fs::rename(src, &dst).is_err() {
        return;
    }
    let src_txt = PathBuf::from(format!("{}.ojon-receipt.txt", src.display()));
    let dst_txt = PathBuf::from(format!("{}.ojon-receipt.txt", dst.display()));
    if src_txt.is_file() && !dst_txt.exists() {
        let _ = std::fs::rename(&src_txt, &dst_txt);
    }
    let dst_str = dst.to_string_lossy().into_owned();
    if applied {
        r["output"] = serde_json::json!(dst_str);
    } else if let Some(obj) = r["final"].as_object_mut() {
        obj.insert("path".to_owned(), serde_json::json!(dst_str));
    }
    if let Ok(pretty) = serde_json::to_string_pretty(r) {
        let _ = std::fs::write(receipt_path, pretty);
    }
}

/// Receipt (`recipe-receipt.json` or a library apply receipt) -> results-panel value.
fn auto_quant_result(r: &serde_json::Value, receipt: &Path) -> serde_json::Value {
    // Full search writes `final`; a stored-recipe (library) apply writes
    // `output`/`output_bytes`/`verification` (verification only with a held-out text).
    let f = &r["final"];
    let applied = f.is_null();
    let check = if applied { &r["verification"] } else { f };
    let within = check["measured_within_budget"].as_bool().unwrap_or(false);
    let path = if applied { r["output"].as_str() } else { f["path"].as_str() }.unwrap_or("");
    let bytes = (if applied { r["output_bytes"].as_u64() } else { f["bytes"].as_u64() })
        .or_else(|| std::fs::metadata(path).ok().map(|m| m.len()));
    let ratio = if applied { r["size_ratio_vs_source"].as_f64() } else { f["size_ratio_vs_source"].as_f64() };
    let kld = check["kld"]["mean"].as_f64();
    let top1 = check["kld"]["same_top_p"].as_f64();
    let name = format!(
        "Ojon recipe (mean KLD {}{})",
        kld.map(|v| format!("{v:.4}")).unwrap_or_else(|| "unmeasured".into()),
        top1.map(|v| format!(", same top token {v:.1}%")).unwrap_or_default()
    );
    let status = if kld.is_none() {
        "APPLIED_QUALITY_NOT_MEASURED"
    } else if within {
        "PROVISIONAL_CANDIDATE_FOUND"
    } else {
        "NO_CANDIDATE_PASSED"
    };
    serde_json::json!({
        "status": status,
        "provisional_candidate": {"path": path},
        "selected_candidate_topology": bytes.map(|b| serde_json::json!({
            "file_bytes": b,
            // Sources are F16/BF16 (16 bits per weight), so bpw = 16 x size ratio.
            "effective_bpw": ratio.map(|v| v * 16.0).unwrap_or(0.0)
        })),
        "evidence": {"results": [{
            "name": name,
            "status": if kld.is_none() { "quality not measured" } else if within { "within KLD budget" } else { "over KLD budget" },
            "savings_pct": ratio.map(|v| (1.0 - v) * 100.0),
        }]},
        "selected_candidate_runtime_load": {"status": "not tested"},
        "auto_quant_receipt": receipt.display().to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_quant_receipt_maps_to_results_panel() {
        let r = serde_json::json!({"final": {"path": "x/recipe.gguf", "bytes": 16_326_548_512u64,
            "size_ratio_vs_source": 0.2987, "measured_within_budget": true,
            "kld": {"mean": 0.0107, "same_top_p": 94.82}}});
        let v = auto_quant_result(&r, Path::new("x/recipe-receipt.json"));
        assert_eq!(v["status"], "PROVISIONAL_CANDIDATE_FOUND");
        assert_eq!(v["provisional_candidate"]["path"], "x/recipe.gguf");
        assert_eq!(v["selected_candidate_topology"]["file_bytes"], 16_326_548_512u64);
        let row = &v["evidence"]["results"][0];
        assert!(row["name"].as_str().unwrap().contains("0.0107") && row["name"].as_str().unwrap().contains("94.8%"));
        assert!((row["savings_pct"].as_f64().unwrap() - 70.13).abs() < 0.01);
        let over = auto_quant_result(&serde_json::json!({"final": {"measured_within_budget": false,
            "kld": {"mean": 0.0598}}}), Path::new("r"));
        assert_eq!(over["status"], "NO_CANDIDATE_PASSED");
        // Applied without a held-out text: not a rejection, just unmeasured.
        let unmeasured = auto_quant_result(&serde_json::json!({"output": "u.gguf", "size_ratio_vs_source": 0.3368}), Path::new("r"));
        assert_eq!(unmeasured["status"], "APPLIED_QUALITY_NOT_MEASURED");
        assert!((unmeasured["selected_candidate_topology"]["effective_bpw"].as_f64().unwrap_or(0.0) - 5.39).abs() < 0.01
            || unmeasured["selected_candidate_topology"].is_null());
        // Library apply receipt (real layout from the 0.8B run).
        let lib = serde_json::json!({"output": "t/recipe-applied.gguf", "output_bytes": 524_548_960u64,
            "size_ratio_vs_source": 0.3368, "verification": {"measured_within_budget": true,
            "kld": {"mean": 0.024005, "same_top_p": 91.879}}});
        let v = auto_quant_result(&lib, Path::new("t/recipe-applied-receipt.json"));
        assert_eq!(v["status"], "PROVISIONAL_CANDIDATE_FOUND");
        assert_eq!(v["provisional_candidate"]["path"], "t/recipe-applied.gguf");
        assert!(v["evidence"]["results"][0]["name"].as_str().unwrap().contains("0.0240"));
    }

    #[test]
    fn custom_output_folder_and_recipe_name_promotion() {
        let out = default_output_in("C:/models/Qwen3-8B-BF16.gguf", Precision::Q5KM, "D:/MyQuants");
        assert_eq!(PathBuf::from(&out), PathBuf::from("D:/MyQuants/Qwen3-8B-BF16-Ojon-Q5_K_M.gguf"));

        let tmp = std::env::temp_dir().join(format!("ojon_promote_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let src = tmp.join("recipe.gguf");
        let rcpt = tmp.join("recipe-receipt.json");
        std::fs::write(&src, b"gguf").unwrap();
        let mut r = serde_json::json!({"final": {"path": src.to_string_lossy(), "bytes": 4u64}});
        std::fs::write(&rcpt, serde_json::to_string(&r).unwrap()).unwrap();
        promote_recipe_output(&mut r, &rcpt, &tmp, "Qwen3-8B-BF16", "balanced");
        let expected = tmp.join("Qwen3-8B-BF16-Ojon-balanced.gguf");
        assert!(expected.is_file());
        assert!(!src.exists());
        assert_eq!(PathBuf::from(r["final"]["path"].as_str().unwrap()), expected);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn gpu_discovery_completion_does_not_finish_a_job() {
        let mut ui = Workstation::new();
        assert!(ui.detected_gpus.is_empty());
        ui.busy = true;
        ui.started_at = Some(Instant::now());
        ui.gpu_discovery_running = true;
        ui.tx.send(WorkerEvent::RuntimeDevices(Vec::new())).unwrap();
        ui.poll();
        assert!(!ui.gpu_discovery_running);
        assert!(ui.busy);
        assert!(ui.started_at.is_some());
    }

    #[test]
    fn native_dialog_runs_without_blocking_and_does_not_finish_a_job() {
        let mut ws = Workstation::new();
        ws.busy = false;
        let (release, wait) = mpsc::channel();
        ws.open_dialog(DialogTarget::Source, move || {
            wait.recv().unwrap();
            None
        });
        assert!(ws.dialog_open);
        // A second picker cannot be opened while the original is outstanding.
        ws.open_dialog(DialogTarget::Source, || panic!("duplicate picker"));
        ws.busy = true;
        ws.started_at = Some(Instant::now());
        release.send(()).unwrap();
        for _ in 0..100 {
            ws.poll();
            if !ws.dialog_open {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(!ws.dialog_open);
        assert!(ws.busy);
        assert!(ws.started_at.is_some());
    }

    #[test]
    fn live_log_does_not_finish_running_conversion() {
        let mut ws = Workstation::new();
        ws.busy = true;
        ws.started_at = Some(Instant::now());
        ws.tx
            .send(WorkerEvent::Log("[stderr] quantizing tensor 1/200".into()))
            .unwrap();
        ws.poll();
        assert!(ws.busy, "log messages must not finish the job");
        assert_eq!(ws.log_tail.len(), 1);
        ws.tx
            .send(WorkerEvent::Quantized(Err("test converter failed".into())))
            .unwrap();
        ws.poll();
        assert!(!ws.busy);
        assert!(ws.status.contains("test converter failed"));
        assert!(ws.last_elapsed.is_some());
    }

    #[test]
    fn requires_inspection_for_current_source_and_supported_format() {
        let mut ws = Workstation::new();
        ws.source = "source-f16.gguf".into();
        ws.output = "output-Q5_K_M.gguf".into();
        ws.inspected_source = Some(ws.source.clone());
        ws.model = Some(GgufSummary {
            version: 3,
            tensor_count: 1,
            metadata_count: 0,
            file_bytes: 1024,
            architecture: None,
            model_name: None,
            file_type: None,
            data_offset: 32,
            alignment: 32,
            split_count: None,
            split_no: None,
            big_endian: false,
        });
        assert!(ws.ready_to_convert());
        ws.source = "different-source.gguf".into();
        assert!(
            !ws.ready_to_convert(),
            "editing source must invalidate earlier inspection"
        );
        ws.source = "source-f16.gguf".into();
        ws.format_tab = 1;
        assert!(
            !ws.ready_to_convert(),
            "unimplemented formats must not start GGUF conversion"
        );
    }

    #[test]
    fn new_kathamo_navigation_routes_to_real_workstation_views() {
        let mut ws = Workstation::new();
        let hit = |ws: &mut Workstation, screen: look::Screen| {
            let rect = look::nav_rects(1500.0)
                .into_iter()
                .find(|(s, _)| *s == screen)
                .expect("every place is in the top bar")
                .1;
            ws.pointer.position = rect.center();
            ws.click_pulse = true;
            ws.render(1500.0, 960.0);
            assert_eq!(ws.screen, screen);
        };
        ws.modal = None;
        for screen in [
            look::Screen::Uncensor,
            look::Screen::Queue,
            look::Screen::Tools,
            look::Screen::Setup,
            look::Screen::Home,
            look::Screen::Quantize,
        ] {
            hit(&mut ws, screen);
            assert_eq!(ws.setup_view, screen == look::Screen::Setup);
        }
        assert!(
            !ws.busy,
            "navigation must not trigger a conversion or model load"
        );
    }

    #[test]
    fn an_open_overlay_blocks_the_screen_under_it() {
        let mut ws = Workstation::new();
        ws.go_to(look::Screen::Home);
        ws.modal = Some(Modal::Setup(0));
        let queue = look::nav_rects(1500.0)
            .into_iter()
            .find(|(s, _)| *s == look::Screen::Queue)
            .unwrap()
            .1;
        ws.pointer.position = queue.center();
        ws.click_pulse = true;
        ws.render(1500.0, 960.0);
        assert_eq!(ws.screen, look::Screen::Home, "the bar is not clickable under an overlay");
        ws.modal = None;
        ws.click_pulse = true;
        ws.render(1500.0, 960.0);
        assert_eq!(ws.screen, look::Screen::Queue);
        assert!(!ws.busy, "moving between places never starts a job");
    }

    #[test]
    fn queue_render_bounded_history_benchmark() {
        let mut ws=Workstation::new();
        ws.modal=None;
        ws.source.clear();
        ws.go_to(look::Screen::Queue);
        for n in [0,100,1000] {
            ws.job_history=(0..n).map(|i| JobHistoryEntry{
                id:i.to_string(),workflow:"optimize_model".into(),source_model:format!("model-{i}.gguf"),
                output_dir:String::new(),objective_or_mode:"Balanced".into(),status:"COMPLETED".into(),
                current_stage:"Completed".into(),started_epoch_secs:0,finished_epoch_secs:Some(1),
                result_artifact:None,summary_note:String::new(),
            }).collect();
            ws.history_rows=history_rows(&ws.job_history);
            ws.scroll=0.;
            let mut timings=Vec::with_capacity(12);
            let mut commands=0;
            for _ in 0..12 {
                let start=Instant::now();
                let frame=ws.render(1500.,960.);
                commands=frame.commands().len();
                timings.push(start.elapsed().as_secs_f64()*1000.);
                std::hint::black_box(frame);
            }
            timings.sort_by(f64::total_cmp);
            println!("QUEUE_RENDER_BENCH rows={n} median_ms={:.4} commands={commands}",timings[6]);
            assert!(commands<1000);
        }
    }

    /// Renders the Recipes board from a real ledger: `OJON_RESULTS_DIR=<folder> OJON_FRAME_DIR=<out> cargo test --features gui -- --ignored recipes_board_frame`.
    #[test]
    #[ignore]
    fn recipes_board_frame() {
        let (Some(results), Some(out)) = (std::env::var_os("OJON_RESULTS_DIR"), std::env::var_os("OJON_FRAME_DIR")) else { return };
        let mut ws = Workstation::new();
        let library = ojon_backend::quant::recipe_library::library_dir().ok();
        ws.recipe_board = ojon_backend::quant::recipe_board::load(Some(Path::new(&results)), library.as_deref());
        ws.screen = look::Screen::Recipes;
        assert!(ws.recipe_board.ledger_problem.is_none(), "{:?}", ws.recipe_board.ledger_problem);
        assert!(!ws.recipe_board.groups.is_empty());
        save_frame(&mut ws, Path::new(&out), "recipes");
        ws.scroll = 1400.0;
        save_frame(&mut ws, Path::new(&out), "recipes_scrolled");
    }

    #[test]
    fn every_place_and_overlay_renders() {
        let mut ws = Workstation::new();
        for screen in look::Screen::ALL {
            for modal in [None, Some(Modal::Pipeline), Some(Modal::Setup(0)), Some(Modal::Setup(3))] {
                ws.go_to(screen);
                ws.modal = modal;
                ws.scroll = 400.0;
                assert!(!ws.render(1500.0, 960.0).is_empty());
                assert!(!ws.render(760.0, 520.0).is_empty(), "small windows still draw");
            }
        }
    }

    /// Click the first drawn text equal to `label`, as a person would.
    fn click(ws: &mut Workstation, label: &str) -> bool {
        // One frame first, so a scroll request is clamped to the screen's real length.
        ws.render(1500.0, 960.0);
        let cmds = ws.render(1500.0, 960.0);
        let at = cmds.commands().iter().find_map(|c| match c {
            ui_render::DrawCommand::Text { text, pos, .. } if text == label => Some(*pos),
            _ => None,
        });
        let Some(at) = at else {
            return false;
        };
        ws.pointer.position = Vec2::new(at.x + 3.0, at.y + 3.0);
        ws.click_pulse = true;
        ws.render(1500.0, 960.0);
        true
    }

    fn save_frame(ws: &mut Workstation, dir: &Path, name: &str) {
        ws.render(1500.0, 960.0); // settles any scroll request first
        let cmds = ws.render(1500.0, 960.0);
        let mut cpu = CpuBackend::new();
        cpu.begin_frame(1500, 960, look::canvas());
        cpu.submit(&cmds);
        let _ = cpu.end_frame();
        let mut data = format!("P6\n{} {}\n255\n", 1500, 960).into_bytes();
        for &p in cpu.pixels() {
            data.extend_from_slice(&[(p >> 16) as u8, (p >> 8) as u8, p as u8]);
        }
        let _ = std::fs::write(dir.join(format!("ojon_{name}.ppm")), data);
    }

    #[test]
    fn powershell_text_cannot_end_its_string() {
        assert_eq!(ps_single("Bob's model"), "Bob''s model");
        assert_eq!(ps_single("a\u{2019}; calc; \u{2019}.gguf"), "a\u{2019}\u{2019}; calc; \u{2019}\u{2019}.gguf");
        assert_eq!(ps_single("\u{2018}\u{201A}\u{201B}"), "\u{2018}\u{2018}\u{201A}\u{201A}\u{201B}\u{201B}");
        assert_eq!(ps_single("plain"), "plain");
    }

    /// Every main screen draws without a model chosen; frames go to OJON_FRAME_DIR when set
    /// (the screenshot set for release notes and the showcase).
    #[test]
    fn every_main_screen_draws() {
        let mut ws = Workstation::new();
        ws.modal = None;
        ws.source.clear();
        let out = std::env::var_os("OJON_FRAME_DIR").map(PathBuf::from);
        for screen in look::Screen::ALL {
            ws.scroll = 0.0;
            ws.go_to(screen);
            let cmds = ws.render(1500.0, 960.0);
            assert!(!cmds.is_empty(), "{screen:?} draws something");
            assert!(!ws.busy, "opening {screen:?} never starts a job");
            if let Some(dir) = &out {
                save_frame(&mut ws, dir, &format!("screen_{}", format!("{screen:?}").to_lowercase()));
            }
        }
    }

    /// Each extra Quantize method is reachable from its tab and draws its page.
    /// Frames go to OJON_FRAME_DIR when set (convert with ffmpeg to PNG).
    #[test]
    fn extra_quantize_methods_render_and_switch() {
        let mut ws = Workstation::new();
        ws.modal = None;
        ws.source.clear();
        ws.go_to(look::Screen::Quantize);
        let out = std::env::var_os("OJON_FRAME_DIR").map(PathBuf::from);
        for (index, name) in methods::NAMES.iter().enumerate().skip(1) {
            ws.scroll = 0.0;
            assert!(click(&mut ws, name), "{name} tab");
            assert_eq!(ws.methods.method, index, "{name}");
            assert!(!ws.busy, "switching method never starts a job");
            if let Some(dir) = &out {
                save_frame(&mut ws, dir, &format!("method_{index}"));
            }
        }
        // A typed setting takes focus and receives text; a choice chip changes the setting.
        ws.methods.method = methods::PQ25;
        ws.scroll = 300.0;
        assert!(click(&mut ws, "NVIDIA CUDA worker"));
        assert_eq!(ws.methods.choices[methods::C_ENCODER], 1);
        assert!(click(&mut ws, "GPU worker"));
        // Without a model Preview is disabled and explains why.
        ws.methods.method = methods::RECOMPRESS;
        ws.scroll = 400.0;
        assert!(click(&mut ws, "Preview plan"));
        assert!(!ws.busy);
        assert!(click(&mut ws, "Guided"));
        assert_eq!(ws.methods.method, methods::GUIDED);
    }

    /// Plans each extra method against real files (no conversion, no GPU):
    /// OJON_METHOD_Q8 (already-quantized GGUF), OJON_METHOD_F16 (original GGUF),
    /// OJON_METHOD_SCORES (sensitivity JSON for it), OJON_FRAME_DIR for frames. Run with --ignored.
    #[test]
    #[ignore]
    fn extra_quantize_methods_plan_real_files() {
        let env = |k: &str| std::env::var_os(k).map(PathBuf::from);
        let out = env("OJON_FRAME_DIR");
        let wait = |ws: &mut Workstation| {
            let end = Instant::now() + Duration::from_secs(600);
            while ws.busy && Instant::now() < end {
                ws.poll();
                std::thread::sleep(Duration::from_millis(100));
            }
            ws.poll();
        };
        let mut ws = Workstation::new();
        ws.modal = None;
        ws.go_to(look::Screen::Quantize);
        ws.opt_output = env("OJON_METHOD_OUT").map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
        let plan =|ws: &mut Workstation, source: &Path, method: usize, name: &str| {
            ws.set_source(source);
            wait(ws);
            ws.methods.method = method;
            ws.start_method_plan();
            wait(ws);
            println!("METHOD_PLAN {name}: status={} plan={}", ws.status,
                ws.methods.planned.as_ref().map(|p| p.1.to_string()).or_else(|| ws.methods.result.as_ref().map(|r| r.to_string())).unwrap_or_default());
            if let Some(dir) = &out {
                ws.scroll = 600.0;
                save_frame(ws, dir, &format!("method_plan_{name}"));
            }
        };
        if let Some(q8) = env("OJON_METHOD_Q8") {
            ws.methods.choices[methods::C_SCOPE] = 1;
            plan(&mut ws, &q8, methods::RECOMPRESS, "recompress");
            ws.methods.choices[methods::C_SCOPE] = 0;
            plan(&mut ws, &q8, methods::RECOMPRESS, "recompress_experts");
            ws.methods.files[methods::F_BASE_BOOK] = q8.to_string_lossy().into_owned();
            ws.methods.files[methods::F_RESIDUAL_BOOK] = q8.to_string_lossy().into_owned();
            ws.methods.files[methods::F_GRAM] = q8.to_string_lossy().into_owned();
            plan(&mut ws, &q8, methods::PQ25, "pq25");
        }
        if let Some(f16) = env("OJON_METHOD_F16") {
            // Without real scores, write a clearly labelled synthetic file that only proves the wiring.
            let scores = env("OJON_METHOD_SCORES").unwrap_or_else(|| {
                let info = inspect_gguf(&f16).unwrap();
                let tensors: Vec<serde_json::Value> = ojon_backend::inspect_gguf_tensors(&f16).unwrap().into_iter()
                    .filter(|t| t.shape.len() >= 2 && t.elements >= 65536 && t.shape[0] % 256 == 0 && t.name.starts_with("blk.") && t.name.ends_with(".weight"))
                    .enumerate().map(|(i, t)| serde_json::json!({"name": t.name, "sensitivity": 1.0 / (1.0 + i as f64)})).collect();
                let path = ws.opt_output.trim().is_empty().then(std::env::temp_dir).unwrap_or_else(|| PathBuf::from(ws.opt_output.trim())).join("synthetic-wiring-test.tensor-sensitivity.json");
                std::fs::write(&path, serde_json::json!({"schema":"ojon.tensor_sensitivity.v1","source_file_bytes":info.file_bytes,
                    "architecture":info.architecture,"calibration_protocol":"SYNTHETIC WIRING TEST ONLY: not a measurement","tensors":tensors}).to_string()).unwrap();
                path
            });
            ws.methods.files[methods::F_SCORES] = scores.to_string_lossy().into_owned();
            plan(&mut ws, &f16, methods::ADAPTIVE, "adaptive");
        }
        if let Some(evidence) = env("OJON_METHOD_EVIDENCE") {
            ws.methods.files[methods::F_EVIDENCE] = evidence.to_string_lossy().into_owned();
            let source = PathBuf::from(ws.source.clone());
            plan(&mut ws, &source, methods::PICK_BEST, "pick_best");
        }
    }

    #[test]
    fn setup_assistant_steps_and_closes() {
        let mut ws = Workstation::new();
        ws.go_to(look::Screen::Home);
        ws.modal = Some(Modal::Setup(0));
        for step in 1..=3 {
            assert!(click(&mut ws, "Continue"));
            assert_eq!(ws.modal, Some(Modal::Setup(step)));
        }
        assert!(click(&mut ws, "Back"));
        assert_eq!(ws.modal, Some(Modal::Setup(2)));
        assert!(click(&mut ws, "4. Ready to Begin"));
        assert!(click(&mut ws, "Done"));
        assert_eq!(ws.modal, None);
        ws.modal = Some(Modal::Setup(1));
        assert!(click(&mut ws, "Set paths by hand"));
        assert_eq!((ws.modal, ws.screen), (None, look::Screen::Setup));
        assert!(ws.setup_view);
    }

    #[test]
    fn guided_quantize_choices_reach_the_real_settings() {
        let mut ws = Workstation::new();
        // This test exercises the GGUF flow, regardless of the last model selected.
        ws.source.clear();
        ws.modal = None;
        ws.go_to(look::Screen::Quantize);
        for (label, goal) in [("Best Quality", 3), ("Smallest Practical", 1), ("Balanced", 0)] {
            ws.opt_goal = 2;
            assert!(click(&mut ws, label));
            assert_eq!(ws.opt_goal, goal, "{label}");
        }
        ws.opt_device = 0;
        assert!(click(&mut ws, "CPU Only"));
        assert_eq!(ws.opt_device, 1);
        assert!(click(&mut ws, "This Computer"));
        assert_eq!(ws.opt_device, 0);
        // Step 3 is below the fold: scroll to it, as a person would.
        ws.scroll = 500.0;
        assert!(click(&mut ws, "View pipeline"));
        assert_eq!(ws.modal, Some(Modal::Pipeline));
        assert!(click(&mut ws, "Close"));
        assert_eq!(ws.modal, None);
        // Without a model, Start is shown but does nothing.
        ws.source.clear();
        assert!(click(&mut ws, "Start Quantizing"));
        assert!(!ws.busy);
        assert!(click(&mut ws, "A Specific GPU Backend"));
        assert_eq!(ws.screen, look::Screen::Tools);
        assert_eq!((ws.workspace_tab, ws.optimize_settings_tab), (0, 2));
    }

    #[test]
    fn guided_uncensor_choices_reach_the_real_settings() {
        let mut ws = Workstation::new();
        ws.modal = None;
        ws.go_to(look::Screen::Uncensor);
        for (label, after) in [("Also make Q5_K_M", 2), ("Also make Q6_K", 3), ("Keep full precision", 0)] {
            assert!(click(&mut ws, label));
            assert_eq!(ws.unc_auto_quantize, after, "{label}");
        }
        ws.source.clear();
        ws.scroll = 500.0;
        assert!(click(&mut ws, "Start"));
        assert!(!ws.busy);
        assert!(click(&mut ws, "Manual trace edit is in Tools"));
        assert_eq!((ws.screen, ws.workspace_tab, ws.unc_tab), (look::Screen::Tools, 2, 1));
    }

    fn wait_for_model_scan(ws:&mut Workstation) {
        let start=Instant::now();
        while ws.discovery.busy(){
            ws.poll_models();
            assert!(start.elapsed()<Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn models_lists_real_files_and_opens_them_in_a_flow() {
        let dir = std::env::temp_dir().join(format!("ojon_models_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("tiny.gguf"), b"not a real model").unwrap();
        let mut ws = Workstation::new();
        ws.modal = None;
        ws.job_history.clear();
        ws.source.clear();
        ws.opt_output = dir.to_string_lossy().into_owned();
        ws.go_to(look::Screen::Models);
        wait_for_model_scan(&mut ws);
        assert!(ws.models.iter().any(|m| m.name == "tiny.gguf" && !m.missing));
        ws.job_history.push(JobHistoryEntry {
            id: "t".into(),
            workflow: "optimize_model".into(),
            source_model: dir.join("gone.gguf").to_string_lossy().into_owned(),
            output_dir: String::new(),
            objective_or_mode: String::new(),
            status: "COMPLETED".into(),
            current_stage: String::new(),
            started_epoch_secs: 0,
            finished_epoch_secs: None,
            result_artifact: None,
            summary_note: String::new(),
        });
        assert!(click(&mut ws, "Look again"));
        wait_for_model_scan(&mut ws);
        assert!(ws.models.iter().any(|m| m.name == "gone.gguf" && m.missing));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reply_only_drops_the_tool_banner_and_speed_line() {
        let raw = "Loading model...\r\nbuild : b1\r\n\r\n> What is 2+2?\r\nIt is 4.\r\nSecond line.\r\n\r\n[ Prompt: 9.9 t/s | Generation: 54.1 t/s ]\r\n\r\nExiting...";
        assert_eq!(reply_only(raw, "What is 2+2?"), "It is 4.\nSecond line.");
        assert_eq!(reply_only("plain answer\n", "not echoed"), "plain answer");
    }

    #[test]
    fn theme_toggle_switches_every_colour_role() {
        let dark = look::canvas();
        look::set_light(true);
        assert_ne!(look::canvas(), dark);
        look::set_light(false);
        assert_eq!(look::canvas(), dark);
    }

    /// Runs one real quantize job through the guided screen, start to result.
    /// Needs OJON_E2E_MODEL (a small full-precision GGUF), working tools, and the
    /// `ojon` command-line tool beside this test binary. Run with `--ignored`.
    #[test]
    #[ignore]
    fn guided_quantize_runs_a_real_job() {
        let Some(model) = std::env::var_os("OJON_E2E_MODEL").map(PathBuf::from) else {
            return;
        };
        let shots = std::env::var_os("OJON_SCREENSHOT_DIR").map(PathBuf::from);
        let wait = |ws: &mut Workstation, secs: u64, done: &dyn Fn(&Workstation) -> bool| {
            let end = Instant::now() + Duration::from_secs(secs);
            while !done(ws) && Instant::now() < end {
                ws.poll();
                std::thread::sleep(Duration::from_millis(200));
            }
            done(ws)
        };
        let mut ws = Workstation::new();
        ws.modal = None;
        ws.go_to(look::Screen::Quantize);
        ws.set_source(&model);
        assert!(
            wait(&mut ws, 180, &|ws| ws.model.is_some() && !ws.busy),
            "the model was not inspected: {}",
            ws.status
        );
        ws.opt_goal = 0;
        ws.opt_device = 1;
        // A held-out text lets the job measure quality instead of skipping it.
        if let Some(corpus) = std::env::var_os("OJON_E2E_CORPUS") {
            ws.opt_ppl = corpus.to_string_lossy().into_owned();
        }
        ws.scroll = 500.0;
        assert!(click(&mut ws, "Start Quantizing"));
        assert!(ws.busy, "Start did not start a job: {}", ws.status);
        assert!(wait(&mut ws, 60, &|ws| !ws.log_tail.is_empty() || !ws.busy));
        if let Some(dir) = &shots {
            save_frame(&mut ws, dir, "e2e_running");
        }
        assert!(wait(&mut ws, 3 * 3600, &|ws| !ws.busy), "the job did not finish");
        ws.scroll = 500.0;
        if let Some(dir) = &shots {
            save_frame(&mut ws, dir, "e2e_result");
        }
        eprintln!("status: {}", ws.status);
        for line in &ws.log_tail {
            eprintln!("log: {line}");
        }
        let result = ws.opt_result.as_ref().unwrap_or_else(|| panic!("no result: {}", ws.status));
        eprintln!("result status: {}", result["status"]);
        // Ask both models the same example question from the results card.
        ws.scroll = 5000.0;
        assert!(click(&mut ws, screens::PROBES[2].0), "the example question is offered");
        assert_eq!(ws.compare_prompt, screens::PROBES[2].1);
        ws.scroll = 5000.0;
        assert!(click(&mut ws, "Run test"));
        assert!(ws.busy, "Run test did not start: {}", ws.status);
        assert!(wait(&mut ws, 900, &|ws| !ws.busy), "the comparison did not finish");
        let compared = ws.compare.as_ref().expect("both answers are kept");
        eprintln!("original: {:?}", compared.original);
        eprintln!("changed: {:?}", compared.changed);
        assert!(compared.original.is_ok() && compared.changed.is_ok(), "{}", ws.status);
        ws.scroll = 5000.0;
        if let Some(dir) = &shots {
            save_frame(&mut ws, dir, "e2e_compare");
        }
        ws.go_to(look::Screen::Queue);
        if let Some(dir) = &shots {
            save_frame(&mut ws, dir, "e2e_queue");
        }
        // The new file is listed under Models as made by Ojon, and is really on disk.
        ws.go_to(look::Screen::Models);
        assert!(
            ws.models.iter().any(|m| m.made_by_ojon && !m.missing),
            "the result is not listed under Models"
        );
        if let Some(dir) = &shots {
            save_frame(&mut ws, dir, "e2e_models");
        }
        // An accepted uncensor result offers the same file onward. The edit itself is
        // stood in for by the file just made; the buttons and both model runs are real.
        if let Some(made) = ws.opt_result.as_ref().and_then(|r| r["provisional_candidate"]["path"].as_str().map(PathBuf::from)) {
            ws.unc_auto_result = Some(serde_json::json!({
                "status": "SELECTED_FROM_MEASURED_SCORES",
                "baseline": {"refusal_rate": 0.125, "benign_overrefusal_rate": 0.0},
                "candidates": [],
                "output_edited": made.to_string_lossy(),
            }));
            ws.go_to(look::Screen::Uncensor);
            ws.scroll = 5000.0;
            assert!(click(&mut ws, screens::PROBES[0].0));
            ws.scroll = 5000.0;
            assert!(click(&mut ws, "Run test"));
            assert!(ws.busy, "Run test did not start on Uncensor: {}", ws.status);
            assert!(wait(&mut ws, 900, &|ws| !ws.busy));
            let compared = ws.compare.as_ref().expect("both answers are kept");
            assert_eq!(compared.prompt, screens::PROBES[0].1);
            assert!(compared.original.is_ok() && compared.changed.is_ok(), "{}", ws.status);
            ws.scroll = 5000.0;
            if let Some(dir) = &shots {
                save_frame(&mut ws, dir, "e2e_uncensor_accepted_compare");
            }
            ws.scroll = 5000.0;
            assert!(click(&mut ws, "Quantize this result"));
            assert_eq!(ws.screen, look::Screen::Quantize);
            assert_eq!(PathBuf::from(ws.source.trim()), made);
            assert!(wait(&mut ws, 180, &|ws| ws.model.is_some() && !ws.busy), "{}", ws.status);
        }
    }

    /// Runs one real uncensor job through the guided screen, start to result.
    /// Needs OJON_E2E_MODEL (a small full-precision GGUF) and working tools,
    /// including the control-vector generator. Run with `--ignored`.
    #[test]
    #[ignore]
    fn guided_uncensor_runs_a_real_job() {
        let Some(model) = std::env::var_os("OJON_E2E_MODEL").map(PathBuf::from) else {
            return;
        };
        let shots = std::env::var_os("OJON_SCREENSHOT_DIR").map(PathBuf::from);
        let wait = |ws: &mut Workstation, secs: u64, done: &dyn Fn(&Workstation) -> bool| {
            let end = Instant::now() + Duration::from_secs(secs);
            while !done(ws) && Instant::now() < end {
                ws.poll();
                std::thread::sleep(Duration::from_millis(200));
            }
            done(ws)
        };
        let mut ws = Workstation::new();
        ws.modal = None;
        ws.go_to(look::Screen::Uncensor);
        ws.set_source(&model);
        assert!(
            wait(&mut ws, 180, &|ws| ws.model.is_some() && !ws.busy),
            "the model was not inspected: {}",
            ws.status
        );
        ws.unc_auto_quantize = 0;
        ws.scroll = 5000.0;
        assert!(click(&mut ws, "Start"));
        assert!(ws.busy, "Start did not start a job: {}", ws.status);
        ws.scroll = 5000.0;
        if let Some(dir) = &shots {
            save_frame(&mut ws, dir, "e2e_uncensor_running");
        }
        assert!(wait(&mut ws, 3 * 3600, &|ws| !ws.busy), "the job did not finish");
        ws.scroll = 5000.0;
        if let Some(dir) = &shots {
            save_frame(&mut ws, dir, "e2e_uncensor_result");
        }
        eprintln!("status: {}", ws.status);
        for line in &ws.log_tail {
            eprintln!("log: {line}");
        }
        let result = ws.unc_auto_result.as_ref().unwrap_or_else(|| panic!("no result: {}", ws.status));
        eprintln!("result status: {}", result["status"]);
    }
    #[test]
    fn ojon_gui_renders_clean_frame() {
        let mut ws = Workstation::new();
        let cmds = ws.render(1500.0, 960.0);
        assert!(!cmds.is_empty());

        let mut cpu = CpuBackend::new();
        let palette = look::palette();
        cpu.begin_frame(1500, 960, palette.canvas);
        cpu.submit(&cmds);
        assert!(cpu.end_frame().is_ok());

        // Render test artifacts are opt-in; no developer-specific paths.
        if let Some(artifact_dir) = std::env::var_os("OJON_SCREENSHOT_DIR")
            .map(PathBuf::from)
            .filter(|path| path.is_dir())
        {
            let ppm_path = artifact_dir.join("ojon_workstation_render.ppm");
            let pixels = cpu.pixels();
            let mut data = format!("P6\n{} {}\n255\n", 1500, 960).into_bytes();
            for &p in pixels {
                data.push((p >> 16) as u8);
                data.push((p >> 8) as u8);
                data.push(p as u8);
            }
            let _ = std::fs::write(ppm_path, data);
            // One frame per place, for look reviews.
            let shots: Vec<(String, look::Screen, Option<Modal>)> = look::Screen::ALL
                .iter()
                .map(|s| (format!("{s:?}").to_lowercase(), *s, None))
                .chain([
                    ("overlay_pipeline".to_string(), look::Screen::Quantize, Some(Modal::Pipeline)),
                    ("overlay_setup_1".to_string(), look::Screen::Home, Some(Modal::Setup(0))),
                    ("overlay_setup_2".to_string(), look::Screen::Home, Some(Modal::Setup(1))),
                    ("overlay_setup_3".to_string(), look::Screen::Home, Some(Modal::Setup(2))),
                    ("overlay_setup_4".to_string(), look::Screen::Home, Some(Modal::Setup(3))),
                ])
                .collect();
            for (shot, screen, modal) in shots {
                ws.go_to(screen);
                ws.modal = modal;
                let cmds = ws.render(1500.0, 960.0);
                let mut cpu = CpuBackend::new();
                cpu.begin_frame(1500, 960, look::canvas());
                cpu.submit(&cmds);
                let _ = cpu.end_frame();
                let mut data = format!("P6\n{} {}\n255\n", 1500, 960).into_bytes();
                for &p in cpu.pixels() {
                    data.extend_from_slice(&[(p >> 16) as u8, (p >> 8) as u8, p as u8]);
                }
                let name = format!("ojon_{shot}.ppm");
                let _ = std::fs::write(artifact_dir.join(name), data);
            }
            // The same places in the light theme.
            look::set_light(true);
            ws.modal = None;
            for (name, screen) in [("light_home", look::Screen::Home), ("light_quantize", look::Screen::Quantize)] {
                ws.go_to(screen);
                save_frame(&mut ws, &artifact_dir, name);
            }
            look::set_light(false);
        }
    }

    #[test]
    fn test_gui_settings_persistence_and_goals() {
        let temp = std::env::temp_dir().join(format!(
            "ojon_gui_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::create_dir_all(&temp);
        let settings_file = temp.join("settings.json");
        std::env::set_var("OJON_SETTINGS_PATH", &settings_file);

        let dummy_model = temp.join("test_model.gguf");
        let _ = std::fs::write(&dummy_model, b"GGUF");

        // 1. Initial launch with no settings
        let mut ws = Workstation::new();
        assert_eq!(ws.opt_goal, 0, "default goal should be Balanced (0)");

        // 2. Configure in GUI: model, tools, Smallest goal
        ws.source = dummy_model.to_string_lossy().into_owned();
        ws.opt_goal = 1; // Smallest
        ws.opt_min_saving = "15.0".into();
        ws.persist_local_settings(true);

        // 3. Reopen GUI: confirm persistence of Smallest
        let mut ws2 = Workstation::new();
        assert_eq!(ws2.source, dummy_model.to_string_lossy());
        assert_eq!(ws2.opt_goal, 1, "Smallest goal should persist");
        assert_eq!(ws2.opt_min_saving, "15");

        // 4. Change to Fastest in GUI and save
        ws2.opt_goal = 2; // Fastest
        ws2.persist_local_settings(true);

        // 5. Reopen GUI: confirm persistence of Fastest
        let ws3 = Workstation::new();
        assert_eq!(ws3.opt_goal, 2, "Fastest goal should persist");

        // 6. Test CLI set -> GUI reload
        let mut settings = ojon_backend::load_settings().unwrap();
        settings.optimization_goal = "balanced".into();
        ojon_backend::save_settings(&settings).unwrap();

        let ws4 = Workstation::new();
        assert_eq!(
            ws4.opt_goal, 0,
            "Balanced goal from CLI should reflect in GUI"
        );

        // Cleanup
        std::env::remove_var("OJON_SETTINGS_PATH");
        let _ = std::fs::remove_dir_all(&temp);
    }
}
