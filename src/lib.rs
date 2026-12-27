//! Ojon's independent Rust backend: native scalar weight packing plus optional public ML engines.
//! No GUI, Python, network access, or model weights are required for inspection.

pub mod core;
pub mod eval;
pub mod models;
pub mod quant;
pub mod uncensor;
pub mod workflows;

// Root-level module re-exports for transparent backward compatibility
// Core
pub use self::core::discovery;
pub use self::core::jobs;
pub use self::core::probe;
pub use self::core::resource;
pub use self::core::settings;
pub use self::core::smoke;

// Quant
pub use self::quant::adaptive;
pub use self::quant::advanced;
pub use self::quant::ara;
pub use self::quant::autoround;
pub use self::quant::calibration;
pub use self::quant::corpus;
pub use self::quant::embed_parity;
pub use self::quant::exl3;
pub use self::quant::kld;
pub use self::quant::packed;
pub use self::quant::ppl;
pub use self::quant::quant_compare;
pub use self::quant::quant_parity;
pub use self::quant::recipe;
pub use self::quant::recipe_run;
pub use self::quant::sweep;
pub use self::quant::wer;
pub use self::quant::whisper_parity;
pub use self::quant::ocr_parity;

// Uncensor
pub use self::uncensor::abliteration;
pub use self::uncensor::activation_trace;
pub use self::uncensor::compressed_edit;
pub use self::uncensor::cvector_import;
pub use self::uncensor::gguf_edit;
pub use self::uncensor::model_edit;
pub use self::uncensor::refusal;
pub use self::uncensor::uncensor_auto;
pub use self::uncensor::uncensor_trace;

// Models
pub use self::models::diffusion;
pub use self::models::diffusion_gguf;
pub use self::models::diffusion_sweep;
pub use self::models::gguf;
pub use self::models::hf;
pub use self::models::llama;
pub use self::models::mmproj;
pub use self::models::mtp;
pub use self::models::model_build;
pub use self::models::whisper;
pub use self::models::lora_merge;
pub use self::models::weight_patch;

// Eval
pub use self::eval::benchmark;
pub use self::eval::eval_session;
pub use self::eval::method_select;
pub use self::eval::quality;
pub use self::eval::task_eval;

// Workflows
pub use self::workflows::adapter_smoke;
pub use self::workflows::optimize_workflow;
pub use self::workflows::pipeline;
pub use self::workflows::options;
pub use self::workflows::research_routes;
pub use self::workflows::simple_workflow;

// Re-export specific public items
pub use self::workflows::flint_pipeline;
pub use self::workflows::flint_pipeline::{
    assemble_flint_hybrid_gguf, assess_flint_hardware_fit, compare_flint_logits_files,
    evaluate_flint_candidate_logits, generate_flint_roco_recipe, inspect_flint_moe,
    parity_gate_passes, plan_flint_pipeline, plan_flint_uncensor, promote_flint_candidate,
    router_storage_type_match_pct, run_flint_functional_suite, verify_moe_router_storage,
    FlintDirectLogitsComparison, FlintHardwareFit, FlintMoETopology, FlintParityReceipt,
    FlintPipelinePlan, FlintUncensorPlan,
};
pub use abliteration::{
    direction_from_activations, prepare_abliteration, run_abliteration, AblationPlan,
    AblationResult,
};
pub use activation_trace::{compile_activation_recipe, save_activation_recipe, ActivationRecipe};
pub use adapter_smoke::{
    prepare_adapter_smoke, run_adapter_smoke, AdapterSmokePlan, AdapterSmokeRequest,
    AdapterSmokeResult,
};
pub use adaptive::{
    allocate_bits, allocate_bits_with_strategy, compare_allocation_strategies,
    extract_sensitivity_from_imatrix, parse_tensor_sensitivity, prepare_adaptive, run_adaptive,
    sensitive_spine_pinning_recipe, AdaptivePlan, AdaptiveRequest, AllocationStrategy, TensorScore,
};
pub use advanced::{
    discover_advanced, plan_gsq, plan_gsq_assemble, plan_rco_assemble, plan_rco_database,
    plan_rco_search, run_advanced, AdvancedPlan,
};
pub use ara::{fit_ara, fit_ara_file, save_ara_recipe, AraFitResult};
pub use autoround::{prepare_autoround_plan, run_autoround, AutoRoundDevice, AutoRoundPlan};
pub use benchmark::{compare_bench_files, prepare_bench, run_bench, BenchPlan};
pub use calibration::{prepare_imatrix, run_imatrix, ImatrixPlan};
pub use compressed_edit::{
    prepare_compressed_edit, prepare_compressed_edit_with_recipe, run_compressed_edit,
    CompressedEditPlan, CompressedEditResult,
};
pub use cvector_import::{
    rank_control_vector_blocks, recipe_from_control_vector, recipe_from_control_vector_with_options,
    recipe_from_control_vector_writers, writer_map,
};
pub use diffusion::{
    discover_diffusion, inspect_diffusion_recipe, plan_diffusion, run_diffusion, DiffusionEngine,
    DiffusionFormat, DiffusionKind, DiffusionPlan, DiffusionPlanRequest, DiffusionResult,
};
pub use discovery::{
    backend_specs, bundled_data_dir, bundled_data_file, discover_backends, discovered_path,
    hf_python_path, open_official_download_page, probe_backend_capabilities,
    probe_quantizer_capabilities, probe_quantizer_formats, probe_runtime_devices, BackendId,
    FoundBackend, Integration,
};
pub use exl3::{prepare_exl3, run_exl3, Exl3Plan, Exl3Request};
pub use gguf::{
    classify_tensor_role, ggml_type_block_info, ggml_type_name, inspect_gguf, inspect_gguf_tensors,
    inspect_model_topology, GgufSummary, GgufTensor, ModelTopology, RuntimeMemoryEstimate,
};
pub use gguf_edit::{
    prepare_gguf_abliteration, prepare_gguf_abliteration_value, run_gguf_abliteration,
    GgufAblationPlan,
};
pub use hf::{
    inspect_hf_folder, prepare_hf, quantize_hf, quantize_hf_with_log, HfFolderInfo, HfQuantizePlan,
    HfQuantizeResult,
};
pub use jobs::{
    clear_job_cancel, finish_job_history, is_job_cancelled, job_history_path, load_job_history,
    record_job_start, request_job_cancel, save_job_history, update_job_stage, JobHistoryEntry,
};
pub use llama::{
    prepare_gguf, prepare_recompress_gguf, quantize_gguf, quantize_gguf_with_log, Precision,
    QuantizePlan, QuantizeResult, RecompressScope,
};
pub use method_select::{choose_edit_method, choose_edit_method_file, MethodChoice};
pub use model_build::{
    prepare_model_build, run_model_build, ModelBuildPlan, ModelBuildRequest, ModelBuildResult,
};
pub use model_edit::{
    prepare_model_abliteration, run_model_abliteration, ModelAblationPlan, ModelAblationResult,
};
pub use optimize_workflow::{
    plan_optimize_workflow, run_optimize_workflow, OptimizeGoal, OptimizeWorkflowRequest,
};
pub use options::plan_options;
pub use packed::{plan_pack, run_pack, unpack, PackPlan, PackResult};
pub use ppl::{evaluate_sweep, parse_final_perplexity, PplSettings};
pub use probe::{probe_model, ModelCategory, ModelProbe};
pub use quality::{
    evaluate_optimization_readiness, parse_quality_report, recommend, QualityReport,
};
pub use quant_compare::{
    prepare_existing_quant_comparison, run_existing_quant_comparison, ExistingQuantPlan,
};
pub use quant_parity::{
    prepare_quant_parity, run_quant_parity, QuantParityOptions, QuantParityPlan,
};
pub use research_routes::{
    prepare_research, run_research, ResearchKind, ResearchPlan, ResearchRequest,
};
pub use resource::{
    assess_resources, discover_runtime_gpu_devices, is_integrated_gpu_name,
    resolve_auto_runtime_device, resource_plan, ResourceAssessment, ResourceMode, RuntimeGpuDevice,
};
pub use settings::{find_heldout_corpus, load_settings, save_settings, settings_path, user_corpora_dir, LocalSettings};
pub use smoke::{smoke_gguf, smoke_gguf_capture, SmokeCapture};
pub use sweep::{execute_sweep, parse_precisions, prepare_sweep, SweepPlan};
pub use task_eval::{
    inspect_task_suite, parse_eval_suite, prepare_eval, run_eval, EvalPlan, EvalRequest, EvalSuite,
};
pub use uncensor_auto::{prepare_uncensor_auto, run_uncensor_auto, UncensorAutoRequest};
pub use uncensor_trace::{prepare_uncensor_from_trace, run_uncensor_from_trace, UncensorTracePlan};

