# Ojon user guide

Ojon helps you make compatible AI models smaller, reuse compression recipes, compare results and edit supported model weights. Use the Windows desktop app, CLI or an agent that reads plans and receipts.

[Quick start](#install) · [Choose a compression goal](#choose-a-compression-goal) · [GGUF](#automatic-quantization) · [Image and video](#image-and-video-quantization) · [Recipes](recipes/README.md) · [Weight editing](#apply-a-weight-delta-then-compress) · [Compare](#hardware-and-quality-checks) · [Uncensor](#uncensor-workflow) · [Merge](#merge-checkpoints)

Start with the model you already have. If full precision cannot fit your machine, compare the smaller candidate against your working quantized model rather than assuming the full-precision original must be run.

## Model compatibility examples

Ojon provides source-first conversion workflows for supported language, vision-language, image and video model formats. These are real examples, not a universal compatibility guarantee.

| Model | Conversion / functionality | Current verification |
| --- | --- | --- |
| **Qwen3-0.6B (LLM)** | F16 GGUF to a measured mixed-precision recipe (Q4_K embeddings, Q5_K elsewhere); 1.51 GB to 503 MB | Prior local conversion and held-out distribution measurements documented; broad task-quality retention is not established |
| **FrogNano 4B (LLM)** | Separately edited BF16 model converted to Q4_K_M GGUF (2.78 GB) | Previous local quantized inference and small task comparison documented; the behavioral edit was **not** shown to reduce refusals |
| **P-H3 Image** | BF16 safetensors to Q4_K GGUF: **40.47 GB to 11.62 GB (71.28% smaller)** | 532 tensors retained, 314 Q4_K tensors; output reopened and inspected; local image-generation and image-edit runs completed; matched BF16 visual parity not measured |
| **MiniMax H3-Image** | Original BF16 40.23 GB; Ojon Q4 GGUF 11.87 GB, Q5 GGUF 13.91 GB, W4A8 safetensors 12.55 GB, W6A8 safetensors 17.37 GB | Local generated images and edits recorded for the quantized variants, with a matched-prompt comparison grid; original BF16 image baseline was not run in the same environment |
| **RelayVSR x2** | Native INT8 5.163 GB to mixed W4A8/W6A8 3.775 GB; **26.88% smaller**, no BF16 download | 300 converted matrices, both generated 31 frames at 1280 × 720 on Intel Arc Pro B60; direct output SSIM 0.9897. [Exact precision map](recipes/relayvsr-x2-int8-balanced.json). Short test only; no universal speed or quality guarantee. |
| **MiniMax H3 (video)** | W4A4/OrbitQuant component and NVFP4 checkpoint adapter commands plus ComfyUI video testing | A W4A8 MiniMax video was demonstrated using external weights; Ojon-origin quantized weights and a fully verified release still require their own conversion and playback checks |
| **Multimodal VLMs** | GGUF quantization with optional vision-projector conversion plus llama.cpp multimodal parity hooks | Command paths available; each architecture, projector, runtime load and vision quality needs a model-specific test |

### Try the supported workflows

For an F16/BF16 text-model GGUF, use [automatic quantization](#automatic-quantization). For the P-H3 image-model family, use a compatible stable-diffusion.cpp `sd-cli` build:

```sh
ojon diffusion-gguf-plan original-image.safetensors output-image.gguf --tool sd-cli --kind image --format q4_K
ojon diffusion-gguf-run original-image.safetensors output-image.gguf --tool sd-cli --kind image --format q4_K --confirm
```

The command writes a quantized diffusion-model file, **not** its separate text encoder or VAE. Actual image generation requires the matching components and a compatible runtime. For video conversion options, see the [MiniMax H3 guide](docs/MINIMAX_H3.md). For multimodal models, use `ojon --help` to inspect the `quantize-hf` / projector and parity options.

A successful format conversion proves that Ojon created and inspected an artifact; it does not, by itself, prove runtime loading, equal image/video quality, lower VRAM use or faster generation.

## Install

### Windows package

Download the [latest Windows x64 release](https://github.com/jony100200/Ojon/releases/latest), extract it, and open `ojon-gui.exe`. Run `Install Ojon.cmd` if you want a Start Menu shortcut. Use the CLI in the same directory, or add its installation folder to PATH. Ojon does not bundle model weights or automatically install external backends.

### Build from source

1. Install Rust and Cargo.
2. Clone the repository and build the CLI.
3. Use `backends` to see which model-processing tools are available.

```bash
git clone https://github.com/jony100200/Ojon.git
cd Ojon
cargo build --release --locked --bin ojon
cargo run --release --locked --bin ojon -- backends
```

Use `cargo run --release --locked --bin ojon -- --help` for the complete command reference.

## Advanced v0.3.0 tools

Use the existing GGUF plan/run workflow with the explicit `--recompress` scope (`experts`, `ple`, `experts+ple`, or Qwen4-specific `ple-q5_0` / `experts+ple-q5_0`). Choose Q4_K_M, Q5_K_M or Q6_K and a compatible llama-quantize backend. Recompression is lossy against an already-quantized input; Ojon verifies the intended output tensor layout and exact bytes of unselected tensors, not model intelligence.

The native embedding converter accepts explicit BF16 token embedding tensor names and writes a new checkpoint with rowwise INT8 weights and F32 scales for the compatible ComfyUI loader:

```sh
ojon_encoder_int8 original.safetensors smaller.safetensors model.encoder.embed_tokens.weight --confirm
```

The example tensor name applies only to matching checkpoints. Inspect your model first. The converter verifies reconstruction error and preserves other tensor data; independently test the output in its runtime.

The package also includes `ojon_ple_encode` and `ojon_ple_pack` for specialized PQ25 workflows. See [PQ25 GPU guide](docs/ple-gpu.md) for requirements; GPU workers and codebooks are not bundled. Use the exact verified codebooks and a compatible runtime.

See `ojon --help` for measured candidate selection using `hybrid-select`. Supplied evidence must use comparable task suites, hardware and run settings.

## Inspect a model

```bash
cargo run --release --locked --bin ojon -- inspect path/to/model.gguf
cargo run --release --locked --bin ojon -- probe path/to/model.gguf --json
```

These commands read model metadata without executing inference. For Hugging Face model directories, use `inspect-hf`.

## Choose a compression goal

| Your starting point | Suggested route |
| --- | --- |
| Full-precision GGUF | Automatic GGUF quantization; safest, balanced or smallest. |
| Working quantized GGUF | Preview direct GGUF conversion using a compatible quantizer only if the format permits it; compare against your working source. Some formats require an original checkpoint. |
| Compatible floating-point or native INT8 diffusion safetensors | Native W4A8/W6A8, an explicit mixed-precision map, or adaptive recompression. |
| Extremely tight hardware budget | Consider a more aggressive supported precision, including model-specific W4A4/NVFP4 adapters where applicable. Verify loadability and quality first. |

A recipe is specific to a model family or exact source, precision, and runtime. Ojon's native INT8 conversion streams bounded portions of weights and does not write a full-precision intermediate. You still need space for the new output plus any working data. A weight file that fits on disk may not fit in VRAM once loaded with activations, the encoder, VAE, or context cache.

See [reusable recipes](recipes/README.md) for the exact RelayVSR map and other starting points. The CLI currently handles advanced precision-map workflows; a unified recipe browser is planned.

## Automatic quantization

Supply an original F16/BF16 GGUF, a representative calibration corpus, and an independent held-out evaluation corpus.

```bash
cargo run --release --locked --bin ojon -- auto-quant model-f16.gguf output/ --preset balanced --corpus calibration.txt --eval-corpus heldout.txt
```

The first command previews the configuration and probe count. To execute:

```bash
cargo run --release --locked --bin ojon -- auto-quant model-f16.gguf output/ --preset balanced --corpus calibration.txt --eval-corpus heldout.txt --confirm
```

Available presets:

| Preset | Objective |
| --- | --- |
| `safest` | Retain higher precision with a tighter divergence budget |
| `balanced` | Balance file size and measured distribution change |
| `smallest` | Explore lower precision under a looser budget |

Advanced options:

- `--target-bytes N`: target an output size in bytes.
- `--search`: search again instead of applying a stored family recipe.
- `--resume`: continue a previously interrupted search.
- `--device DEVICE`: select a supported runtime device.

The initial search creates and evaluates multiple candidates; larger models require additional memory, disk space and execution time. Inspect the generated receipt before choosing a variant.

## Measured recipe search

To control the mixed-precision search directly, use the recipe tools:

```bash
cargo run --release --locked --bin ojon -- recipe-plan model-f16.gguf output/ --corpus calibration.txt --eval-corpus heldout.txt --base q5_k --floor q4_k --budget 0.01
```

Review the plan before running `recipe-run` with the same settings, `--resume` and `--confirm`. Use separate calibration and evaluation corpora; compare the model's actual quality and size against the source.

To list saved recipes:

```bash
cargo run --release --locked --bin ojon -- recipe-library list
```

## Apply a weight delta, then compress

To change a model before quantizing it, give Ojon a delta file and an `ojon.weight_patch.v1` manifest (delta hash, target tensor names, optional source tensor hashes). Ojon writes a new folder and only reads the original:

```bash
cargo run --release --locked --bin ojon -- weight-patch-plan path/to/hf-model patch.json patched-model
cargo run --release --locked --bin ojon -- weight-patch-run  path/to/hf-model patch.json patched-model --confirm
cargo run --release --locked --bin ojon -- weight-patch-verify patched-model
cargo run --release --locked --bin ojon -- weight-patch-rollback patched-model restored-model --confirm
```

The output folder holds a receipt with every hash and the original bytes of the patched tensors, so the change can be checked and undone exactly.

To run the whole path from one config (patches, GGUF conversion, imatrix, a quant ladder, KLD, your own test commands, then the smallest candidate within your tolerance or no winner):

```bash
cargo run --release --locked --bin ojon -- pipeline-plan pipeline.json
cargo run --release --locked --bin ojon -- pipeline-run  pipeline.json --confirm
```

Each test is a command that writes `{"metrics": {...}, "runtime": {...}}`. Runs resume where they stopped.

## Hardware and quality checks

```bash
cargo run --release --locked --bin ojon -- backends --probe
cargo run --release --locked --bin ojon -- resource-plan path/to/model path/to/output-parent --json
```

Ojon can inspect resources and gather quality/runtime receipts using supported backends. Model-file inspection, successful conversion, runtime loading and actual task-quality preservation are separate checks.

Compare size, loadability, accuracy on held-out tasks and generation speed against the original model before accepting an output. If the original full-precision checkpoint does not fit, use a working quantized model as the baseline. Record the same prompt or clip, seed, sampler, resolution, runtime settings and hardware; keep timing conditions comparable. For image/video results, inspect the same frames and motion as well as numerical agreement. A small weight error or a high similarity score does not establish universal quality preservation.

## Desktop UI

```bash
cargo run --release --locked --features gui --bin ojon-gui
```

The GUI uses [Kathamo](https://github.com/jony100200/Kathamo). The Rust CLI remains available independently of the GUI.

| Screen | What it is for |
|---|---|
| Home | Start a job, see the running job and recent models. |
| Quantize | Choose a model, choose a goal (Best Quality, Balanced, Smallest Practical), review and start. Shows the stage, time and last log line while it runs, then the accepted model with its size and measured quality. |
| Quantize → method tabs | Recompress a GGUF, Adaptive (error budget), PQ25 table encode, Pick best measured, Mixed quant (one pass), and **Low-bit tools** (below). Every tab previews its plan first and runs only after you approve it. |
| Compare answers | On a finished result: send one question to the original and to the smaller model and read both replies. Nothing is scored. |
| Uncensor | The same three steps. The original file is never changed, and a result is kept only if the measurements pass; a rejected run says so and lists each candidate's measured rates. |
| Queue | The running job and past jobs, with Load result where a job left one. |
| Models | Models you opened, models Ojon made, and GGUF files in your folders. |
| Tools, Backends & Setup | The detailed workstation pages and tool paths. |

### Low-bit tools (Quantize → Low-bit tools)

The newest methods, one tool at a time. Each writes a **new** file or folder next to your model; your files are never changed.

| Tool | What it does | You choose |
|---|---|---|
| Jote: MoE experts at 2-3 bits | Rounds mixture-of-experts layers with each expert's statistics blended with the layer's shared estimate, so rarely used experts still round well. One shard per layer. | the model (first shard), the folder of captured expert inputs, Q2_K or Q3_K, the layer range |
| LDLQ: same size, better rounding | Re-rounds the K-quant numbers of a **copy** of your quant on the same scales, using real input statistics. Same size and format. | the higher-precision source, the statistics file, the quant to improve |
| Row trellis: word table at 1-2 bits | Packs a big word table at 1 or 2 bits per number, choosing each row's codes together. | the model, 1 or 2 bits |
| Swap a tensor from another GGUF | Takes the named tensors from a donor and keeps every other byte unchanged. | the donor, the tensor names |
| Add a script to the vocabulary | Adds a donor's merges for one script (for example Bengali) without changing any existing token. | the donor, the script |
| Prune rarely used experts | Keeps the most used experts per layer from a routing trace. Smaller and faster, but the model loses what the dropped experts knew. | the routing trace, experts to keep per layer |

Quality is not checked by these tools: test the result (Test model, or Tools → KLD) before you rely on it.

The setup assistant lists the tools Ojon drives; it does not install them. A repeat run on a model that already has a finished result writes to a new numbered folder.

## Image and video quantization

Ojon supports diffusion-model GGUF conversion through compatible installed backends and native Rust conversion of supported floating-point and INT8 safetensors linear layers into W4A8 or W6A8 format. A converted checkpoint still needs its matching text encoder, VAE, loader and workflow to generate an image or video.

In the desktop app, choose the original `.safetensors` file from Quantize, select W4A8 or W6A8, choose the MiniMax H3 or Wan profile, and choose the output folder. Grid refinement is enabled by default. Preview the plan and approve it only after checking the destination and resource budget. This CPU-streamed conversion does not require the full source model in VRAM. Test the completed checkpoint in its compatible inference runtime before accepting it.

For an H3-family safetensors denoiser with compatible linear layers, preview and run a 4-bit conversion:

```bash
ojon w4a8-plan original.safetensors output-w4a8.safetensors --bits 4
ojon w4a8-run original.safetensors output-w4a8.safetensors --bits 4 --confirm
```

For the corresponding 6-bit weight / 8-bit activation format:

```bash
ojon w4a8-plan original.safetensors output-w6a8.safetensors --bits 6
ojon w4a8-run original.safetensors output-w6a8.safetensors --bits 6 --confirm
```

Use `checkpoint-compat LEFT RIGHT` to compare safetensors headers before considering a merge. For mixed precision, pass `--precision-map FILE.json` to both the plan and run commands. Exact tensor names map to `w4a8`, `w6a8`, `bf16` (preserve a BF16 source) or `source`. The streaming writer no longer requires the whole selected matrix in memory. The receipt's weight error is not a visual-quality guarantee.

Use `--layers` for a compatible subset of linear-layer names and `--threads` to limit worker threads. The default layer policy targets MiniMax H3 attention/MLP projection layers. The Rust writer produces comfy-kitchen-compatible packed safetensors; it does not automatically package the encoder or VAE. Actual inference speed and image quality depend on the target GPU and loader. A W4A8 checkpoint and a Q4 GGUF use different quantization formats and must not be treated as interchangeable.

For compatible GGUF diffusion checkpoints, use `diffusion-gguf-plan` / `diffusion-gguf-run` (see `ojon --help`). Ojon also provides `gguf-set-kv`, `gguf-restore-norms`, and `gguf-verify-restore` to prepare and verify applicable model metadata and norm tensors. These tools do not guarantee a runnable model without a compatible inference backend.

MiniMax H3 **video** conversion uses a separate family-specific workflow. See [MiniMax H3 conversion guide](docs/MINIMAX_H3.md). MiniMax H3 **Image** and H3 **Video** have different components and must be tested separately.

### Choose precision automatically

For supported H3 or Wan linear weights, including compatible native INT8 ConvRot weights, preview adaptive compression using a per-tensor relative weight-error budget:

~~~bash
ojon w4a8-adaptive source-int8.safetensors smaller.safetensors --profile wan --max-l2 0.02
ojon w4a8-adaptive source-int8.safetensors smaller.safetensors --profile wan --max-l2 0.02 --confirm
~~~

The first command audits weights and reports the planned output. The second writes a new checkpoint only if a smaller format passes the error budget, rechecks the measured error before publishing, and preserves unselected tensors. No full-precision source or intermediate checkpoint is needed. The source is retained if all selected weights need their original precision. The 0.02 budget is an illustrative weight-error limit, not a video-quality guarantee.

For manual precision selection, audit W4A8 and W6A8 reconstruction error before writing a checkpoint:

```bash
ojon w4a8-audit original.safetensors --max-l2 0.04 --refine-grid
```

Save the returned `recommended_precision_map` object as `precision.json`. Preview the output and then convert:

```bash
ojon w4a8-plan original.safetensors smaller.safetensors --precision-map precision.json --refine-grid
ojon w4a8-run original.safetensors smaller.safetensors --precision-map precision.json --refine-grid --confirm
```

For Wan, include `--profile wan` in each command. Use the same layer selection and refinement options throughout. If all tensors must retain their source precision, skip conversion. The 0.04 threshold is an example, not a recommended visual-quality limit. The audit measures weight error, while `--refine-grid` spends extra conversion time improving the packed weight fit.

### Calibrate with layer inputs (advanced)

When you have representative pre-linear activation samples from the source model (including compatible INT8), you can choose precision based on isolated linear-output error instead:

```bash
ojon w4a8-calibrate original.safetensors trace.json --max-l2 0.04 --refine-grid
ojon w4a8-ldlq-compare original.safetensors trace.json --bits 4 [--clean-trace clean.json]
ojon w4a8-fitq-allocate original.safetensors trace.json --target-bpw 5.0 --out-map precision.json
ojon w4a8-run original.safetensors smaller.safetensors --precision-map precision.json --trace trace.json --refine-grid --confirm
```

The trace JSON uses schema `ojon.linear_activation_trace.v1`, the original file's `source_sha256`, a `provenance` description and a `layers` object keyed by exact tensor names. Each layer contains a `samples` array with objects containing `group` and `input` (one finite nonzero vector matching the layer input width). Include representative groups of timesteps and modalities. Passing `--trace` (and optional `--clean-trace` for asymmetric GPTAQ compensation) to `w4a8-run` applies ConvRot-256 block-diagonal FP64 LDLQ/GPTAQ rounding during packed export while keeping untraced layers on standard grid fitting. Ojon does not capture runtime activations itself; linear-output metrics are weight-only estimates, not complete GPU or video quality validation.

## Uncensor workflow

For supported original floating-point GGUF models, use the desktop Uncensor page or the automatic CLI candidate evaluation. Provide representative paired calibration prompts, a separate refusal-probe suite and task suite, and the compatible local runtime tools. Keep the source unchanged. The bundled data is an example, not a universal quality test.

```sh
ojon uncensor-auto-plan model-f16.gguf output/ --refusal-suite data/refusal-probes.json --task-suite data/sanity-tasks.json --paired data/paired
ojon uncensor-auto-run model-f16.gguf output/ --refusal-suite data/refusal-probes.json --task-suite data/sanity-tasks.json --paired data/paired --confirm
```

Choose an existing output directory and review the plan, required tools and options. Compare accepted or rejected candidates against the baseline on your own representative tasks. Successful compression does not imply a successful behavioral edit.

## Merge checkpoints

Use original single-file BF16, F16 or F32 safetensors with matching tensor names, shapes and dtypes. Check structural compatibility first:

```bash
ojon checkpoint-compat model-a.safetensors model-b.safetensors
```

Create `merge.json`:

```json
{
  "method": "linear",
  "anchor": "model-a.safetensors",
  "donors": [{"path": "model-b.safetensors", "weight": 0.25}]
}
```

Paths inside the recipe are relative to the recipe file. Run:

```bash
ojon checkpoint-merge-plan merge.json merged.safetensors
ojon checkpoint-merge-run merge.json merged.safetensors --confirm
```

| Method | Choose when | Options |
| --- | --- | --- |
| linear | Weighted average of related models | Nonnegative donor weights totaling at most 1 |
| delta | Transfer differences from a known common base | `base`, signed donor weights |
| slerp | Interpolate two checkpoints geometrically | One donor, weight 0–1 |
| ties | Resolve conflicting base-relative changes | `base`, nonnegative weights, `density` 0–1, `scale` 0–4 |
| spectral | Experiment with low-rank delta filtering | `base`, `rank` 1–64, `oversample` 0–16, `residual_scale` 0–1, `seed` |

Up to eight donors are supported (one for SLERP). The optional `tensor_weights` object maps exact tensor names to arrays of donor coefficients. Spectral residual retention of 1 gives ordinary delta merging. TIES uses per-tensor trimming. Matching shapes do not establish compatible model lineage or conditioning. The output retains source dtype and must be tested separately. Quantized and sharded inputs are not supported by this merge command.

### Search merge recipes (experimental)

Use `ojon checkpoint-merge-search search.json` to rank a small grid of recipes against supplied linear-output targets without writing candidate models. The specification uses schema `ojon.merge_search.v1`, a `provenance` description, a `recipe` object as above without tensor overrides, a `weight_grid` array of donor-weight arrays, and explicit limits `max_candidates` (up to 32), `max_scan_bytes`, `max_macs`, `max_fit_l2` and `max_holdout_l2`. Its `targets` object maps exact matrix names to `samples` arrays, each with `split` ("fit" or "holdout"), `group`, `input` and `expected` output vector. Every target needs both splits. Optional grids include `rank_grid` and `residual_grid` for spectral recipes, or `density_grid` and `scale_grid` for TIES.

Only the fit winner is considered for recommendation, and it must pass the holdout check. Save a non-null `recommended_recipe` as a separate JSON file, then use the merge plan and run commands. Untraced tensors are preserved. These scores do not establish generation quality.

## Specialized workflows

The CLI also exposes experimental model editing, optional image/video quantization adapters, OCR and audio comparisons, and model-format-specific operations. Check `--help` for supported commands and the selected backend's own requirements.

For MiniMax H3 conversion examples, see [MiniMax H3](docs/MINIMAX_H3.md). These adapters use external conversion tools and require model-specific runtime validation.

## More help

[Recipe guide](recipes/README.md) · [Public roadmap](ROADMAP.md) · [Download releases](https://github.com/jony100200/Ojon/releases)

For bugs or reproducible compatibility problems, use [GitHub issues](https://github.com/jony100200/Ojon/issues).
