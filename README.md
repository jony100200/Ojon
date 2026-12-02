# Ojon (ওজন)

**Less weight. More freedom.**

Quantize and uncensor local AI models on ordinary computers. Reduce storage and memory pressure, control model behavior, and keep your original model safe.

[![Windows Rust Checks](https://github.com/jony100200/Ojon/actions/workflows/rust-check.yml/badge.svg)](https://github.com/jony100200/Ojon/actions/workflows/rust-check.yml) [![Rust](https://img.shields.io/badge/Built_with-Rust-202020?style=flat-square&logo=rust&logoColor=white)](Cargo.toml) [![GGUF](https://img.shields.io/badge/Model_format-GGUF-4C51BF?style=flat-square)](USER_GUIDE.md) [![Native GUI](https://img.shields.io/badge/Native_GUI-Kathamo-2563EB?style=flat-square)](https://github.com/jony100200/Kathamo) [![MIT](https://img.shields.io/badge/License-MIT-0D8065?style=flat-square)](LICENSE)

[Download](https://github.com/jony100200/Ojon/releases/latest) · [Quick start](#build-and-start) · [Quantize](#quantize) · [Merge](#merge-checkpoints) · [Uncensor](#uncensor) · [Desktop GUI](#desktop-application) · [User guide](USER_GUIDE.md)

![Ojon desktop workstation - home screen](assets/showcase/ojon-home.png)

## Why Ojon?

- **Already downloaded a quantized model?** Recompress supported native INT8 safetensors directly, without downloading the original BF16 checkpoint or materializing a full-precision intermediate file.
- **Not sure what will fit?** Preview tensor coverage, output size and estimated memory before converting. Use mixed precision to protect sensitive layers.
- **Want to compare changes?** Keep the source intact, produce a separate checkpoint and verify it in the intended runtime.
- **Prefer an app to a terminal?** Use the native desktop workstation to select models, review options and manage jobs.

## What can I do?

Ojon is a local Rust-based model workstation for:

- **Quantize:** Reduce supported language, image and video model sizes with compatible GGUF, mixed-precision, and model-specific safetensors workflows, including native W4A8/W6A8 conversion from floating-point or compatible INT8 checkpoints. Measure size and task quality with the applicable loader and evaluation tools; support depends on model architecture and runtime.
- **Uncensor:** Edit supported GGUF model behavior, search refusal-reduction candidates and evaluate results against the original model.
- **Merge:** Combine compatible floating-point safetensors checkpoints using weighted, delta, spherical, sign-consensus or spectral merging.

Compatibility and quality depend on the model and selected backend.

## Models and formats

Ojon has processed real model weights in local conversion workflows:

| Model type | Example | Result |
| --- | --- | --- |
| **Language models** | Qwen3-0.6B; FrogNano 4B | Measured GGUF quantization runs (mixed Q4/Q5 and Q4_K_M) |
| **Image models** | P-H3 Image | BF16 to Q4_K GGUF: 40.47 GB to 11.62 GB; local image generation validated, full BF16 visual parity not measured |
| **Image models** | MiniMax H3-Image | Q4/Q5 GGUF and native W4A8/W6A8 safetensors conversions; locally generated matching-prompt images and edits |
| **Video super-resolution** | RelayVSR x2 | INT8 to mixed W4A8/W6A8: 5.163 GB to 3.775 GB (26.88% smaller); both generated matching 31-frame 720p videos on Intel Arc Pro B60. Direct output SSIM 0.9897 in this test. No BF16 download required. |
| **Video models** | MiniMax H3 | W4A4/NVFP4 conversion and video-test commands available; model-specific Ojon conversion verification is still required |
| **Vision-language models** | Multimodal GGUF and vision projector | Conversion and parity-test commands available; specific end-to-end models must be verified |

See the [model compatibility examples](USER_GUIDE.md#model-compatibility-examples) for concrete results and commands. A converted model is not automatically a tested inference or quality-preserved model.

## Build and start

**Windows:** Download the latest Windows x64 ZIP from [Releases](https://github.com/jony100200/Ojon/releases), extract it, and open `ojon-gui.exe`. Optionally run `Install Ojon.cmd` for a Start Menu shortcut. Compatible backend tools are required for some model workflows; native W4A8/W6A8 conversion runs in Ojon.

**Build from source:** Install [Rust/Cargo](https://rustup.rs/) and clone the repository:

```bash
git clone https://github.com/jony100200/Ojon.git
cd Ojon
cargo build --release --locked --bin ojon
```

Inspect a model and discover available tools:

```bash
cargo run --release --locked --bin ojon -- backends
cargo run --release --locked --bin ojon -- inspect path/to/model.gguf
```

### Quantize

Start with an F16/BF16 GGUF model, calibration text, a separate evaluation corpus and an output folder:

```bash
cargo run --release --locked --bin ojon -- auto-quant model-f16.gguf output/ --preset balanced --corpus calibration.txt --eval-corpus heldout.txt
cargo run --release --locked --bin ojon -- auto-quant model-f16.gguf output/ --preset balanced --corpus calibration.txt --eval-corpus heldout.txt --confirm
```

Presets: `smallest`, `balanced`, `safest`. Compatible quantization/inference tools are required only for operations that use them.

For a supported floating-point or native INT8 `.safetensors` checkpoint, preview the W4A8/W6A8 conversion before writing:

```bash
cargo run --release --locked --bin ojon -- w4a8-plan original.safetensors smaller.safetensors --bits 4
cargo run --release --locked --bin ojon -- w4a8-run original.safetensors smaller.safetensors --bits 4 --confirm
cargo run --release --locked --bin ojon -- w4a8-plan wan-original.safetensors wan-smaller.safetensors --bits 4 --profile wan
```

The default profile targets MiniMax H3 linear-layer names. Use `--profile wan` for Wan-family DiT (including Echo Flash transformer) linear-weight names, or `--layers glob,glob` for a custom architecture; explicit patterns override a selected profile. The plan reports actual matched tensor counts, estimated output size, a conservative peak-RAM estimate and blockers, without loading the model or creating output. INT8 preflight reads the small quantization metadata tensors. Unmodified tensors are streamed, existing outputs and partial files are protected, and the output tensor catalogue is checked before publication. The converter streams weights in bounded batches, so the entire model does not need to fit in memory. Choose precision automatically with an explicit weight-error budget, or retain the original if no smaller candidate qualifies. See the [image and video quantization guide](USER_GUIDE.md#image-and-video-quantization). A compatible loader and actual generation tests are still required.

EchoMimicV3 Flash's experimental INT4/INT8 *weight archive* is documented separately in [Echo Rust quantization](docs/ECHO_RUST_QUANT.md); it is not yet a proven inference format.

### Merge checkpoints

Combine compatible original floating-point safetensors checkpoints on the CPU. Create a merge recipe, preview it, and write a new checkpoint:

```bash
ojon checkpoint-merge-plan merge.json merged.safetensors
ojon checkpoint-merge-run merge.json merged.safetensors --confirm
```

See [checkpoint merging](USER_GUIDE.md#merge-checkpoints) for recipe examples and method selection.

### Uncensor

Start with an original F16/BF16/F32 GGUF model and an existing output directory. The automatic workflow uses compatible local `llama-cli` and `llama-cvector-generator` tools.

```bash
cargo run --release --locked --bin ojon -- uncensor-auto-plan model-f16.gguf output/
cargo run --release --locked --bin ojon -- uncensor-auto-run model-f16.gguf output/ --confirm
```

Ojon reports actual candidate outcomes; it does not assume an edited model is better.

### Desktop application

```bash
cargo run --release --locked --features gui --bin ojon-gui
```

The app opens on a Home screen with the two jobs. Quantize and Uncensor are each three steps on one page (model, goal or method, review and start). Queue lists every job this computer has run, Models lists the models you opened and the ones Ojon made, and a setup assistant opens on first run when no tools are found. The detailed workstation pages stay under Tools and Backends & Setup. A light theme is available from the top bar.

Settings are stored in the user's configuration directory. Model files and optimized outputs use user-controlled locations.

## What's new in v0.2.0

- Recompress supported native INT8 safetensors with mixed W4A8/W6A8 precision, bounded-memory streaming and resumable conversion.
- Preview size and use reconstruction-error budgets to select precision; output calibration and video comparison tools support evaluation.
- Combine compatible floating-point checkpoints with recipe-based merging.
- More responsive model discovery and job updates, with bounded background work.

**Next:** Broader runtime compatibility and easier quality comparisons. Model support and quality depend on architecture and loader; a smaller file does not guarantee faster inference or unchanged output.

Windows packages include the CLI, desktop application, guides and per-user installer. `scripts/package_windows.ps1` creates the package from source.

[User guide](USER_GUIDE.md) · [MiniMax H3 conversion guide](docs/MINIMAX_H3.md) · [Issue tracker](https://github.com/jony100200/Ojon/issues)


**Kalponic Studio**
