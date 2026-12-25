<div align="center">

<img src="assets/branding/ojon-banner.png" alt="Ojon — Less weight. More freedom." width="100%" />

# Ojon · ওজন

**Less weight. More freedom.**

Local AI model compression, quantization and uncensoring by Kalponic Studio.

[![Release](https://img.shields.io/github/v/release/jony100200/Ojon?style=flat-square)](https://github.com/jony100200/Ojon/releases)
[![Windows checks](https://github.com/jony100200/Ojon/actions/workflows/rust-check.yml/badge.svg)](https://github.com/jony100200/Ojon/actions/workflows/rust-check.yml)
[![Rust](https://img.shields.io/badge/Built_with-Rust-202020?style=flat-square&logo=rust)](Cargo.toml)
[![Stars](https://img.shields.io/github/stars/jony100200/Ojon?style=flat-square)](https://github.com/jony100200/Ojon/stargazers)

[**Download**](https://github.com/jony100200/Ojon/releases/latest) · [**Get started**](#get-started) · [**Recipes**](recipes/README.md) · [**User guide**](USER_GUIDE.md) · [**Roadmap**](ROADMAP.md)

</div>

## Application preview

![Ojon desktop workstation - home screen](assets/showcase/ojon-home.png)

## Why use Ojon?

**Run more AI on the computer you already own.** Large AI models can demand more storage, RAM and VRAM than an ordinary computer has. A smaller compatible model may save you the cost of a new graphics card or SSD, while keeping the quality you need.

| Your problem | How Ojon helps |
| --- | --- |
| The original model is too big | Quantize supported full-precision models into smaller formats for compatible runtimes. |
| Already downloaded a quantized model? | Recompress supported existing quantized weights directly. No original BF16 download or full-precision intermediate checkpoint is needed for the native INT8 route. |
| Not sure what will fit? | Preview output size, tensor coverage and estimated conversion memory before starting. |
| Need even more compression? | Choose a more aggressive compatible format or precision goal; measure the trade-off rather than guessing. |
| Want to compare the results? | Keep your original model intact and compare a smaller candidate against the model you already use, or against full precision when it fits. |
| Prefer a graphical app, terminal or agent? | Use the desktop workstation or the CLI. Agents can use machine-readable plans and receipts, with explicit approval before conversion. |

Smaller files do not automatically mean lower runtime VRAM, faster generation or unchanged quality. Model architecture, loader, hardware and task all matter.

## New in v0.3.0

- Explicit selective GGUF recompression of eligible expert and per-layer embedding tensors, with byte-exact preservation of unselected weights.
- Native Rust BF16 embedding-to-INT8 conversion for compatible ComfyUI encoder checkpoints.
- PQ25 PLE reference encoding and verified GGUF assembly, with optional separately built CUDA/Intel workers.
- Expanded measured recipe selection and balanced quality, memory, size and speed gates.

Trellis and conditional-memory reference codecs are experimental library components, not production model formats. Optional GPU workers, model-specific runtimes and full task-quality validation remain separate requirements.

## What Ojon can do

| Capability |  Benefits |
| --- | --- |
| **Quantize** | Reduce supported language, image and video model weights. |
| **Recompress** | Make a compatible existing INT8 safetensors checkpoint smaller without starting from BF16. |
| **Choose precision** | Balance size and error using W4A8/W6A8, per-tensor maps or supported GGUF recipes. |
| **Inspect and compare** | Check model structure, preview conversion, measure results using compatible backends. |
| **Edit weights** | Apply supported weight patches to a separate checkpoint, with verification and rollback. |
| **Uncensor** | Evaluate behavior changes in supported GGUF editing workflows against the original. |
| **Merge** | Combine compatible floating-point safetensors checkpoints using a reusable merge recipe. |
| **Resume and organize** | Resume supported interrupted jobs; find models and review job history in the desktop app. |

## Choose the size that works for you

| Goal | Start with |
| --- | --- |
| Preserve more detail | W6A8 or the GGUF safest preset. |
| Balance size and quality | A measured mixed-precision map or the GGUF balanced preset. |
| Fit tighter hardware limits | W4A8 or a compatible lower-bit GGUF configuration; compare results before accepting. |
| Explore even smaller formats | Model-specific W4A4/NVFP4 adapters where supported; these require the appropriate converter and runtime validation. |

These are choices, not universal presets across all architectures. The desktop currently exposes fixed W4A8/W6A8 diffusion conversion; advanced mixed precision and reusable maps are available through the CLI. See the [recipe guide](recipes/README.md).

## Models and formats

| Model type | Example | Measured result or current support |
| --- | --- | --- |
| Language | Qwen3-0.6B | F16 GGUF 1.51 GB → mixed GGUF 503 MB. |
| Language | FrogNano 4B | Q4_K_M GGUF 2.78 GB; local inference tested. |
| Image | P-H3 Image | BF16 40.47 GB → Q4_K GGUF 11.62 GB; local generation and editing tested. |
| Image | MiniMax H3-Image | BF16 40.23 GB → Q4 GGUF 11.87 GB, W4A8 12.55 GB or W6A8 17.37 GB; local generation tested. |
| Video enhancement | RelayVSR x2 | Existing INT8 5.163 GB → mixed W4A8/W6A8 3.775 GB; both ran on Intel Arc Pro B60. |
| Video | MiniMax H3 | Model-specific W4A4/NVFP4 conversion adapters; Ojon-produced video weights need separate qualification. |
| Vision-language | GGUF with vision projector | Conversion and comparison commands; verify each model and projector in its runtime. |

### Real result: make an existing quant smaller

| | Original RelayVSR | Ojon mixed |
| --- | ---: | ---: |
| Checkpoint size | 5.163 GB | **3.775 GB** |
| Storage saving | — | **26.88%** |
| Full-precision download | — | Not required |
| Tested output | 31 frames, 720p | 31 frames, 720p |

The two AI outputs had SSIM agreement of 0.9897 in this short matched test. This is evidence for the tested checkpoint, not a guarantee for every model or video. [Reproduce the conversion](recipes/README.md#relayvsr-x2--balanced-mixed-precision).

See [measured examples and limitations](USER_GUIDE.md#model-compatibility-examples) for additional details.

## Get started

1. [Download the Windows x64 ZIP](https://github.com/jony100200/Ojon/releases/latest) and extract it.
2. Open `ojon-gui.exe`, or use `Install Ojon.cmd` for a Start Menu shortcut.
3. Choose a model and compression goal, preview the plan, then start. Keep the original and test the new checkpoint in your normal inference application.

Native W4A8/W6A8 conversion runs in Ojon; some other operations require compatible installed backends. Ojon does not bundle model weights or automatically install external tools.

### Use Ojon from a terminal or agent

```sh
ojon backends
ojon probe model.safetensors --json
ojon w4a8-plan model.safetensors smaller.safetensors --profile wan --bits 4
```

Use the matching run command and `--confirm` only after reviewing the plan. See the [user guide](USER_GUIDE.md) for exact commands, profiles and requirements.

Platforms, output types and where the files run: [Compatibility](docs/COMPATIBILITY.md). Changes: [CHANGELOG](CHANGELOG.md). Security: [SECURITY](SECURITY.md).

Build from source:

```sh
git clone https://github.com/jony100200/Ojon.git
cd Ojon
cargo build --release --locked --features gui --bins
```

## Recipes

| Start with | Purpose |
| --- | --- |
| [RelayVSR mixed W4A8/W6A8](recipes/README.md#relayvsr-x2--balanced-mixed-precision) | Reproduce the measured 26.88% storage reduction from the exact INT8 source. |
| [GGUF quality goals](USER_GUIDE.md#automatic-quantization) | Select safest, balanced or smallest; reuse measured family recipes. |
| [Image/video W4A8 and W6A8](USER_GUIDE.md#image-and-video-quantization) | Choose a compatible native weight format. |
| [Adaptive direct recompression](USER_GUIDE.md#choose-precision-automatically) | Select precision against an explicit weight-error budget. |
| [Merge checkpoints](USER_GUIDE.md#merge-checkpoints) | Save and apply a compatible floating-point merge recipe. |
| [Uncensor workflow](USER_GUIDE.md#uncensor-workflow) | Compare candidate model behavior and retain a qualifying result. |

A recipe records choices for a compatible model. It is not a model download. The RelayVSR map is ready to use through the CLI; a unified desktop recipe browser is a future improvement.

## What's next?

See the [public roadmap](ROADMAP.md) for available features, upcoming usability improvements and future directions. The [user guide](USER_GUIDE.md) contains detailed commands; [Releases](https://github.com/jony100200/Ojon/releases) contains packaged updates.

## Support Ojon

If Ojon saves you storage, time or hardware costs, [star the repository](https://github.com/jony100200/Ojon) and share your results. Report reproducible problems and suggest useful recipes in [GitHub Issues](https://github.com/jony100200/Ojon/issues).

**Kalponic Studio**
