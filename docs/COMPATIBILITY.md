# Compatibility

| Area | Supported | Notes |
|---|---|---|
| Release download | Windows 10/11 x64 | ZIP with the desktop app and the `ojon` command-line tool. Not code-signed yet. |
| Build from source | Windows, Linux | Rust stable (`cargo build --release`). CI checks Windows. |
| GPU workers (optional) | NVIDIA CUDA, Intel (SYCL) | Separately built workers for PQ25 encoding; everything else runs on the CPU. |
| GGUF output types | Q2_K–Q6_K, Q8_0, IQ types (through llama-quantize), mixed per-tensor recipes | LDLQ and pooled-expert rounding write the standard Q2_K–Q6_K layouts. |
| Where GGUF outputs run | llama.cpp and apps built on it (e.g. LM Studio), Twarok | Standard K-quant files run anywhere llama.cpp runs. PQ25/PLE files need Twarok. |
| safetensors | W4A8 / W6A8 INT8 recompression, floating-point merges | Diffusion and video checkpoints listed in the README; verify each model in its runtime. |
| Model families | Language (dense and mixture-of-experts), image, video, vision-language | Each family is measured before we list it; see "Models and formats" in the README. |

New in 0.4.0: LDLQ rounding (`ojon_ldlq`), pooled expert statistics (`ojon_pooled_experts`) and expert pruning
(`ojon_expert_prune`) are command-line tools for GGUF language models; the desktop app gains them in a later update.
