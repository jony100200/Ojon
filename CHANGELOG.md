# Changelog

All notable changes to Ojon. Dates are release dates; sizes and scores in examples are measured on our own machines.

## Unreleased (0.4.0)
### New
- **LDLQ rounding for standard K-quants** (`ojon_ldlq`): re-rounds Q2_K–Q6_K tensors on the scales llama-quantize chose,
  using error feedback from real input statistics. Same file size, standard GGUF, no new kernel. Works on dense and
  mixture-of-experts models from F32, F16, BF16 or Q6_K sources.
- **Pooled expert statistics** (`ojon_pooled_experts`): for mixture-of-experts layers with many experts, each expert's
  statistics are blended with the layer's shared estimate, with full-width error feedback. Q2_K and Q3_K.
- **Expert pruning** (`ojon_expert_prune`): keeps the most-used experts per layer from a routing trace.
- Shared reader for input-statistics files.
- **Statistics from a raw MoE capture** (`ojon_grams_from_capture`): turns per-layer records of expert inputs, chosen
  experts and routing weights into input statistics for `ojon_ldlq`, plus per-expert routing counts
  (`ojon.routing_counts.v1`) for allocating bits by use.
- **Vocabulary extension for one script** (`ojon_vocab_extend`): adds a donor model's merge chain for a script
  (for example Bengali) to a byte-level BPE GGUF without changing any existing token id; new embedding and output
  rows start as the mean of the pieces they replace.
- **Swap a tensor from another GGUF** (`ojon gguf-swap-tensor`): takes one tensor's type, shape and payload from a
  donor file, streamed from disk, and keeps everything else byte for byte. Useful for trying another embedding table.
- `ojon_ldlq` reads Q8_0 sources.
- **Row-trellis word tables** (`ojon_table_pack`): packs an embedding or PLE table at 1 or 2 bits per number with a
  row trellis (codes for a whole row chosen together); reads Q8_0 tables; integrated with the pooled-expert and LDLQ tools.
- `ojon_ldlq` reads NVFP4 tensors (64-value blocks with four UE4M3 scales).
- Uncensor: control-vector edits pick each block's writer tensors from tensor metadata (attention output, linear-attention
  output, shared and routed expert down projections), so hybrid attention models are edited where the direction is written.
- **Desktop: Low-bit tools tab** (Quantize → Low-bit tools): Jote pooled experts, LDLQ re-round (on a copy),
  row-trellis word tables, tensor swap, vocabulary extension and expert pruning, each with the usual plan → approve →
  run flow, live log and an honest "quality not tested" result. The Windows package now ships these tools.
- **Desktop: choice rows wrap** instead of hiding options that do not fit.
- **Desktop: Kathamo updated** to the current framework (Performance and Visual Motion updates, buttons sized to their labels); Tools and Backends & Setup cards no longer spill text or buttons outside their frames; a test now draws every main screen.
- **LLM evaluation turns thinking off on newer chat templates** (`enable_thinking=false` alongside `/no_think`), so
  Qwen3.5-class models answer instead of thinking until the token limit.
- **Clamped-E8 lattice and WHT-32 codecs** (`ojon_backend::quant::lattice_codec`): orthonormal 32-wide
  Walsh-Hadamard transform, lossless 32-bit rANS coding, and clamped 8D `E8` coset-parity quantization
  (`{-3..=+3}` coordinates for direct 3-bit bit-planar GPU execution), verified by round-trip unit tests.
- **Squeeze a model too large to keep** (`ojon_stream`): plans from a hub model or a local GGUF, works one source
  file at a time (download, use, delete), writes an unpacked trial file to test early, and packs the finished model.
  Ships the shared-picture codebook encoder: 8 weights are rounded together against the layer's input statistics
  onto the standard IQ1_S / IQ2_XXS / IQ2_S grids, so files stay standard GGUF with exact decode.
- **Codebook rounding that carries its error** (`codebook::encode_carried`): IQ1_S / IQ2_XXS / IQ2_S rounding that knows
  how a layer's inputs move together (H = U·D·Uᵀ). The error of each eight weights is carried into the weights after
  them, so the layer's output error is what gets lowered. On inputs that move together (tests) the output error
  falls from 0.054 to 0.024 (IQ2_S), 0.109 to 0.033 (IQ2_XXS) and 0.164 to 0.078 (IQ1_S). With independent inputs it
  gives the same bytes as the plain encoder. Rows are now chosen at the unit as stored (f16).
- **Mixed quant is honest about results**: a build that was not quality-tested is not marked accepted, a missing
  output file is an error, and a warning appears when free disk space cannot be read.
- **Packed codec proven**: a plain, slow reference for half floats and bit packing; tests check every one of the
  65,536 halves, rounding boundaries, millions of random floats (and, on request, all 2^32 floats) and every code
  width from 1 to 8 against the fast code.
### Changed
- Ojon does two things: makes models smaller and removes censorship. Checkpoint and LoRA merging, and the
  LoRA trainer backend, are no longer part of Ojon.
### Experimental
- Output-aware alignment before rounding (`ojon_ldlq --cross`). Not recommended yet: the layer-by-layer version is still to come.
### Since 0.3.0 (already on main)
- Recipes board, recompress mode from Q8_0/Q6_K sources, one-pass mixed quant, W4A8 LDLQ and FITQ precision allocation,
  low-bit KV payload estimates, desktop responsiveness fixes, PLE encoding falls back to the CPU.
### Maintenance
- serde_json 1.0.157.

## 0.3.0 — 2026-12-06
## 0.2.1
## 0.2.0
## 0.1.0
See the GitHub release notes for these versions.
