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
