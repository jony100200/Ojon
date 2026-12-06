# Ojon roadmap

**Less weight. More freedom.**

Our goal is to help people run useful AI models on the hardware they already own. Smaller files are only worthwhile if the model still does the job.

## Available now — v0.3

- Quantize compatible full-precision models and recompress supported existing quantized models without downloading the original BF16 checkpoint.
- Choose W4A8, W6A8 or a mixed-precision map for supported diffusion checkpoints; use measured GGUF recipes for supported language models.
- Inspect models and preview output size before writing a new checkpoint.
- Reuse conversion recipes, resume supported interrupted jobs and compare candidates using compatible runtimes.
- Apply verifiable weight patches and merge compatible floating-point checkpoints.
- Evaluate supported model-behavior edits rather than assuming an edit is an improvement.
- Use the Windows desktop application, command line or an agent-driven workflow.

**Measured example:** RelayVSR x2 INT8 was reduced from 5.163 GB to 3.775 GB (26.88% smaller) and both versions generated video on Intel Arc Pro B60. The [recipe](recipes/README.md#relayvsr-x2--balanced-mixed-precision) reproduces the tested precision selection.

## Experimental: not production model formats

- Trellis tile and matrix reference encoding.
- Independently decodable conditional-memory rows.
- Model-specific PQ25 acceleration and additional packed runtime qualification.

## Next — make optimization easier

- **Recipe library:** make compatible recipes easier to discover, import, preview, customize and reuse in the desktop app.
- **Hardware fit:** recommend suitable formats using the available storage, RAM, VRAM, model architecture and installed inference backend.
- **Better comparisons:** show size, measured memory, generation time and task quality together; support side-by-side image and video comparisons.
- **Smaller when necessary:** qualify more aggressive precision choices, including model-specific W4A4/NVFP4, before recommending them to users with tighter hardware budgets.
- **More existing quantized models:** extend direct recompression only to formats and architectures that can be read, converted and tested reliably.
- **Simpler setup:** clearer prerequisites, actionable errors and tested starter recipes for common consumer hardware.

## Later — guided by real customer needs

- More quality-aware weight editing and calibration where measured benefits justify the complexity.
- Hardware-specific optimizations that demonstrably improve real inference.
- Broader model and runtime support based on actual usage.
- Repeatable model-library optimization with safe review, independent outputs and practical storage planning.

These are intended directions, not promised dates. A feature is not considered ready simply because conversion succeeds: compatible loading and representative quality checks matter.

[Get started](README.md#get-started) · [Recipes](recipes/README.md) · [User guide](USER_GUIDE.md) · [Suggest an improvement](https://github.com/jony100200/Ojon/issues)
