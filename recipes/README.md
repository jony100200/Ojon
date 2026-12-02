# Ojon recipes

Start with a goal, select a compatible model and loader, preview the plan, then run the conversion. Recipes record precision choices or settings, not model weights.

| Recipe | Input | Result |
| --- | --- | --- |
| [RelayVSR balanced mixed precision](#relayvsr-x2--balanced-mixed-precision) | Exact tested INT8 checkpoint | Downloadable precision map; measured 26.88% smaller |
| [GGUF quality goals](../USER_GUIDE.md#automatic-quantization) | Supported full-precision GGUF | Safest, balanced or smallest; reusable measured family recipe |
| [Native diffusion W4A8/W6A8](../USER_GUIDE.md#image-and-video-quantization) | Compatible floating-point or INT8 safetensors | Choose fixed precision and appropriate architecture profile |
| [Adaptive recompression](../USER_GUIDE.md#choose-precision-automatically) | Compatible floating-point or INT8 safetensors | Select precision under an explicit weight-error budget |
| [Checkpoint merging](../USER_GUIDE.md#merge-checkpoints) | Compatible floating-point safetensors | Reusable merge JSON |
| [Model-specific video formats](../docs/MINIMAX_H3.md) | Supported MiniMax H3 components | Specialized W4A4/NVFP4 conversion routes; runtime qualification required |

## RelayVSR x2 — balanced mixed precision

**[Download the precision map](relayvsr-x2-int8-balanced.json).**

This map was selected from sampled weights and real layer-input measurements, then used to convert the complete source checkpoint and run matching video tests. It is specific to the tested source; it is not a universal Wan-family recipe.

| Setting | Value |
| --- | --- |
| Source | `relayvsr_x2_lightx2v_int8_convrot.safetensors` |
| Architecture profile | `wan` |
| Source bytes | 5,163,295,248 |
| Expected output bytes | 3,775,290,424 |
| Precision | 136 W4A8 and 164 W6A8 matrices |
| Storage reduction | 26.88% |
| Runtime example | ComfyUI, Intel Arc Pro B60 |
| Short comparison | 31 frames, 1280 × 720, 24 fps; direct output SSIM 0.9897 |

Verify the original checkpoint before applying this map. SHA-256:

```text
240e75e0c17cf2845d559b25254a230ff7458f81449d7a8c5e7e3fb8275c7b3c
```

On Windows, use `Get-FileHash -Algorithm SHA256` with your source path. Run the following from the extracted Ojon folder, or adjust paths to match your installation. The source and output must be different files.

```powershell
.\ojon.exe w4a8-plan relayvsr_x2_lightx2v_int8_convrot.safetensors relayvsr-ojon-balanced.safetensors --profile wan --precision-map recipes/relayvsr-x2-int8-balanced.json
```

Check the plan's tensor count, size and resource estimates before executing:

```powershell
.\ojon.exe w4a8-run relayvsr_x2_lightx2v_int8_convrot.safetensors relayvsr-ojon-balanced.safetensors --profile wan --precision-map recipes/relayvsr-x2-int8-balanced.json --resume --confirm
```

Use the resulting model in the same compatible RelayVSR workflow, with its matching VAE and loader. Compare the same source footage and settings. No full-precision checkpoint is required. Keep the original until satisfied with the result.

## Choose a different size

If a 3.775 GB model still does not fit, preview W4A8 or an alternative precision map. If quality is insufficient, increase precision or retain sensitive source tensors. Always compare the result in your target runtime. W4A4/NVFP4 support is model-specific, not a universal switch.

## Reuse and share

GGUF family recipes can be listed and applied with the CLI. Native diffusion precision maps are ordinary JSON files that can be saved and reused with the plan/run commands. A unified desktop recipe browser is on the [roadmap](../ROADMAP.md).

[Back to Ojon](../README.md) · [Detailed user guide](../USER_GUIDE.md)
