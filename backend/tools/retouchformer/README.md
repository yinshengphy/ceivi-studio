# RetouchFormer (AAAI 2024) Offline ONNX Export Tool

Offline ONNX exporter for **RetouchFormer** (*Semi-supervised High-Quality Face Retouching Transformer with Prior-Based Selective Self-Attention*, Xue et al., AAAI 2024; checkpoint `Davidscut/RetouchFormer` `gen_best.pth`, MIT license).

This directory is **strictly offline**: the Ceivi Studio backend never imports PyTorch at runtime and loads RetouchFormer purely through `onnxruntime` as an **optional** model (`features.deepRetouch`). When the exported ONNX file is absent from `backend/weights/`, the backend runs normally without deep retouch.

---

## 1. Quickstart Usage

Create a throw-away Python virtualenv with CPU PyTorch and the pinned exporter dependencies, then run the exporter (or invoke it via `backend/download_weights.py --with-retouchformer`):

```bash
python3 -m venv /tmp/rf_venv
/tmp/rf_venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
/tmp/rf_venv/bin/pip install -r backend/tools/retouchformer/requirements.txt

# Option A: Export directly into backend/weights/ (writes both FP32 and FP16)
/tmp/rf_venv/bin/python backend/tools/retouchformer/export_onnx.py \
  --out-dir backend/weights \
  --attn-chunks 4 \
  --verify

# Option B: Export through the backend weight helper
python3 backend/download_weights.py \
  --with-retouchformer \
  --retouchformer-python /tmp/rf_venv/bin/python
```

### Placing Pre-Exported Weights & Manifest Verification

1. Place `retouchformer_fp32.onnx` (CPU / fallback) and/or `retouchformer_fp16.onnx` (CUDA auto-preferred when `CEIVI_PREFER_FP16=1`) into `backend/weights/`.
2. Verify integrity against `backend/weights_manifest.json`:
   ```bash
   python3 backend/download_weights.py --verify-only
   ```
3. If you export with a different PyTorch / ONNX / `onnxconverter-common` version, the protobuf serialization can differ byte-for-byte while staying numerically equivalent. Re-pin your local SHA-256 by passing `--update-manifest` to `export_onnx.py` (or `--retouchformer-repin` to `download_weights.py`).

### Useful CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--out-dir` | `backend/weights` | Destination directory for `retouchformer_fp32.onnx` and `retouchformer_fp16.onnx`. |
| `--attn-chunks` | `4` | Splits VRT `(6, 16, 16)` window-attention `QK^T / softmax / @V` into `N` chunks (bit-identical to `1`, cuts peak attention VRAM 4×). |
| `--no-fp16` | off | Skip producing `retouchformer_fp16.onnx`. |
| `--with-attention` | off | Also export `selective_attention [1, 6, 64, 64]` (channel-mean of the official second output). |
| `--verify [IMG ...]` | off | Run official PyTorch vs ONNX Runtime parity check (defaults to official `datasets/test/000.png`). |
| `--update-manifest` | off | Update `sizeBytes` and `sha256` for `retouchformer` in `backend/weights_manifest.json`. |

---

## 2. Model I/O & Official Second-Output Semantics

### Input
- `input`: `float32 [1, 3, 512, 512]`, RGB FFHQ 5-point aligned face normalized to `[-1, 1]`.

### Official `InpaintGenerator.forward(x)` vs Exported Outputs

In the upstream repo (`model/RetouchFormer.py`, pinned commit `1a40a2eb594cadb33de2ca812d020f62e496df3c`), `InpaintGenerator.forward(x)` returns `(result, attention_list)`:
- `result`: `[1, 3, 512, 512]` retouched face in `[-1, 1]`.
- `attention_list`: a Python list of **6 feature-level selective self-attention gate tensors** of shape `[1, 512, 64, 64]` (`torch.sigmoid(ext_feats)` reshaped across 6 multi-scale branches). It is **not** a 512×512 pixel-space imperfection mask.

Inside `self.attention_feat` (`VQVAEMaskGAN.forward(stage='mix')` in `model/modules/soft_mask_generation.py`), `mask_generator(input, dec)` actually computes `(head1_list, head2, ext_feats)`, but official `InpaintGenerator.forward` discards `head1_list` and `head2`. Our exporter keeps them as explicit graph outputs:

| Output Name | Shape & Dtype | Range | Semantics |
|---|---|---|---|
| `retouched` | `[1, 3, 512, 512] float32` | `~[-1, 1]` | Official `InpaintGenerator` first output (`pred_img`). |
| `imperfection_mask` | `[1, 1, 512, 512] float32` | `[0, 1]` | Surfaced `mask_generator` `head2` (`sigmoid(to_mask2(...))`): BCE-supervised pixel-space imperfection region mask. |
| `blemish_map` | `[1, 1, 512, 512] float32` | `[0, 1]` | Surfaced `clamp(head1_list[-1], 0, 1)`: finest-scale L1-regressed `\|LQ - HQ\|` blemish intensity map. |
| `selective_attention` *(optional, `--with-attention`)* | `[1, 6, 64, 64] float32` | `(0, 1)` | Channel-mean of the official second output (`attention_list`). |

### Runtime Fusion (`backend/app/algorithms/retouchformer_skin.py`)
The 512 px `retouched` face is **never pasted back directly** onto the photo. Instead, Ceivi Studio runs FFHQ 5-point similarity alignment on each detected face, extracts only a **low-frequency residual** $R = G_{\sigma}(\text{retouched}) - G_{\sigma}(\text{input})$ ($\sigma = 2.6$ px at 512 px so pores, eyelashes, and fine hair remain untouched), gates $R$ with a smoothstep-thresholded & feathered `imperfection_mask` + `blemish_map`, inverse-warps back to working resolution, gates again with the semantic skin mask minus protected regions (eyes, eyebrows, lips, teeth, hair), and blends onto the ABPN-cleaned base image.

---

## 3. Export Patches & FP16 Guardrails

`export_onnx.py` downloads official code and `gen_best.pth` (`sha256=b377844b8109cbc936274e34e07db38624d8d84cbb7e6becfdbcea98f4c27805`) without vendoring upstream source, forces native PyTorch op paths (avoiding CUDA extension compilation for `fused_act`/`upfirdn2d` and stubbing stray `turtle` imports), and applies six targeted patches:

1. **`ModulatedConv2d` static batch-1 conv** (`gpen_model.py`): replaces dynamic batch-into-groups conv folding with standard batch-1 `F.conv2d` / `F.conv_transpose2d` so ONNX shapes are fully static.
2. **`VectorQuantizer` argmin + gather** (`soft_mask_generation.py`): replaces training-only one-hot `scatter_` + matmul + VQ loss with `torch.argmin` + `torch.index_select` (identical codebook selection).
3. **`clean_compute_mask`** (`network_vrt_pair_qkv.py`): precomputes the small 98 KB `img_mask` numpy array once instead of tracing 27 `index_put` slices, eliminating all 54 `ScatterND` nodes and avoiding a PyTorch trace assertion on `shift_size[0] == 0`.
4. **5D-safe `chunked_attention`** (`network_vrt_pair_qkv.py`, default `--attn-chunks 4`): in official `WindowAttention`, self-attention `q/k/v` are 5D `[1, B_, nH, N, d]` and `(attn @ v).transpose(1, 2).reshape(B_, N, C)` runs across all `B_` windows together. Chunking slices only `QK^T / softmax / @V` along the window axis, concatenates back along `dim=1` (5D) or `dim=0` (4D), and applies `.transpose(1, 2).reshape(B_, N, C)` once — mathematically bit-identical (`0.0` diff on VRT Stage) while cutting peak `(16, 8, 1536, 1536)` attention tensor memory 4×.
5. **`InpaintGenerator.forward`**: replaces boolean-mask scatter (`M[mask] = ...`) with `torch.where` and surfaces `head2` (`imperfection_mask`) and `head1_list[-1]` (`blemish_map`).
6. **Overflow-safe mixed-precision FP16 (`export_fp16`)**:
   - Uses `onnxconverter-common` with `keep_io_types=True`, restores unconsumed `FLOAT16` graph outputs (specifically `Sigmoid -> imperfection_mask`) back to `FLOAT32`, and runs `_fix_cast_types` so all three outputs are strictly `float32`.
   - Pins precision-sensitive ops (`LayerNormalization`, `Softmax`, `Reduce*`, `Pow`, `Sqrt`, `Reciprocal`, `Div`, `ArgMin`, `Sigmoid`, `Resize`, `InstanceNormalization`, `GroupNormalization`) and the VQ codebook / mask heads to FP32.
   - Pins the **VRT residual highway** (`linear1`, `linear2`, top-level `/g/vrt/*`, per-block residual `Add`/`Shape`, and `/g/Reshape_1` feeding `/g/norm/LayerNormalization`) to FP32: un-normalized VRT skip activations exceed FP16 max (`65,504`) before `self.norm` and would otherwise overflow to `Inf -> NaN`. Keeping this highway FP32 adds `<0.5 MB` of weights while keeping all heavy `/attn/` and `/mlp/` MatMuls (~93 MB) and GPEN/encoder/decoder convolutions in FP16.

---

## 4. Verified Artifacts, Parity & CPU Timing

Measured on Linux x86_64 (**2 CPU cores**, PyTorch `2.15.0+cpu`, ONNX `1.23.2`, ONNX Runtime `1.32.0`, `onnxconverter-common 1.16.0`, `--attn-chunks 4`):

### Exported Files (Pinned in `backend/weights_manifest.json`)

| Variant | Filename | Size | Nodes (`ScatterND`) | SHA-256 |
|---|---|---|---|---|
| FP32 (CPU & fallback) | `retouchformer_fp32.onnx` | **697.7 MB** (`697,709,727` B) | 10,477 (`0`) | `200b8c4e0b238a07adeed386df8cf366a04caa68e0852ba95e28e0b8c264a45d` |
| FP16 (CUDA mixed-precision) | `retouchformer_fp16.onnx` | **363.8 MB** (`363,840,035` B) | 11,561 (`0`) | `ee5e2c48881c793c669c063b72f5d08fd0e13da59974c4e37879af870fc2ac09` |

### Numerical Parity vs Official Unpatched PyTorch

| Test Image | Variant | `retouched` PSNR | `retouched` mean \|Δ\| (`[-1,1]`) | `retouched` max \|Δ\| (`[-1,1]`) | `imperfection_mask` mean \|Δ\| | `blemish_map` mean \|Δ\| | NaN/Inf |
|---|---|---|---|---|---|---|---|
| Official `datasets/test/000.png` | **FP32 ONNX** vs PyTorch | **107.38 dB** | `6.44e-7` | `1.01e-3` | `2.60e-6` | `2.30e-6` | None |
| Portrait `g01_cafe_window.jpg` (aligned) | **FP32 ONNX** vs PyTorch | **115.90 dB** | `3.56e-7` | `2.51e-4` | `1.85e-6` | `1.57e-6` | None |
| Official `datasets/test/000.png` | **FP16 ONNX** vs PyTorch | **71.52 dB** | `3.09e-4` | `1.08e-2` | `2.25e-3` | `1.57e-3` | None |
| Portrait `g01_cafe_window.jpg` (aligned) | **FP16 ONNX** vs FP32 ONNX | **72.66 dB** | `2.66e-4` | `1.40e-2` | `1.59e-3` | `1.69e-3` | None |

*(Note: FP16 `imperfection_mask` / `blemish_map` max single-pixel diffs of `0.41–0.72` occur on isolated 16×16 VQ token boundaries where FP16 encoder rounding flips one codebook index; mean mask difference across 512×512 is `0.0016–0.0022` and `retouched` stays >71 dB PSNR.)*

### Measured 2-Core CPU Latency

| Runtime | Session Load (2 cores) | Inference / Face (512×512, 2 cores) |
|---|---|---|
| Official PyTorch (`gen_best.pth`, FP32) | ~3 s | **116.1 s** (`g01_aligned`) |
| ONNX Runtime CPU (`retouchformer_fp32.onnx`) | **12.7 s** | **51.0 – 55.7 s** (~2.1× faster than PyTorch CPU) |
| ONNX Runtime CPU (`retouchformer_fp16.onnx`) | **6.0 s** | **53.7 s** (`000.png`; use FP32 on CPU, FP16 is for CUDA) |

---

## 5. RTX 2060 (6 GB) VRAM & Latency Estimates *(Estimate Only)*

> **Note — Estimates, Not Measured on GPU:** No CUDA GPU was attached in the export/verification environment. The numbers below are analytical engineering estimates for an NVIDIA **RTX 2060 6 GB (Turing, FP16 Tensor Cores)** running `onnxruntime-gpu` with `retouchformer_fp16.onnx` (`--attn-chunks 4`, `release_after_use: True`, `CEIVI_VRAM_LIMIT_MB=4500`). Validate on target hardware before tuning concurrency.

| Budget Component | `--attn-chunks 4` (Default, FP16) *(Est.)* | `--attn-chunks 1` (FP16) *(Est.)* |
|---|---|---|
| Model weights on GPU (`retouchformer_fp16.onnx`) | ~350 MiB | ~350 MiB |
| VRT peak window-attention buffer (`16/N × 8 × 1536 × 1536`) | ~144 MiB (FP16) / ~288 MiB (softmax FP32) | ~576 MiB (FP16) / ~1,152 MiB (softmax FP32) |
| Other activations (GPEN 512 px decoder + VQGAN + encoder) | ~550 – 850 MiB | ~550 – 850 MiB |
| ORT BFC arena + cuDNN conv workspace | ~400 – 700 MiB | ~400 – 700 MiB |
| **Estimated Peak Transient VRAM (RetouchFormer alone)** | **~1.6 – 2.2 GiB** | **~2.5 – 3.1 GiB** |
| **Estimated Steady-State Latency / Face (RTX 2060 FP16)** | **~0.8 – 1.8 s** *(after first-run cuDNN autotune)* | **~0.7 – 1.6 s** |

Because `MODEL_SPECS["retouchformer"]` sets `resident: False` and `release_after_use: True`, `ModelManager` loads the session on demand, runs inference under `lock_for("retouchformer")`, and immediately releases VRAM afterward (keeping resident GPU memory impact at **0 MiB** between deep-retouch requests). If VRAM pressure occurs alongside BiRefNet-Matting on a 6 GB card, set `CEIVI_UNLOAD_HEAVY=1` (or `CEIVI_CUDNN_CONV_ALGO_SEARCH=HEURISTIC` to reduce cuDNN workspace and cold-start autotune time).
