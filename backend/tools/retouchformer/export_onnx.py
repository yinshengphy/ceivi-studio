#!/usr/bin/env python3
"""Offline ONNX export tool for RetouchFormer (AAAI 2024) — Ceivi Studio optional "deep retouch" model.

This script is intentionally *offline*: it is never imported by the backend at runtime and it is the
only place where PyTorch is needed. Run it from a throw-away virtualenv (see README.md in this folder).

What it does
------------
1. Fetches the official code (https://github.com/Davidcoach/RetouchFormer_AAAI_24) with ``git clone``
   into a cache directory and checks out a pinned commit. Their source is NOT vendored into this repo.
2. Downloads ``gen_best.pth`` from Hugging Face (``Davidscut/RetouchFormer``, MIT per model card) and
   verifies its SHA-256.
3. Forces the native PyTorch op paths (no ``fused_act`` / ``upfirdn2d`` CUDA extensions are compiled),
   stubs the stray ``from turtle import ...`` imports, and monkey-patches the few export-hostile spots:
     * ``InpaintGenerator.forward``: boolean-mask scatter (``M[mask] = ...``) -> ``torch.where`` and the
       mask-generator heads are surfaced as graph outputs instead of being discarded.
     * ``VectorQuantizer.forward``: one-hot ``scatter_`` + matmul + training-only loss/perplexity ->
       ``argmin`` + embedding gather (bit-identical code selection, first-index tie-breaking).
     * ``WindowAttention.attention`` (optional ``--attn-chunks``): splits the window batch so the
       1536x1536 attention matrices of the (6,16,16) windows are materialised in smaller pieces.
   ``torch.roll`` (shifted windows), the ``lru_cache``-d shift mask and the relative-position gathers are
   traced as constants/static slices because the input shape is fixed to [1, 3, 512, 512].
4. Exports ONNX opset 17 (FP32) with input ``input`` [1,3,512,512] in [-1, 1] (RGB, FFHQ-aligned face)
   and outputs:
     * ``retouched``          [1,3,512,512]  float, ~[-1, 1]   (official first output ``pred_img``)
     * ``imperfection_mask``  [1,1,512,512]  float, [0, 1]     (mask generator ``head2``: sigmoid,
                                                                 BCE-supervised imperfection region mask)
     * ``blemish_map``        [1,1,512,512]  float, ~[0, 1]    (mask generator finest ``head1`` scale,
                                                                 L1-regressed |LQ-HQ| imperfection intensity)
     * ``selective_attention`` [1,6,64,64]   float, (0, 1)     (only with ``--with-attention``: channel-mean
                                                                 of the official second output — the six
                                                                 feature-level sigmoid gates used by the
                                                                 prior-based selective self-attention)
5. Produces an FP16 variant for CUDA (onnxconverter-common, ``keep_io_types=True``; LayerNorm / Softmax /
   reductions / the VQ codebook search are kept in FP32).
6. Optionally verifies PyTorch-vs-ONNXRuntime parity on one or more images and updates the backend
   ``weights_manifest.json`` with the SHA-256 of the produced files (``--update-manifest``).

Usage
-----
    python3 -m venv /tmp/rf_venv
    /tmp/rf_venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
    /tmp/rf_venv/bin/pip install onnx onnxruntime onnxconverter-common numpy pillow
    /tmp/rf_venv/bin/python backend/tools/retouchformer/export_onnx.py --out-dir backend/weights \\
        --verify --update-manifest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import types
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_URL = "https://github.com/Davidcoach/RetouchFormer_AAAI_24.git"
REPO_COMMIT = "1a40a2eb594cadb33de2ca812d020f62e496df3c"
WEIGHTS_URL = "https://huggingface.co/Davidscut/RetouchFormer/resolve/main/gen_best.pth"
WEIGHTS_SHA256 = "b377844b8109cbc936274e34e07db38624d8d84cbb7e6becfdbcea98f4c27805"

FP32_NAME = "retouchformer_fp32.onnx"
FP16_NAME = "retouchformer_fp16.onnx"
OPSET = 17
INPUT_SIZE = 512

THIS_DIR = Path(__file__).resolve().parent
BACKEND_DIR = THIS_DIR.parent.parent
DEFAULT_CACHE = Path(os.environ.get("CEIVI_RETOUCHFORMER_CACHE", Path.home() / ".cache" / "ceivi" / "retouchformer"))


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_repo(cache_dir: Path, repo_url: str = REPO_URL, commit: str = REPO_COMMIT) -> Path:
    repo_dir = cache_dir / "RetouchFormer_AAAI_24"
    if not (repo_dir / "model" / "RetouchFormer.py").exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        print(f"[fetch] git clone {repo_url} -> {repo_dir}")
        subprocess.check_call(["git", "clone", "--quiet", repo_url, str(repo_dir)])
    if commit:
        head = subprocess.check_output(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True).strip()
        if head != commit:
            try:
                subprocess.check_call(["git", "-C", str(repo_dir), "checkout", "--quiet", commit])
            except subprocess.CalledProcessError:
                subprocess.check_call(["git", "-C", str(repo_dir), "fetch", "--quiet", "origin", commit])
                subprocess.check_call(["git", "-C", str(repo_dir), "checkout", "--quiet", commit])
    return repo_dir


def ensure_weights(cache_dir: Path, url: str = WEIGHTS_URL, expected_sha: Optional[str] = WEIGHTS_SHA256) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "gen_best.pth"
    if not path.exists():
        tmp = path.with_suffix(".part")
        print(f"[fetch] downloading {url} -> {path}")
        req = urllib.request.Request(url, headers={"User-Agent": "CeiviStudio-RetouchFormer-Export/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as fh:
            shutil.copyfileobj(resp, fh, length=1 << 20)
        tmp.replace(path)
    if expected_sha:
        actual = sha256_file(path)
        if actual != expected_sha:
            raise SystemExit(f"gen_best.pth SHA-256 mismatch: expected {expected_sha}, got {actual}")
    return path


# ---------------------------------------------------------------------------
# Model import + export patches
# ---------------------------------------------------------------------------
def import_official_model(repo_dir: Path):
    """Import the official InpaintGenerator with native (non-CUDA-extension) op paths forced."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import torch

    # op/fused_act.py and op/upfirdn2d.py JIT-compile CUDA extensions at import time when
    # torch.cuda.is_available(); their python functions also branch on it. Force the native path.
    torch.cuda.is_available = lambda: False  # type: ignore[assignment]

    # `from turtle import st` / `from turtle import up` are stray IDE auto-imports (pull in tkinter).
    stub = types.ModuleType("turtle")
    stub.st = None  # type: ignore[attr-defined]
    stub.up = None  # type: ignore[attr-defined]
    sys.modules["turtle"] = stub

    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    from model import RetouchFormer as rf_mod  # noqa: E402
    from model import gpen_model as gpen_mod  # noqa: E402
    from model import network_vrt_pair_qkv as vrt_mod  # noqa: E402
    from model.modules import soft_mask_generation as smg_mod  # noqa: E402

    rf_mod._ceivi_gpen = gpen_mod  # keep a handle for the patches below
    return torch, rf_mod, vrt_mod, smg_mod


def apply_export_patches(torch, rf_mod, vrt_mod, smg_mod, attn_chunks: int = 1) -> None:
    import torch.nn.functional as F

    gpen_mod = rf_mod._ceivi_gpen

    # -- 0. GPEN ModulatedConv2d: batch-1 static-shape version --------------------------------------
    # The original folds the batch into conv groups using traced `input.shape` values, which leaves the
    # ONNX Conv kernel with an unknown shape. The input is fixed to batch 1, so the grouped conv is a
    # plain conv (and the up-sampling transposed conv uses weight.transpose(0, 1)). Numerically identical.
    def modconv_forward(self, input, style):
        k = self.kernel_size
        style = self.modulation(style).view(1, 1, self.in_channel, 1, 1)
        weight = self.scale * self.weight * style
        if self.demodulate:
            demod = torch.rsqrt(weight.pow(2).sum([2, 3, 4]) + 1e-8)
            weight = weight * demod.view(1, self.out_channel, 1, 1, 1)
        weight = weight.view(self.out_channel, self.in_channel, k, k)
        if self.upsample:
            out = F.conv_transpose2d(input, weight.transpose(0, 1), padding=0, stride=2)
            return self.blur(out)
        if self.downsample:
            return F.conv2d(self.blur(input), weight, padding=0, stride=2)
        return F.conv2d(input, weight, padding=self.padding)

    gpen_mod.ModulatedConv2d.forward = modconv_forward

    # -- 1. VectorQuantizer: argmin + gather (identical selection, no scatter/one-hot/loss) -------------
    def vq_forward(self, z):
        z = z.permute(0, 2, 3, 1).contiguous()
        z_flat = z.view(-1, self.e_dim)
        emb = self.embedding.weight
        d = (
            torch.sum(z_flat ** 2, dim=1, keepdim=True)
            + torch.sum(emb ** 2, dim=1)
            - 2 * torch.matmul(z_flat, emb.t())
        )
        idx = torch.argmin(d, dim=1)
        z_q = torch.index_select(emb, 0, idx).view(z.shape)
        return z_q.permute(0, 3, 1, 2).contiguous(), None, (None, None, idx, None)

    smg_mod.VectorQuantizer.forward = vq_forward

    # -- 2. Precompute static img_mask in compute_mask (eliminates 54 ScatterND + If tracing ops, only ~98KB) --
    def clean_compute_mask(D, H, W, window_size, shift_size, device):
        import numpy as np

        img_mask = np.zeros((1, int(D), int(H), int(W), 1), dtype=np.float32)
        cnt = 0
        for d in (slice(-window_size[0]), slice(-window_size[0], -shift_size[0]), slice(-shift_size[0], None)):
            for h in (slice(-window_size[1]), slice(-window_size[1], -shift_size[1]), slice(-shift_size[1], None)):
                for w in (slice(-window_size[2]), slice(-window_size[2], -shift_size[2]), slice(-shift_size[2], None)):
                    img_mask[:, d, h, w, :] = cnt
                    cnt += 1
        t = torch.tensor(img_mask, dtype=torch.float32, device=device)
        mw = vrt_mod.window_partition(t, window_size).squeeze(-1)
        am = mw.unsqueeze(1) - mw.unsqueeze(2)
        return torch.where(am != 0, torch.full_like(am, -100.0), torch.zeros_like(am))

    vrt_mod.compute_mask = clean_compute_mask

    # -- 3. Optional chunked window attention (lower peak memory for 1536-token windows, bit-identical) --
    if attn_chunks > 1:
        orig_attention = vrt_mod.WindowAttention.attention

        def chunked_attention(self, q, k, v, mask, x_shape, relative_position_encoding=True):
            B_, N, C = x_shape
            nW = mask.shape[0] if mask is not None else 1
            n_chunks = attn_chunks
            # Chunk must align with the per-window mask layout (B_ = B * nW, B == 1 here).
            while n_chunks > 1 and (B_ % n_chunks != 0 or (mask is not None and nW % n_chunks != 0)):
                n_chunks -= 1
            if n_chunks <= 1:
                return orig_attention(self, q, k, v, mask, x_shape, relative_position_encoding)
            step = B_ // n_chunks
            # Self-attention q/k/v are 5D [1, B_, nH, N, d] (mutual-attention are 4D [B_, nH, N, d]).
            # Official WindowAttention.attention applies `.transpose(1, 2).reshape(B_, N, C)` on the full
            # (possibly 5D) `attn @ v` tensor — chunking MUST concatenate back along the window axis
            # BEFORE `.transpose(1, 2).reshape(...)` so the output is mathematically identical to official.
            is_5d = q.dim() == 5
            rel_bias = None
            if relative_position_encoding:
                rel_bias = (
                    self.relative_position_bias_table[self.relative_position_index[:N, :N].reshape(-1)]
                    .reshape(N, N, -1)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                )
            parts = []
            for ci in range(n_chunks):
                sl = slice(ci * step, (ci + 1) * step)
                qi = q[:, sl] if is_5d else q[sl]
                ki = k[:, sl] if is_5d else k[sl]
                vi = v[:, sl] if is_5d else v[sl]
                attn = (qi * self.scale) @ ki.transpose(-2, -1)
                if rel_bias is not None:
                    attn = attn + rel_bias
                if mask is None:
                    attn = self.softmax(attn)
                else:
                    sub_mask = mask[sl]
                    attn = attn.view(1, step, self.num_heads, N, N) + sub_mask[:, :N, :N].unsqueeze(1).unsqueeze(0)
                    attn = attn.view(-1, self.num_heads, N, N)
                    attn = self.softmax(attn)
                parts.append(attn @ vi)
            av = torch.cat(parts, dim=1 if is_5d else 0)
            return av.transpose(1, 2).reshape(B_, N, C)

        vrt_mod.WindowAttention.attention = chunked_attention

    # -- 4. InpaintGenerator.forward: torch.where + surface mask heads ---------------------------------
    def gen_forward(self, source_tensor):
        decoder_noise = self.encoder(source_tensor)
        vrt = torch.stack(
            [
                self.conv_512(decoder_noise[0]),
                self.conv_256(decoder_noise[1]),
                self.conv_128(decoder_noise[2]),
                decoder_noise[3],
                decoder_noise[4],
                decoder_noise[5],
            ],
            dim=2,
        )
        B, C, T, H, W = vrt.shape
        af = self.attention_feat
        # == VQVAEMaskGAN.forward(stage='mix'), but keep head1/head2 instead of discarding them
        quant, _, _, _ = af.encode(source_tensor)
        dec = af.decode(quant)
        head1_list, head2, ext_feats = af.mask_generator(source_tensor, dec)
        attention_feat = torch.sigmoid(ext_feats)
        vrt_out = self.vrt(vrt, attention_feat.reshape(B, C, T, H, W)).reshape(B, T, H, W, C)
        vrt_out = self.norm(vrt_out).reshape(T, B, C, H, W)
        attention_feat = attention_feat.reshape(T, B, C, H, W)
        vrt = vrt.reshape(T, B, C, H, W)
        feature = [512, 256, 128, 65, 64, 63]
        for i in range(6):
            sel = attention_feat[i] > 0.5
            # original: M = zeros; M[mask] = vrt_out[i][mask]; M[~mask] = vrt[i][~mask]
            m_i = torch.where(sel, vrt_out[i], vrt[i])
            block = getattr(self, f"back_{feature[i]}")
            decoder_noise[i] = decoder_noise[i] + block(m_i)
        result = self.decoder(decoder_noise[::-1])
        return result, head2, head1_list[-1], attention_feat

    rf_mod.InpaintGenerator.forward = gen_forward


def build_export_module(torch, rf_mod, weights_path: Path, with_attention: bool):
    nn = torch.nn

    gen = rf_mod.InpaintGenerator()
    state = torch.load(str(weights_path), map_location="cpu")
    gen.load_state_dict(state, strict=True)
    gen.eval()

    class RetouchFormerExport(nn.Module):
        def __init__(self, g):
            super().__init__()
            self.g = g

        def forward(self, x):
            result, head2, head1, att = self.g(x)
            blemish = torch.clamp(head1, 0.0, 1.0)
            if with_attention:
                # official second output: list of 6 x [B, 512, 64, 64] sigmoid gates -> channel mean
                sel = att.mean(dim=2).permute(1, 0, 2, 3)  # [T,B,H,W] -> [B,T,H,W]
                return result, head2, blemish, sel
            return result, head2, blemish

    return RetouchFormerExport(gen).eval()


def output_names(with_attention: bool) -> List[str]:
    names = ["retouched", "imperfection_mask", "blemish_map"]
    if with_attention:
        names.append("selective_attention")
    return names


def reference_forward_official(torch, rf_mod_forward_orig, gen, x):
    """Run the *unpatched* official forward for parity (pred_img + attention list)."""
    return rf_mod_forward_orig(gen, x)


# ---------------------------------------------------------------------------
# Export + FP16
# ---------------------------------------------------------------------------
def export_fp32(torch, module, out_path: Path, with_attention: bool) -> None:
    dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.onnx")
    t0 = time.time()
    with torch.no_grad():
        torch.onnx.export(
            module,
            (dummy,),
            str(tmp),
            input_names=["input"],
            output_names=output_names(with_attention),
            opset_version=OPSET,
            do_constant_folding=True,
            dynamo=False,
        )
    import onnx

    model = onnx.load(str(tmp))
    model.doc_string = (
        "RetouchFormer (AAAI 2024, Xue et al.) exported by Ceivi Studio backend/tools/retouchformer/export_onnx.py; "
        f"weights Davidscut/RetouchFormer gen_best.pth sha256={WEIGHTS_SHA256}; code commit {REPO_COMMIT}. "
        "Input: RGB FFHQ-aligned face [1,3,512,512] in [-1,1]."
    )
    meta = {
        "source_repo": REPO_URL,
        "source_commit": REPO_COMMIT,
        "weights_sha256": WEIGHTS_SHA256,
        "input_range": "[-1,1] RGB",
        "outputs": ",".join(output_names(with_attention)),
    }
    for k, v in meta.items():
        p = model.metadata_props.add()
        p.key, p.value = k, v
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))
    tmp.unlink(missing_ok=True)
    data = tmp.with_suffix(tmp.suffix + ".data")
    if data.exists():
        data.unlink()
    print(f"[export] FP32 -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f}s)")


FP16_BLOCK_OPS = [
    "LayerNormalization",
    "ReduceMean",
    "ReduceSum",
    "ReduceSumSquare",
    "Softmax",
    "Pow",
    "Sqrt",
    "Reciprocal",
    "Div",
    "ArgMin",
    "Exp",
    "Erf",
    "Sigmoid",
    "Resize",
    "InstanceNormalization",
    "GroupNormalization",
    "Range",
    "CumSum",
]


def export_fp16(fp32_path: Path, out_path: Path) -> None:
    import onnx
    from onnxconverter_common import float16

    t0 = time.time()
    model = onnx.load(str(fp32_path))
    # Keep precision/range-sensitive nodes in FP32:
    # 1. VQ codebook search (`argmin` over 1024 codes) and mask-generator output heads.
    # 2. VRT residual highway (non-/attn/, non-/mlp/ nodes under `/g/vrt/` plus the reshape node
    #    between `/g/vrt/Add_1` and `/g/norm/LayerNormalization`): the un-normalized VRT residual
    #    stream exceeds FP16 max (65,504) before `self.norm`, so any intermediate Reshape/Transpose/Add
    #    cast to FP16 overflows to Inf -> NaN. Keeping the glue/residual highway FP32 adds <0.5 MB of
    #    weights while leaving all heavy `/attn/` and `/mlp/` MatMuls (~93 MB) in FP16.
    vrt_add1_outs = {o for n in model.graph.node if n.name == "/g/vrt/Add_1" for o in n.output}
    vrt_highway_exact = {
        "/g/vrt/residual_group1/Reshape",
        "/g/vrt/residual_group2/Transpose",
        "/g/vrt/residual_group2/Reshape_2",
    }

    def _pin_fp32(n) -> bool:
        nm = n.name
        if "/quantize/" in nm or "quant_conv" in nm or "/mask_generator/to_mask" in nm:
            return True
        if nm in vrt_highway_exact:
            return True
        if nm.startswith("/g/vrt/"):
            if "residual_group" not in nm:
                return True
            if "/blocks." in nm and "/attn/" not in nm and "/mlp/" not in nm and n.op_type in ("Add", "Shape"):
                return True
            if nm.startswith("/g/vrt/residual_group2/Shape"):
                return True
        if vrt_add1_outs and any(inp in vrt_add1_outs for inp in n.input):
            return True
        return False

    node_block = [n.name for n in model.graph.node if _pin_fp32(n)]
    model16 = float16.convert_float_to_float16(
        model,
        keep_io_types=True,
        disable_shape_infer=False,
        op_block_list=FP16_BLOCK_OPS,
        node_block_list=node_block,
    )
    # onnxconverter-common can erroneously cast a blocked-op graph output (e.g. Sigmoid -> imperfection_mask)
    # to FLOAT16 even with keep_io_types=True. Restore unconsumed FLOAT16 graph outputs to FLOAT32 before
    # _fix_cast_types aligns the trailing Cast node.
    from onnx import TensorProto

    consumed = {inp for n in model16.graph.node for inp in n.input}
    producers = {out_name: n for n in model16.graph.node for out_name in n.output}
    for out in model16.graph.output:
        prod = producers.get(out.name)
        if (
            out.name not in consumed
            and prod is not None
            and prod.op_type == "Cast"
            and out.type.HasField("tensor_type")
            and out.type.tensor_type.elem_type == TensorProto.FLOAT16
        ):
            out.type.tensor_type.elem_type = TensorProto.FLOAT
    fixed = _fix_cast_types(model16)
    onnx.save(model16, str(out_path))
    print(
        f"[export] FP16 -> {out_path} ({out_path.stat().st_size / 1e6:.1f} MB, "
        f"{len(node_block)} nodes pinned FP32, {fixed} Cast nodes re-aligned, {time.time() - t0:.0f}s)"
    )


def _fix_cast_types(model) -> int:
    """Re-align pre-existing Cast(to=FLOAT/FLOAT16) nodes with the converter's value_info.

    onnxconverter-common keeps the `to` attribute of Cast nodes that already existed in the FP32 graph
    (e.g. `ConstantOfShape -> Cast(float)` producing the GPEN decoder's zero style latent) while retyping
    their outputs to FP16, which ORT rejects at load time ("Type (tensor(float16)) of output arg ...").
    """
    from onnx import TensorProto

    vi_types = {
        vi.name: vi.type.tensor_type.elem_type
        for vi in list(model.graph.value_info) + list(model.graph.output)
        if vi.type.HasField("tensor_type")
    }
    float_types = (TensorProto.FLOAT, TensorProto.FLOAT16)
    fixed = 0
    for node in model.graph.node:
        if node.op_type != "Cast":
            continue
        want = vi_types.get(node.output[0])
        if want not in float_types:
            continue
        for attr in node.attribute:
            if attr.name == "to" and attr.i in float_types and attr.i != want:
                attr.i = want
                fixed += 1
    return fixed


# ---------------------------------------------------------------------------
# Parity verification
# ---------------------------------------------------------------------------
def load_image_tensor(path: Path):
    import numpy as np
    from PIL import Image

    img = Image.open(path).convert("RGB")
    if img.size != (INPUT_SIZE, INPUT_SIZE):
        img = img.resize((INPUT_SIZE, INPUT_SIZE), Image.BICUBIC)
    arr = np.asarray(img).astype(np.float32) / 127.5 - 1.0
    return arr.transpose(2, 0, 1)[None].copy()


def verify(
    torch,
    module,
    onnx_paths: Sequence[Path],
    images: Sequence[Path],
    with_attention: bool,
    official_forward,
    threads: int,
    save_dir: Optional[Path] = None,
) -> Dict[str, Dict[str, float]]:
    import numpy as np
    import onnxruntime as ort

    names = output_names(with_attention)
    report: Dict[str, Dict[str, float]] = {}
    torch.set_num_threads(threads)
    sessions = {}
    for p in onnx_paths:
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        t0 = time.time()
        sessions[p.name] = ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
        print(f"[verify] loaded {p.name} in {time.time() - t0:.1f}s")

    for img_path in images:
        x = load_image_tensor(img_path)
        xt = torch.from_numpy(x)
        with torch.no_grad():
            t0 = time.time()
            ref = [t.numpy() for t in module(xt)]
            t_pt = time.time() - t0
            # Sanity: the patched forward must match the untouched official forward bit-for-bit-ish.
            off_img, off_att = official_forward(module.g, xt)
            d_off = float(np.abs(off_img.numpy() - ref[0]).max())
        print(f"[verify] {img_path.name}: torch {t_pt:.1f}s | patched-vs-official retouched max|d|={d_off:.2e}")
        report[f"{img_path.name}:torch_vs_official"] = {"retouched_max_abs": d_off, "torch_sec": t_pt}
        for sname, sess in sessions.items():
            t0 = time.time()
            outs = sess.run(None, {"input": x})
            t_ort = time.time() - t0
            entry: Dict[str, float] = {"ort_sec": t_ort}
            for n, r, o in zip(names, ref, outs):
                d = np.abs(r.astype(np.float32) - o.astype(np.float32))
                entry[f"{n}_max_abs"] = float(d.max())
                entry[f"{n}_mean_abs"] = float(d.mean())
            report[f"{img_path.name}:{sname}"] = entry
            print(f"[verify] {img_path.name} {sname}: " + ", ".join(f"{k}={v:.3g}" for k, v in entry.items()))
            if save_dir is not None:
                save_dir.mkdir(parents=True, exist_ok=True)
                from PIL import Image

                stem = f"{img_path.stem}_{sname.replace('.onnx', '')}"
                ret = np.clip((outs[0][0].transpose(1, 2, 0) + 1.0) * 127.5, 0, 255).astype(np.uint8)
                Image.fromarray(ret).save(save_dir / f"{stem}_retouched.png")
                Image.fromarray((np.clip(outs[1][0, 0], 0, 1) * 255).astype(np.uint8)).save(save_dir / f"{stem}_mask.png")
                Image.fromarray((np.clip(outs[2][0, 0], 0, 1) * 255).astype(np.uint8)).save(save_dir / f"{stem}_blemish.png")
        if save_dir is not None:
            from PIL import Image

            src = np.clip((x[0].transpose(1, 2, 0) + 1.0) * 127.5, 0, 255).round().astype(np.uint8)
            Image.fromarray(src).save(save_dir / f"{img_path.stem}_input.png")
    return report


# ---------------------------------------------------------------------------
# Manifest update
# ---------------------------------------------------------------------------
def update_manifest(manifest_path: Path, fp32: Optional[Path], fp16: Optional[Path]) -> None:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = data["models"].setdefault("retouchformer", {})
    variants = entry.setdefault("variants", {})
    for key, p in (("fp32", fp32), ("fp16", fp16)):
        if p is not None and p.exists():
            variants[key] = {"filename": p.name, "sizeBytes": p.stat().st_size, "sha256": sha256_file(p)}
    if "fp32" in variants:
        entry["filename"] = variants["fp32"]["filename"]
        entry["sizeBytes"] = variants["fp32"]["sizeBytes"]
        entry["sha256"] = variants["fp32"]["sha256"]
    manifest_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[manifest] updated retouchformer entry in {manifest_path}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Export RetouchFormer (AAAI 2024) to ONNX for Ceivi Studio")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE, help="clone + weights cache dir")
    ap.add_argument("--out-dir", type=Path, default=BACKEND_DIR / "weights", help="where to write ONNX files")
    ap.add_argument("--repo-dir", type=Path, default=None, help="use an existing checkout instead of cloning")
    ap.add_argument("--weights", type=Path, default=None, help="use an existing gen_best.pth")
    ap.add_argument("--no-fp16", action="store_true", help="skip FP16 variant")
    ap.add_argument("--with-attention", action="store_true", help="also export the selective attention gates")
    ap.add_argument("--attn-chunks", type=int, default=4, help="split window attention into N chunks (default: 4)")
    ap.add_argument("--verify", nargs="*", type=Path, default=None,
                    help="verify parity on images (default: official datasets/test/000.png)")
    ap.add_argument("--save-dir", type=Path, default=None, help="save verification PNGs here")
    ap.add_argument("--threads", type=int, default=max(1, os.cpu_count() or 1))
    ap.add_argument("--update-manifest", action="store_true", help="re-pin SHA-256 in backend weights_manifest.json")
    ap.add_argument("--manifest", type=Path, default=BACKEND_DIR / "weights_manifest.json")
    ap.add_argument("--skip-export", action="store_true", help="only verify existing ONNX files")
    args = ap.parse_args(argv)

    repo_dir = args.repo_dir or ensure_repo(args.cache_dir)
    weights = args.weights or ensure_weights(args.cache_dir)
    if args.weights is not None and sha256_file(weights) != WEIGHTS_SHA256:
        print("[warn] provided gen_best.pth does not match the pinned SHA-256")

    torch, rf_mod, vrt_mod, smg_mod = import_official_model(repo_dir)
    official_forward = rf_mod.InpaintGenerator.forward
    official_vq = smg_mod.VectorQuantizer.forward
    official_modconv = rf_mod._ceivi_gpen.ModulatedConv2d.forward
    official_attn = vrt_mod.WindowAttention.attention
    official_compute_mask = vrt_mod.compute_mask
    apply_export_patches(torch, rf_mod, vrt_mod, smg_mod, attn_chunks=args.attn_chunks)
    torch.set_grad_enabled(False)
    module = build_export_module(torch, rf_mod, weights, args.with_attention)

    fp32_path = args.out_dir / FP32_NAME
    fp16_path = args.out_dir / FP16_NAME
    if not args.skip_export:
        export_fp32(torch, module, fp32_path, args.with_attention)
        if not args.no_fp16:
            export_fp16(fp32_path, fp16_path)

    if args.verify is not None:
        images = list(args.verify) or [repo_dir / "datasets" / "test" / "000.png"]

        def _official(gen, x):
            # temporarily restore the untouched official code paths
            restore = [
                (smg_mod.VectorQuantizer, "forward", official_vq),
                (rf_mod._ceivi_gpen.ModulatedConv2d, "forward", official_modconv),
                (vrt_mod.WindowAttention, "attention", official_attn),
                (vrt_mod, "compute_mask", official_compute_mask),
            ]
            saved = [(cls, attr, getattr(cls, attr)) for cls, attr, _ in restore]
            for cls, attr, fn in restore:
                setattr(cls, attr, fn)
            try:
                return official_forward(gen, x)
            finally:
                for cls, attr, fn in saved:
                    setattr(cls, attr, fn)

        paths = [p for p in (fp32_path, fp16_path) if p.exists() and not (p == fp16_path and args.no_fp16)]
        rep = verify(torch, module, paths, images, args.with_attention, _official, args.threads, args.save_dir)
        if args.save_dir is not None:
            (args.save_dir / "parity_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    if args.update_manifest:
        update_manifest(args.manifest, fp32_path if fp32_path.exists() else None,
                        fp16_path if fp16_path.exists() and not args.no_fp16 else None)
    for p in (fp32_path, fp16_path):
        if p.exists():
            print(f"[done] {p} sha256={sha256_file(p)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
