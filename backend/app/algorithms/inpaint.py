"""Strict Pure-ONNX Generative Object Removal / Inpainting — Official ObjectClear (v3.3.0).

Replaces legacy SD1.5-LCM / MI-GAN / LaMa with official ICCV 2025 `ObjectClear` (SDXL-based,
ZERO LCM, ZERO PyTorch/diffusers runtime dependency) exported losslessly to pure ONNX:
  - `objectclear_cond.fp16.onnx` (608 MiB, CLIPImageEncoder + PostfuseModule + baked removal prompt, ZERO text encoders)
  - `objectclear_vae.fp16.onnx`  (160 MiB, Unified single-file Enc+Dec FP16 VAE via ONNX `If`, dynamic H/W)
  - `objectclear_unet.int8.onnx` + `.data` (2.45 GiB, Per-Channel Weight-Only INT8, opset-19, dynamic H/W)
  - `PureNumpyEulerScheduler` (bit-exact `EulerDiscreteScheduler`, CFG=2.5, `i==0` latent blending)

RTX 2060 6GB (`6144 MiB`) VRAM Budget Guarantee:
  - Strictly serialized per-phase loading (`cond` -> unload -> `vae_enc` -> unload -> `unet_int8`
    [peak +3.49 GiB] -> unload -> `vae_dec` -> unload) with local refcount drop before every
    `unload_session()` and `prepare_cuda_headroom(min_free_vram_mb=3800, force=True)` on `< 10 GB` GPUs.

P0 Production Guarantees (20MP Canon portraits):
  1. Per-cluster connected-component splitting (`cluster_mask_components`) so spatially separate
     passersby/clutter never collapse into a giant low-res merged bounding box.
  2. Aspect-preserving square/proportional ROI crop at native source resolution around each cluster.
  3. Single-pass lossless effective-alpha compositing (`alpha < 1/255 -> 0.0`), guaranteeing
     strictly 0 changed pixels outside the effective alpha support.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.env import ceivi_env_int
from core.model_manager import StrictModelUnavailableError
from core.pro_models import pro_model_manager

logger = logging.getLogger("ceivi.inpaint")

DEFAULT_OBJECTCLEAR_STEPS = 10
DEFAULT_OBJECTCLEAR_GUIDANCE = 2.5


class PureNumpyEulerScheduler:
    """Bit-exact pure-NumPy implementation of ObjectClear's `EulerDiscreteScheduler`.

    Matches `jixin0101/ObjectClear` scheduler config:
      - num_train_timesteps = 1000
      - beta_start = 0.00085, beta_end = 0.012, beta_schedule = "scaled_linear"
      - steps_offset = 1, timestep_spacing = "leading", prediction_type = "epsilon"
    """

    def __init__(
        self,
        num_train_timesteps: int = 1000,
        beta_start: float = 0.00085,
        beta_end: float = 0.012,
        steps_offset: int = 1,
    ) -> None:
        self.num_train_timesteps = int(num_train_timesteps)
        self.steps_offset = int(steps_offset)
        betas = np.linspace(
            math.sqrt(beta_start),
            math.sqrt(beta_end),
            self.num_train_timesteps,
            dtype=np.float64,
        ) ** 2
        alphas = 1.0 - betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0)
        self.sigmas_all = np.sqrt((1.0 - self.alphas_cumprod) / self.alphas_cumprod)
        self.init_noise_sigma = float(np.max(self.sigmas_all))
        self.timesteps: np.ndarray = np.array([], dtype=np.float32)
        self.sigmas: np.ndarray = np.array([], dtype=np.float64)

    def set_timesteps(self, num_inference_steps: int = DEFAULT_OBJECTCLEAR_STEPS) -> np.ndarray:
        steps = max(2, min(int(num_inference_steps), 50))
        step_ratio = self.num_train_timesteps // steps
        ts = (np.arange(0, steps) * step_ratio).round()[::-1].copy().astype(np.float64)
        ts += self.steps_offset
        sigmas = np.interp(ts, np.arange(0, len(self.sigmas_all)), self.sigmas_all)
        self.sigmas = np.concatenate([sigmas, [0.0]])
        self.timesteps = ts.astype(np.float32)
        self.init_noise_sigma = float(self.sigmas[0])
        return self.timesteps

    def scale_model_input(self, sample: np.ndarray, step_idx: int) -> np.ndarray:
        sigma = float(self.sigmas[step_idx])
        return (sample / math.sqrt(sigma * sigma + 1.0)).astype(np.float32)

    def add_noise(self, orig_latents: np.ndarray, noise: np.ndarray, step_idx: int) -> np.ndarray:
        sigma = float(self.sigmas[step_idx])
        return (orig_latents + noise * sigma).astype(np.float32)

    def step(self, model_output: np.ndarray, step_idx: int, sample: np.ndarray) -> np.ndarray:
        sigma = float(self.sigmas[step_idx])
        sigma_next = float(self.sigmas[step_idx + 1])
        sample_f = sample.astype(np.float64, copy=False)
        eps_f = model_output.astype(np.float64, copy=False)
        pred_original = sample_f - sigma * eps_f
        derivative = (sample_f - pred_original) / max(sigma, 1e-12)
        dt = sigma_next - sigma
        prev_sample = sample_f + derivative * dt
        return prev_sample.astype(np.float32)


def cluster_mask_components(
    mask_bin: np.ndarray,
    merge_gap_ratio: float = 0.25,
    min_area: int = 12,
) -> List[Tuple[int, int, int, int, np.ndarray]]:
    """Split connected mask regions into spatially distinct clusters (P0 anti-squash fix)."""
    h, w = mask_bin.shape[:2]
    num, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask_bin > 127).astype(np.uint8), connectivity=8
    )
    comps: List[List] = []
    for i in range(1, num):
        x, y, cw, ch, area = stats[i]
        if int(area) < min_area:
            continue
        comps.append([int(x), int(y), int(x + cw), int(y + ch), (labels == i)])
    if not comps:
        return []

    parent = list(range(len(comps)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(len(comps)):
        for j in range(i + 1, len(comps)):
            b1, b2 = comps[i], comps[j]
            s1 = max(b1[2] - b1[0], b1[3] - b1[1])
            s2 = max(b2[2] - b2[0], b2[3] - b2[1])
            gap = max(
                0,
                max(b1[0] - b2[2], b2[0] - b1[2]),
                max(b1[1] - b2[3], b2[1] - b1[3]),
            )
            if gap <= merge_gap_ratio * max(s1, s2):
                parent[find(i)] = find(j)

    groups: Dict[int, List] = {}
    for idx, c in enumerate(comps):
        groups.setdefault(find(idx), []).append(c)

    out: List[Tuple[int, int, int, int, np.ndarray]] = []
    for grp in groups.values():
        x1 = min(c[0] for c in grp)
        y1 = min(c[1] for c in grp)
        x2 = max(c[2] for c in grp)
        y2 = max(c[3] for c in grp)
        cm = np.zeros((h, w), dtype=np.uint8)
        for c in grp:
            cm[c[4]] = 255
        out.append((x1, y1, x2, y2, cm))
    # Sort largest cluster first for deterministic multi-cluster execution
    out.sort(key=lambda item: (item[2] - item[0]) * (item[3] - item[1]), reverse=True)
    return out


def crop_roi_proportional(
    h: int,
    w: int,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    pad_factor: float = 0.90,
    min_pad: int = 96,
) -> Tuple[int, int, int, int]:
    """Compute a true in-bounds square ROI around a mask cluster with rich surrounding context.

    Shifts the square window inside `[0, w] x [0, h]` whenever the cluster fits within `min(h, w)`
    so edge-touching passersby never trigger asymmetric border reflection!
    """
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    span = max(bw, bh, 64)
    short_edge = min(h, w)
    pad = min(max(min_pad, int(round(span * pad_factor))), max(h, w) // 2)
    side = span + 2 * pad
    if span <= short_edge:
        side = min(side, short_edge)
    else:
        side = min(side, max(h, w))

    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2

    if side <= w:
        rx1 = max(0, min(w - side, cx - side // 2))
        rx2 = rx1 + side
    else:
        rx1, rx2 = 0, w

    if side <= h:
        ry1 = max(0, min(h - side, cy - side // 2))
        ry2 = ry1 + side
    else:
        ry1, ry2 = 0, h

    return rx1, ry1, rx2, ry2


def build_effective_alpha(roi_hole_u8: np.ndarray, feather_r: int) -> np.ndarray:
    """Single-pass feathered effective alpha in [0, 1] with strict zero-drift floor (< 1/255 -> 0)."""
    rh, rw = roi_hole_u8.shape[:2]
    hole_f = (roi_hole_u8 > 127).astype(np.float32)
    if feather_r > 0:
        # On 4K ROIs, run large-radius Gaussian blur on a <=1024px grid (<3ms) for identical smooth ramp
        max_dim = max(rh, rw)
        if feather_r > 20 and max_dim > 1024:
            scale = 1024.0 / float(max_dim)
            sw = max(16, int(round(rw * scale)))
            sh = max(16, int(round(rh * scale)))
            sr = max(2, int(round(feather_r * scale)))
            small = cv2.resize(hole_f, (sw, sh), interpolation=cv2.INTER_AREA)
            small_blur = cv2.GaussianBlur(small, (sr * 2 + 1, sr * 2 + 1), 0)
            alpha = np.clip(cv2.resize(small_blur, (rw, rh), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
        else:
            k = feather_r * 2 + 1
            alpha = np.clip(cv2.GaussianBlur(hole_f, (k, k), 0), 0.0, 1.0)
    else:
        alpha = hole_f
    alpha = np.where(alpha >= (1.0 / 255.0), alpha, 0.0).astype(np.float32)
    return alpha


def _prepare_cluster_hole_res_invariant(
    comp_mask: np.ndarray,
    close_r_1024: int,
    dilate_r_1024: int,
) -> np.ndarray:
    """Close crowd internal gaps, fill pinholes, and dilate bokeh skirts at 1024px-invariant scale (<8ms on 4K)."""
    h, w = comp_mask.shape[:2]
    max_dim = max(h, w)
    if max_dim > 1024:
        scale = 1024.0 / float(max_dim)
        sw = max(32, int(round(w * scale)))
        sh = max(32, int(round(h * scale)))
        work = (cv2.resize(comp_mask, (sw, sh), interpolation=cv2.INTER_AREA) > 64).astype(np.uint8) * 255
    else:
        work = (comp_mask > 127).astype(np.uint8) * 255

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_r_1024 * 2 + 1, close_r_1024 * 2 + 1))
    closed = cv2.morphologyEx(work, cv2.MORPH_CLOSE, close_k)
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        cv2.drawContours(closed, cnts, -1, 255, thickness=cv2.FILLED)

    dilate_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_r_1024 * 2 + 1, dilate_r_1024 * 2 + 1))
    dilated = cv2.dilate(closed, dilate_k)

    if max_dim > 1024:
        return (cv2.resize(dilated, (w, h), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8) * 255
    return dilated


def _build_protect_core_and_keep(protect_mask_f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (protect_core_u8, prot_keep_f) protecting protagonist core while letting outer 2-3px rim heal cleanly."""
    h, w = protect_mask_f.shape[:2]
    max_dim = max(h, w)
    if max_dim > 1024:
        scale = 1024.0 / float(max_dim)
        sw = max(32, int(round(w * scale)))
        sh = max(32, int(round(h * scale)))
        work = (cv2.resize((protect_mask_f > 0.5).astype(np.uint8) * 255, (sw, sh), interpolation=cv2.INTER_AREA) > 127).astype(np.uint8) * 255
    else:
        work = (protect_mask_f > 0.5).astype(np.uint8) * 255

    # Erode 3px at 1024px scale so a 2-3px micro-overlap erases passerby fringes right up to protagonist contour
    er_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    core_small = cv2.erode(work, er_k)
    keep_small = 1.0 - np.clip(cv2.GaussianBlur((core_small > 127).astype(np.float32), (7, 7), 0), 0.0, 1.0)
    if max_dim > 1024:
        core_full = (cv2.resize(core_small, (w, h), interpolation=cv2.INTER_LINEAR) > 127).astype(np.uint8) * 255
        keep_full = np.clip(cv2.resize(keep_small, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0).astype(np.float32)
        return core_full, keep_full
    return core_small, keep_small.astype(np.float32)


def _estimate_cluster_is_bokeh(rgb: np.ndarray, comp_mask: np.ndarray) -> bool:
    """Detect whether the masked cluster sits in an out-of-focus bokeh background vs sharp plane."""
    h, w = rgb.shape[:2]
    scale = min(1.0, 768.0 / max(h, w))
    sw, sh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
    gray = cv2.cvtColor(cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    m_small = cv2.resize(comp_mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 127
    if int(np.count_nonzero(m_small)) < 16:
        return False
    img_sharp = float(np.percentile(lap, 95))
    if img_sharp < 20.0:
        return False
    cluster_sharp = float(np.percentile(lap[m_small], 90))
    return cluster_sharp < img_sharp * 0.55


def _prepare_objectclear_canvas(
    roi_rgb: np.ndarray,
    roi_hole_u8: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, int, int, int, int, int, int]:
    """Prepare aspect-preserving ROI canvas capped at 512x768 (proven <= 3.49 GiB VRAM on RTX 2060)."""
    rh, rw = roi_rgb.shape[:2]
    pt = pb = pl = pr = 0
    # Minimally reflect-pad only if aspect ratio exceeds 1.5:1 (guarantees zero squash & <= 512x768)
    if rw > int(round(rh * 1.5)):
        target_h = int(math.ceil(rw / 1.5))
        pt = (target_h - rh) // 2
        pb = target_h - rh - pt
    elif rh > int(round(rw * 1.5)):
        target_w = int(math.ceil(rh / 1.5))
        pl = (target_w - rw) // 2
        pr = target_w - rw - pl

    if pt or pb or pl or pr:
        pad_rgb = cv2.copyMakeBorder(roi_rgb, pt, pb, pl, pr, cv2.BORDER_REFLECT_101)
        pad_m = cv2.copyMakeBorder(roi_hole_u8, pt, pb, pl, pr, cv2.BORDER_REFLECT_101)
    else:
        pad_rgb = roi_rgb
        pad_m = roi_hole_u8

    ph, pw = pad_rgb.shape[:2]
    if ph <= pw:
        nh = 512
        nw = max(512, min(768, int(round(pw * (512.0 / ph) / 64.0)) * 64))
    else:
        nw = 512
        nh = max(512, min(768, int(round(ph * (512.0 / pw) / 64.0)) * 64))

    return pad_rgb, pad_m, nh, nw, pt, pl, ph, pw


def _run_erasediff_roi(
    roi_rgb: np.ndarray,
    roi_hole_u8: np.ndarray,
    *,
    steps: int = DEFAULT_OBJECTCLEAR_STEPS,
    guidance_scale: float = DEFAULT_OBJECTCLEAR_GUIDANCE,
    seed: int = 42,
) -> np.ndarray:
    """Run pure-ORT Official ObjectClear (Cond FP16 + VAE FP16 + UNet INT8-WO) on a single ROI."""
    rh, rw = roi_rgb.shape[:2]
    pad_rgb, pad_m, nh, nw, pt, pl, ph, pw = _prepare_objectclear_canvas(roi_rgb, roi_hole_u8)
    lh, lw = nh // 8, nw // 8

    im_rs = cv2.resize(pad_rgb, (nw, nh), interpolation=cv2.INTER_CUBIC)
    mk_rs = (cv2.resize(pad_m, (nw, nh), interpolation=cv2.INTER_AREA) > 32).astype(np.float32)

    # CRITICAL ObjectClear semantics: VAE encodes UNMASKED full init_image;
    # Cond encodes obj_only = init_image * (mask > 0.5) resized to 224x224!
    init_m11 = np.ascontiguousarray(
        (im_rs.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None],
        dtype=np.float32,
    )
    obj_only = init_m11 * (mk_rs[None, None] > 0.5)
    obj_224 = np.ascontiguousarray(
        np.stack(
            [cv2.resize(obj_only[0, c], (224, 224), interpolation=cv2.INTER_AREA) for c in range(3)],
            axis=0,
        )[None].astype(np.float32)
    )
    mask_lat = (cv2.resize(mk_rs, (lw, lh), interpolation=cv2.INTER_AREA) > 0.05).astype(np.float32)[
        None, None
    ]

    zero_lat = np.zeros((1, 4, lh, lw), dtype=np.float32)
    zero_im = np.zeros((1, 3, nh, nw), dtype=np.float32)

    serialize = pro_model_manager.serialize_heavy_erase_cuda()
    sess_cond = None
    sess_vae = None
    sess_unet = None
    try:
        # Phase 1a: ObjectClear Cond (CLIPImageEncoder + PostfuseModule + baked removal prompt)
        sess_cond = pro_model_manager.require_session("erasediff_cond")
        with pro_model_manager.lock_for("erasediff_cond"):
            pos_ehs, neg_ehs, pos_pool, neg_pool = sess_cond.run(None, {"obj_only_224": obj_224})

        if serialize:
            # Drop local Python ref BEFORE unload_session() so ORT frees VRAM/RAM immediately!
            sess_cond = None
            pro_model_manager.unload_session("erasediff_cond")

        # Phase 1b: Unified VAE Encode (unmasked init_image)
        sess_vae = pro_model_manager.require_session("erasediff_vae")
        with pro_model_manager.lock_for("erasediff_vae"):
            image_latents = sess_vae.run(
                None,
                {
                    "is_encode": np.array(True, dtype=np.bool_),
                    "image": init_m11,
                    "latent": zero_lat,
                },
            )[0].astype(np.float32)

        if serialize:
            sess_vae = None
            pro_model_manager.unload_session("erasediff_vae")
            pro_model_manager.prepare_cuda_headroom(
                keep=("erasediff_unet",),
                min_free_vram_mb=3800,
                force=True,
            )

        # Phase 2: ObjectClear SDXL UNet Per-Channel Weight-Only INT8 (batch=1 sequential CFG=2.5)
        sched = PureNumpyEulerScheduler()
        timesteps = sched.set_timesteps(steps)
        rng = np.random.default_rng(int(seed))
        noise = rng.standard_normal(size=(1, 4, lh, lw), dtype=np.float32)
        latents = (noise * sched.init_noise_sigma).astype(np.float32)

        pos_tid = np.array([[float(nh), float(nw), 0.0, 0.0, float(nh), float(nw)]], dtype=np.float32)
        neg_tid = pos_tid.copy()
        cfg = float(guidance_scale)

        sess_unet = pro_model_manager.require_session("erasediff_unet")
        with pro_model_manager.lock_for("erasediff_unet"):
            for idx, t in enumerate(timesteps):
                t_arr = np.array([float(t)], dtype=np.float32)
                lat_scaled = sched.scale_model_input(latents, idx)
                lat_in = np.concatenate([lat_scaled, mask_lat, image_latents], axis=1).astype(
                    np.float32, copy=False
                )
                eps_uncond = sess_unet.run(
                    None,
                    {
                        "sample": lat_in,
                        "timestep": t_arr,
                        "encoder_hidden_states": neg_ehs,
                        "text_embeds": neg_pool,
                        "time_ids": neg_tid,
                    },
                )[0]
                eps_text = sess_unet.run(
                    None,
                    {
                        "sample": lat_in,
                        "timestep": t_arr,
                        "encoder_hidden_states": pos_ehs,
                        "text_embeds": pos_pool,
                        "time_ids": pos_tid,
                    },
                )[0]
                eps = eps_uncond + cfg * (eps_text - eps_uncond)
                latents = sched.step(eps, idx, latents)

                # Official ObjectClear i==0 latent preservation blending
                if idx == 0 and len(timesteps) > 1:
                    init_proper = sched.add_noise(image_latents, noise, idx + 1)
                    latents = (1.0 - mask_lat) * init_proper + mask_lat * latents

        if serialize:
            sess_unet = None
            pro_model_manager.unload_session("erasediff_unet")
            pro_model_manager.prepare_cuda_headroom(
                keep=("erasediff_vae",),
                min_free_vram_mb=2200,
                force=True,
            )

        # Phase 3: Unified VAE Decode
        sess_vae = pro_model_manager.require_session("erasediff_vae")
        with pro_model_manager.lock_for("erasediff_vae"):
            dec = sess_vae.run(
                None,
                {
                    "is_encode": np.array(False, dtype=np.bool_),
                    "image": zero_im,
                    "latent": np.ascontiguousarray(latents, dtype=np.float32),
                },
            )[0]

        if serialize:
            sess_vae = None
            pro_model_manager.unload_session("erasediff_vae")

        pred_rs = np.clip((dec[0].transpose(1, 2, 0) + 1.0) * 127.5, 0.0, 255.0).astype(np.uint8)
        pred_pad = cv2.resize(pred_rs, (pw, ph), interpolation=cv2.INTER_CUBIC)
        return pred_pad[pt : pt + rh, pl : pl + rw]
    except StrictModelUnavailableError:
        raise
    except Exception as exc:
        from core.device import cuda_free_memory_mib

        free_mb = cuda_free_memory_mib()
        raise StrictModelUnavailableError(
            "erasediff",
            f"ObjectClear ONNX inference failed (free_vram_mb={free_mb}, serialize={serialize}): {exc}",
        ) from exc
    finally:
        sess_cond = None
        sess_vae = None
        sess_unet = None


_DEFAULT_RUN_ERASEDIFF_ROI = _run_erasediff_roi


def _run_erasediff_rois_batched(
    roi_jobs: List[Tuple[np.ndarray, np.ndarray, int]],
    *,
    steps: int = DEFAULT_OBJECTCLEAR_STEPS,
    guidance_scale: float = DEFAULT_OBJECTCLEAR_GUIDANCE,
) -> List[np.ndarray]:
    """Run phase-batched Official ObjectClear across multiple clusters so the 2.45 GiB UNet, Cond,
    and VAE each load into RTX 2060 VRAM strictly ONCE per request instead of N times."""
    if not roi_jobs:
        return []
    if len(roi_jobs) == 1:
        r_rgb, r_hole, r_seed = roi_jobs[0]
        return [_run_erasediff_roi(r_rgb, r_hole, steps=steps, guidance_scale=guidance_scale, seed=r_seed)]

    prepped: List[Dict[str, object]] = []
    for roi_rgb, roi_hole_u8, seed in roi_jobs:
        rh, rw = roi_rgb.shape[:2]
        pad_rgb, pad_m, nh, nw, pt, pl, ph, pw = _prepare_objectclear_canvas(roi_rgb, roi_hole_u8)
        lh, lw = nh // 8, nw // 8
        im_rs = cv2.resize(pad_rgb, (nw, nh), interpolation=cv2.INTER_CUBIC)
        mk_rs = (cv2.resize(pad_m, (nw, nh), interpolation=cv2.INTER_AREA) > 32).astype(np.float32)
        init_m11 = np.ascontiguousarray(
            (im_rs.astype(np.float32) / 127.5 - 1.0).transpose(2, 0, 1)[None],
            dtype=np.float32,
        )
        obj_only = init_m11 * (mk_rs[None, None] > 0.5)
        obj_224 = np.ascontiguousarray(
            np.stack(
                [cv2.resize(obj_only[0, c], (224, 224), interpolation=cv2.INTER_AREA) for c in range(3)],
                axis=0,
            )[None].astype(np.float32)
        )
        mask_lat = (cv2.resize(mk_rs, (lw, lh), interpolation=cv2.INTER_AREA) > 0.05).astype(np.float32)[
            None, None
        ]
        prepped.append(
            {
                "rh": rh,
                "rw": rw,
                "nh": nh,
                "nw": nw,
                "pt": pt,
                "pl": pl,
                "ph": ph,
                "pw": pw,
                "lh": lh,
                "lw": lw,
                "seed": seed,
                "init_m11": init_m11,
                "obj_224": obj_224,
                "mask_lat": mask_lat,
            }
        )

    serialize = pro_model_manager.serialize_heavy_erase_cuda()
    sess_cond = None
    sess_vae = None
    sess_unet = None
    try:
        # Phase 1a: Load ObjectClear Cond ONCE for all clusters
        sess_cond = pro_model_manager.require_session("erasediff_cond")
        conds: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        with pro_model_manager.lock_for("erasediff_cond"):
            for item in prepped:
                pos_ehs, neg_ehs, pos_pool, neg_pool = sess_cond.run(
                    None, {"obj_only_224": item["obj_224"]}
                )
                conds.append((pos_ehs, neg_ehs, pos_pool, neg_pool))
        if serialize:
            sess_cond = None
            pro_model_manager.unload_session("erasediff_cond")

        # Phase 1b: Load Unified VAE ONCE and encode all cluster ROIs
        sess_vae = pro_model_manager.require_session("erasediff_vae")
        enc_latents: List[np.ndarray] = []
        with pro_model_manager.lock_for("erasediff_vae"):
            for item in prepped:
                zero_lat = np.zeros((1, 4, int(item["lh"]), int(item["lw"])), dtype=np.float32)
                img_lat = sess_vae.run(
                    None,
                    {
                        "is_encode": np.array(True, dtype=np.bool_),
                        "image": item["init_m11"],
                        "latent": zero_lat,
                    },
                )[0].astype(np.float32)
                enc_latents.append(img_lat)
        if serialize:
            sess_vae = None
            pro_model_manager.unload_session("erasediff_vae")
            pro_model_manager.prepare_cuda_headroom(
                keep=("erasediff_unet",),
                min_free_vram_mb=3800,
                force=True,
            )

        # Phase 2: Load 2.45 GiB INT8 UNet STRICTLY ONCE and diffuse all clusters back-to-back!
        cfg = float(guidance_scale)
        sess_unet = pro_model_manager.require_session("erasediff_unet")
        out_latents: List[np.ndarray] = []
        with pro_model_manager.lock_for("erasediff_unet"):
            for item, (pos_ehs, neg_ehs, pos_pool, neg_pool), image_latents in zip(
                prepped, conds, enc_latents
            ):
                nh, nw, lh, lw = int(item["nh"]), int(item["nw"]), int(item["lh"]), int(item["lw"])
                mask_lat = item["mask_lat"]
                sched = PureNumpyEulerScheduler()
                timesteps = sched.set_timesteps(steps)
                rng = np.random.default_rng(int(item["seed"]))
                noise = rng.standard_normal(size=(1, 4, lh, lw), dtype=np.float32)
                latents = (noise * sched.init_noise_sigma).astype(np.float32)
                pos_tid = np.array(
                    [[float(nh), float(nw), 0.0, 0.0, float(nh), float(nw)]], dtype=np.float32
                )
                neg_tid = pos_tid.copy()

                for idx, t in enumerate(timesteps):
                    t_arr = np.array([float(t)], dtype=np.float32)
                    lat_scaled = sched.scale_model_input(latents, idx)
                    lat_in = np.concatenate([lat_scaled, mask_lat, image_latents], axis=1).astype(
                        np.float32, copy=False
                    )
                    eps_uncond = sess_unet.run(
                        None,
                        {
                            "sample": lat_in,
                            "timestep": t_arr,
                            "encoder_hidden_states": neg_ehs,
                            "text_embeds": neg_pool,
                            "time_ids": neg_tid,
                        },
                    )[0]
                    eps_text = sess_unet.run(
                        None,
                        {
                            "sample": lat_in,
                            "timestep": t_arr,
                            "encoder_hidden_states": pos_ehs,
                            "text_embeds": pos_pool,
                            "time_ids": pos_tid,
                        },
                    )[0]
                    eps = eps_uncond + cfg * (eps_text - eps_uncond)
                    latents = sched.step(eps, idx, latents)
                    if idx == 0 and len(timesteps) > 1:
                        init_proper = sched.add_noise(image_latents, noise, idx + 1)
                        latents = (1.0 - mask_lat) * init_proper + mask_lat * latents

                out_latents.append(latents)

        if serialize:
            sess_unet = None
            pro_model_manager.unload_session("erasediff_unet")
            pro_model_manager.prepare_cuda_headroom(
                keep=("erasediff_vae",),
                min_free_vram_mb=2200,
                force=True,
            )

        # Phase 3: Load Unified VAE ONCE and decode all clusters
        sess_vae = pro_model_manager.require_session("erasediff_vae")
        preds: List[np.ndarray] = []
        with pro_model_manager.lock_for("erasediff_vae"):
            for item, latents in zip(prepped, out_latents):
                nh, nw = int(item["nh"]), int(item["nw"])
                zero_im = np.zeros((1, 3, nh, nw), dtype=np.float32)
                dec = sess_vae.run(
                    None,
                    {
                        "is_encode": np.array(False, dtype=np.bool_),
                        "image": zero_im,
                        "latent": np.ascontiguousarray(latents, dtype=np.float32),
                    },
                )[0]
                pred_rs = np.clip((dec[0].transpose(1, 2, 0) + 1.0) * 127.5, 0.0, 255.0).astype(
                    np.uint8
                )
                pred_pad = cv2.resize(
                    pred_rs, (int(item["pw"]), int(item["ph"])), interpolation=cv2.INTER_CUBIC
                )
                pt, pl, rh, rw = int(item["pt"]), int(item["pl"]), int(item["rh"]), int(item["rw"])
                preds.append(pred_pad[pt : pt + rh, pl : pl + rw])
        if serialize:
            sess_vae = None
            pro_model_manager.unload_session("erasediff_vae")
        return preds
    except StrictModelUnavailableError:
        raise
    except Exception as exc:
        from core.device import cuda_free_memory_mib

        free_mb = cuda_free_memory_mib()
        raise StrictModelUnavailableError(
            "erasediff",
            f"ObjectClear batched ONNX inference failed (free_vram_mb={free_mb}, serialize={serialize}): {exc}",
        ) from exc
    finally:
        sess_cond = None
        sess_vae = None
        sess_unet = None


def resolve_objectclear_steps(steps: Optional[int] = None) -> int:
    if steps is not None:
        return max(6, min(25, int(steps)))
    raw = ceivi_env_int("OBJECTCLEAR_STEPS", 0)
    if raw <= 0:
        raw = ceivi_env_int("ERASEDIFF_STEPS", DEFAULT_OBJECTCLEAR_STEPS)
    return max(6, min(25, int(raw)))


def run_seamless_inpaint(
    rgb: np.ndarray,
    mask_f: np.ndarray,
    *,
    steps: Optional[int] = None,
    seed: int = 42,
    protect_mask_f: Optional[np.ndarray] = None,
    return_effective_alpha: bool = False,
) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
    """Remove painted/selected regions using pure-ORT Official ObjectClear with per-cluster ROI cropping.

    Guarantees:
      - Zero legacy SD1.5-LCM / MI-GAN / LaMa / OpenCV fallback.
      - Spatially separated objects are cropped & removed independently at native resolution.
      - Resolution-invariant crowd gap closing & bokeh halo dilation (identical coverage from 1K to 4K!).
      - Optional protagonist core protection prevents dilated halos from encroaching on protected subjects.
      - Strictly 0 changed pixels outside the single-pass effective alpha support.
    """
    h, w = rgb.shape[:2]
    mask_bin = (mask_f > 0.12).astype(np.uint8) * 255
    eff_alpha_full = np.zeros((h, w), dtype=np.float32)
    if np.count_nonzero(mask_bin) == 0:
        empty_u8 = np.zeros((h, w), dtype=np.uint8)
        return (rgb.copy(), empty_u8) if return_effective_alpha else rgb.copy()

    eff_steps = resolve_objectclear_steps(steps)
    clusters = cluster_mask_components(mask_bin, merge_gap_ratio=0.20, min_area=12)
    if not clusters:
        empty_u8 = np.zeros((h, w), dtype=np.uint8)
        return (rgb.copy(), empty_u8) if return_effective_alpha else rgb.copy()

    protect_core_u8: Optional[np.ndarray] = None
    prot_keep_full: Optional[np.ndarray] = None
    if protect_mask_f is not None and protect_mask_f.shape[:2] == (h, w) and np.any(protect_mask_f > 0.5):
        # Never protect pixels the user explicitly included inside the raw erase mask
        prot_clean = np.where(mask_bin > 127, 0.0, protect_mask_f).astype(np.float32)
        if np.any(prot_clean > 0.5):
            protect_core_u8, prot_keep_full = _build_protect_core_and_keep(prot_clean)

    res_scale = max(1.0, min(4.0, float(max(h, w)) / 1024.0))
    out = rgb.copy()
    serialize = pro_model_manager.serialize_heavy_erase_cuda()
    if serialize:
        pro_model_manager.prepare_cuda_headroom(
            keep=("erasediff_cond",),
            min_free_vram_mb=2400,
            force=True,
        )
    try:
        prepared_clusters: List[Dict[str, object]] = []
        for cluster_idx, (x1, y1, x2, y2, comp_mask) in enumerate(clusters):
            span = max(x2 - x1, y2 - y1, 48)
            span_1024 = float(span) / res_scale
            is_bokeh = _estimate_cluster_is_bokeh(out, comp_mask)

            # 1 & 2. Resolution-invariant crowd gap closing + bokeh-aware halo dilation (1K..4K consistent!)
            close_r_1024 = max(6, min(22, int(round(span_1024 * (0.065 if is_bokeh else 0.04)))))
            if is_bokeh:
                dilate_r_1024 = max(12, min(28, int(round(span_1024 * 0.065))))
            else:
                dilate_r_1024 = max(7, min(18, int(round(span_1024 * 0.04))))

            hole_bin = _prepare_cluster_hole_res_invariant(comp_mask, close_r_1024, dilate_r_1024)
            if protect_core_u8 is not None:
                hole_bin = np.where(protect_core_u8 > 127, 0, hole_bin).astype(np.uint8)

            ys, xs = np.where(hole_bin > 127)
            if ys.size == 0:
                continue
            rx1, ry1, rx2, ry2 = crop_roi_proportional(
                h,
                w,
                int(xs.min()),
                int(ys.min()),
                int(xs.max()),
                int(ys.max()),
                min_pad=int(round(96 * res_scale)),
            )
            prepared_clusters.append(
                {
                    "rx1": rx1,
                    "ry1": ry1,
                    "rx2": rx2,
                    "ry2": ry2,
                    "roi_rgb": out[ry1:ry2, rx1:rx2],
                    "roi_hole": hole_bin[ry1:ry2, rx1:rx2],
                    "seed": seed + cluster_idx,
                }
            )

        if prepared_clusters:
            # Phase-batch multi-cluster runs so the 2.45 GiB UNet loads STRICTLY ONCE!
            if len(prepared_clusters) > 1 and _run_erasediff_roi is _DEFAULT_RUN_ERASEDIFF_ROI:
                preds = _run_erasediff_rois_batched(
                    [(c["roi_rgb"], c["roi_hole"], int(c["seed"])) for c in prepared_clusters],
                    steps=eff_steps,
                )
            else:
                preds = [
                    _run_erasediff_roi(
                        c["roi_rgb"], c["roi_hole"], steps=eff_steps, seed=int(c["seed"])
                    )
                    for c in prepared_clusters
                ]

            for c, pred in zip(prepared_clusters, preds):
                rx1, ry1, rx2, ry2 = int(c["rx1"]), int(c["ry1"]), int(c["rx2"]), int(c["ry2"])
                roi_rgb = out[ry1:ry2, rx1:rx2]
                roi_hole = c["roi_hole"]
                rh, rw = roi_rgb.shape[:2]
                feather_r = max(
                    int(round(5 * res_scale)),
                    min(int(round(15 * res_scale)), int(round(max(rh, rw) * 0.022))),
                )
                alpha_2d = build_effective_alpha(roi_hole, feather_r)
                if prot_keep_full is not None:
                    alpha_2d = alpha_2d * prot_keep_full[ry1:ry2, rx1:rx2]
                    alpha_2d = np.where(alpha_2d >= (1.0 / 255.0), alpha_2d, 0.0).astype(np.float32)

                # Tight-bbox masked zero-drift composite: only touches pixels where alpha > 0.0
                # (avoids allocating ~1.2 GB of full-4K-ROI float32 temporaries & saves ~2s on 4K!)
                ys_a, xs_a = np.nonzero(alpha_2d > 0.0)
                if ys_a.size > 0:
                    by0, by1 = int(ys_a.min()), int(ys_a.max()) + 1
                    bx0, bx1 = int(xs_a.min()), int(xs_a.max()) + 1
                    a_sub = alpha_2d[by0:by1, bx0:bx1]
                    m = a_sub > 0.0
                    roi_sub = roi_rgb[by0:by1, bx0:bx1]
                    pred_sub = pred[by0:by1, bx0:bx1]
                    a_m = a_sub[m][:, None]
                    roi_sub[m] = np.clip(
                        np.round(
                            roi_sub[m].astype(np.float32) * (1.0 - a_m)
                            + pred_sub[m].astype(np.float32) * a_m
                        ),
                        0.0,
                        255.0,
                    ).astype(np.uint8)
                    eff_sub = eff_alpha_full[ry1 + by0 : ry1 + by1, rx1 + bx0 : rx1 + bx1]
                    np.maximum(eff_sub, a_sub, out=eff_sub)
    finally:
        if serialize:
            pro_model_manager.unload_session("erasediff_cond")
            pro_model_manager.unload_session("erasediff_unet")
            pro_model_manager.unload_session("erasediff_vae")

    if return_effective_alpha:
        eff_u8 = np.clip(np.round(eff_alpha_full * 255.0), 0, 255).astype(np.uint8)
        return out, eff_u8
    return out
