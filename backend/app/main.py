"""PixCake Web Studio — FastAPI Backend & L2 Open-Source AI Vision Engine.

All 11 API routes are 100% aligned with `frontend/src/types/recipe.ts` and `aiClient.ts`.
Supports automatic CUDA (Linux RTX 2060 6GB VRAM safe) & CPU execution via `core/device.py`.
"""

from __future__ import annotations

import io
import logging
import mimetypes
import time
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.admission import AdmissionRejected, admission_controller
from app.algorithms.clothing import run_clothing_dewrinkle
from app.algorithms.color_ai import compute_auto_color, compute_color_match_lut
from app.algorithms.deltas import (
    generate_blemish_delta,
    generate_clean_bg_plate,
    generate_neutral_gray_delta,
    generate_wrinkle_delta,
)
from app.algorithms.enhance import run_ai_enhance
from app.algorithms.inpaint import run_seamless_inpaint
from app.algorithms.matting import compute_portrait_matting, run_best_portrait_alpha
from app.algorithms.portrait import (
    build_semantic_masks,
    detect_faces_and_poses,
    segment_selfie_multiclass,
)
from app.algorithms.pure_bg import run_pure_bg_clean
from app.algorithms.raw_decode import decode_raw_or_image
from app.auth import auth_guard
from app.cache_store import cache_store, sha256_bytes
from app.config import (
    CACHE_DIR,
    FRONTEND_DIST_DIR,
    MAX_ANALYSIS_LONG_EDGE,
)
from app.image_utils import decode_image_bytes, decode_mask_bytes, resize_long_edge
from app.job_queue import ProgressCallback, job_manager
from core.device import DEVICE_INFO, required_model_names_for_device
from core.model_manager import StrictModelUnavailableError, model_manager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("pixcake.api")

APP_VERSION = "2.9.0"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info(
        "Starting PixCake Web Studio backend (%s, strict_no_fallback=%s) on device=%s (%s, VRAM cap=%dMB, CPU RAM cap=%dMB, matting=%s, face_parsing=%s, pose=%s, inpaint=%s, auth=%s, max_heavy=%d, max_jobs=%d, max_inflight_mb=%0.1f)",
        APP_VERSION,
        DEVICE_INFO.strict_no_fallback,
        DEVICE_INFO.device,
        DEVICE_INFO.gpu_name,
        DEVICE_INFO.vram_limit_mb,
        DEVICE_INFO.cpu_ram_limit_mb,
        DEVICE_INFO.matting_engine,
        DEVICE_INFO.face_parsing_engine,
        DEVICE_INFO.pose_engine,
        DEVICE_INFO.inpaint_engine,
        auth_guard.mode(),
        admission_controller.max_concurrent_heavy,
        admission_controller.max_queued_jobs,
        admission_controller.max_inflight_upload_bytes / (1024 * 1024),
    )
    model_manager.warmup_resident_models()
    yield
    logger.info("Shutting down PixCake Web Studio jobs & models cleanly...")
    job_manager.shutdown()
    model_manager.shutdown()


app = FastAPI(
    title="PixCake Web Studio L2 AI Engine",
    version=APP_VERSION,
    lifespan=lifespan,
)


@app.exception_handler(StrictModelUnavailableError)
async def strict_model_unavailable_handler(
    _request: Request, exc: StrictModelUnavailableError
) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": str(exc),
            "code": "model_unavailable",
            "model": exc.model_name,
            "retryable": False,
        },
        headers={"Cache-Control": "no-store"},
    )


@app.exception_handler(AdmissionRejected)
async def admission_rejected_handler(_request: Request, exc: AdmissionRejected) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.message,
            "code": exc.code,
            "retryable": exc.retryable,
            "retryAfterSec": exc.retry_after_sec,
        },
        headers=dict(exc.headers or {}),
    )


# Allow local dev (Vite :5173) and LAN/Cloudflare Tunnel deployment
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_cache_headers(request: Request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/api/cache/"):
        if auth_guard.is_enabled():
            # Never allow shared CDNs/proxies to cache authenticated user artifacts
            response.headers["Cache-Control"] = "private, max-age=3600"
        else:
            response.headers.setdefault("Cache-Control", "public, max-age=86400")
    return response


@app.middleware("http")
async def enforce_fail_closed_auth(request: Request, call_next):
    """Fail-closed authentication gate covering ALL /api/* (including /api/jobs/* & /api/cache/*)."""
    if auth_guard.requires_auth(request.url.path):
        auth_res = auth_guard.authenticate_request(request)
        if not auth_res.authenticated:
            code = "auth_required" if auth_res.status_code == 401 else "auth_misconfigured"
            return JSONResponse(
                status_code=auth_res.status_code,
                content={
                    "detail": auth_res.reason,
                    "code": code,
                    "retryable": False,
                },
                headers={"Cache-Control": "no-store"},
            )
        request.state.auth = auth_res
    else:
        request.state.auth = None
    return await call_next(request)


# Serve generated masks, delta maps, matting plates, and RAW proxies from /api/cache
CACHE_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/api/cache", StaticFiles(directory=str(CACHE_DIR)), name="api_cache")


# ---------------------------------------------------------------------------
# 1. GET /api/health & /api/healthz (always non-blocking & probe-accessible)
# ---------------------------------------------------------------------------
@app.get("/api/health")
@app.get("/api/healthz")
async def health_check(request: Request) -> Dict[str, Any]:
    model_manager.unload_idle_heavy_models()
    os_models = model_manager.open_source_models_report()
    models_by_name = {m["name"]: m for m in os_models}
    required_models = list(required_model_names_for_device(DEVICE_INFO))
    missing_required = [
        name for name in required_models if not models_by_name.get(name, {}).get("weightPresent", False)
    ]
    resident_loaded = any(m["loaded"] and m["resident"] for m in os_models)
    status_str = "ok" if (resident_loaded and not missing_required) else "degraded"

    if auth_guard.is_enabled():
        auth_res = auth_guard.authenticate_request(request)
        if not auth_res.authenticated:
            return {
                "status": status_str,
                "version": APP_VERSION,
                "authMode": auth_guard.mode(),
                "authConfigured": auth_guard.is_configured(),
            }

    models_summary: Dict[str, Any] = {
        m["name"]: (m["provider"] if m["loaded"] else False) for m in os_models
    }
    return {
        "status": status_str,
        "version": APP_VERSION,
        "authMode": auth_guard.mode(),
        "authConfigured": auth_guard.is_configured(),
        "models": models_summary,
        "cacheStats": cache_store.stats(),
        # Hardware & strict no-fallback telemetry
        "device": DEVICE_INFO.device,
        "gpu_name": DEVICE_INFO.gpu_name,
        "vram_limit_mb": DEVICE_INFO.vram_limit_mb,
        "cpu_ram_limit_mb": DEVICE_INFO.cpu_ram_limit_mb,
        "strict_no_fallback": DEVICE_INFO.strict_no_fallback,
        "required_models": required_models,
        "missing_required_models": missing_required,
        "matting_engine": DEVICE_INFO.matting_engine,
        "face_parsing_engine": DEVICE_INFO.face_parsing_engine,
        "pose_engine": DEVICE_INFO.pose_engine,
        "inpaint_engine": DEVICE_INFO.inpaint_engine,
        "unload_heavy_after_use": DEVICE_INFO.unload_heavy_after_use,
        "estimated_active_vram_mb": model_manager.current_estimated_vram_mb(),
        "rss_mb": model_manager.current_rss_mb(),
        "active_jobs": job_manager.active_count(),
        "admission": admission_controller.stats(job_manager.active_count()),
        "open_source_models": os_models,
    }


def _portrait_hash(raw_bytes: bytes) -> str:
    prefix = (
        f"analyze_v6_strict_{DEVICE_INFO.matting_engine}_{DEVICE_INFO.face_parsing_engine}_{DEVICE_INFO.pose_engine}:"
    ).encode("utf-8")
    return sha256_bytes(prefix, raw_bytes)


def _run_portrait_analysis_pipeline(
    raw_bytes: bytes,
    photo_hash: str,
    progress_cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()

    def _step(stage: str, label: str, pct: int) -> None:
        if progress_cb is not None:
            progress_cb(stage, label, pct)

    cached = cache_store.get_json(f"portrait_{photo_hash}")
    if cached is not None:
        cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return cached

    _step("decoding", "解析图像与色彩空间…", 12)
    rgb_orig, orig_w, orig_h = decode_image_bytes(raw_bytes)
    work_rgb, _ = resize_long_edge(rgb_orig, MAX_ANALYSIS_LONG_EDGE)

    _step("segmentation", "发丝级抠图与人像基础分割…", 26)
    seg = segment_selfie_multiclass(work_rgb)
    best_alpha, alpha_source = run_best_portrait_alpha(work_rgb, seg=seg)

    _step("landmarks", "478 点人脸与多人全身骨骼识别…", 42)
    faces, pose, all_poses = detect_faces_and_poses(work_rgb, hair_mask=seg["hair"])

    _step("face_parsing", "512px EasyPortrait 精细五官解析…", 54)
    masks_f = build_semantic_masks(
        work_rgb,
        faces,
        modnet_alpha=best_alpha,
        precomputed_seg=seg,
        alpha_source=alpha_source,
    )

    _step("abpn_skin", "ABPN 神经中性灰磨皮生成…", 66)
    neutral_gray = generate_neutral_gray_delta(work_rgb, masks_f, faces)

    _step("abpn_blemish", "神经局部祛痘祛斑与祛纹…", 78)
    blemish_rgb = generate_blemish_delta(work_rgb, masks_f, faces, neutral_gray_u8=neutral_gray)
    wrinkle_rgb = generate_wrinkle_delta(work_rgb, masks_f, faces)

    _step("clean_bg", "神经防畸变背景底板重建…", 88)
    clean_bg = generate_clean_bg_plate(work_rgb, masks_f["person"])

    _step("saving", "写入缓存与纹理打包…", 95)
    ns = f"portrait_{photo_hash}"
    mask_urls: Dict[str, str] = {}
    for m_key, m_arr in masks_f.items():
        m_u8 = np.clip(np.round(m_arr * 255.0), 0, 255).astype(np.uint8)
        mask_urls[m_key] = cache_store.save_mask_png(ns, f"mask_{m_key}", m_u8)

    neutral_url = cache_store.save_rgb_png(ns, "delta_neutral_gray", neutral_gray)
    blemish_url = cache_store.save_rgb_jpg(ns, "delta_blemish", blemish_rgb, quality=94)
    wrinkle_url = cache_store.save_rgb_jpg(ns, "delta_wrinkle", wrinkle_rgb, quality=94)
    clean_bg_url = cache_store.save_rgb_jpg(ns, "clean_bg_plate", clean_bg, quality=92)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload: Dict[str, Any] = {
        "photoHash": photo_hash,
        "width": orig_w,
        "height": orig_h,
        "faces": faces,
        "pose": pose,
        "poses": all_poses,
        "masks": mask_urls,
        "deltas": {
            "neutralGrayDelta": neutral_url,
            "blemishDelta": blemish_url,
            "wrinkleDelta": wrinkle_url,
        },
        "cleanBgPlate": clean_bg_url,
        "timingMs": elapsed_ms,
    }
    cache_store.set_json(ns, payload)
    return payload


# ---------------------------------------------------------------------------
# 2. POST /api/analyze/portrait (sync) & Async Job Routes (Cloudflare-safe!)
# ---------------------------------------------------------------------------
@app.post("/api/analyze/portrait")
def analyze_portrait(image: UploadFile = File(...)) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with admission_controller.byte_reservation() as res:
        raw_bytes = admission_controller.read_bounded_upload(image, res)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty image upload")

        photo_hash = _portrait_hash(raw_bytes)
        cached = cache_store.get_json(f"portrait_{photo_hash}")
        if cached is not None:
            cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return cached

        with admission_controller.heavy_slot(extra_active=job_manager.running_count()):
            try:
                return _run_portrait_analysis_pipeline(raw_bytes, photo_hash)
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Portrait analysis failed: {exc}") from exc


@app.post("/api/analyze/portrait/jobs")
def submit_analyze_portrait_job(image: UploadFile = File(...)) -> JSONResponse:
    """Async job submission for public HTTPS / Cloudflare Tunnel / Traefik paths.

    Returns 200 with completed payload immediately on cache hit, or 202 Accepted in <50ms
    with a pollable jobId so slow CPU inference never triggers a 524/504 gateway timeout.
    Enforces hard admission caps on active/queued jobs and aggregate in-flight upload bytes
    while preserving duplicate-submission deduplication even when saturated.
    """
    t0 = time.perf_counter()
    with admission_controller.byte_reservation() as res:
        raw_bytes = admission_controller.read_bounded_upload(image, res)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty image upload")

        photo_hash = _portrait_hash(raw_bytes)

        # Preserve duplicate submission coalescing even when queue is saturated
        existing = job_manager.get_active_by_key(photo_hash)
        if existing is not None:
            return JSONResponse(status_code=202, content=existing)

        cached = cache_store.get_json(f"portrait_{photo_hash}")
        if cached is not None:
            cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
            job_data = job_manager.submit_completed("analyze_portrait", photo_hash, cached)
            return JSONResponse(status_code=200, content=job_data)

        # Validate image header quickly before queueing
        try:
            decode_image_bytes(raw_bytes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image format: {exc}") from exc

        job_data, is_new = job_manager.submit(
            kind="analyze_portrait",
            dedupe_key=photo_hash,
            fn=lambda cb: _run_portrait_analysis_pipeline(raw_bytes, photo_hash, progress_cb=cb),
            reserved_bytes=res.reserved_bytes,
        )
        if is_new:
            res.transfer_out()
        return JSONResponse(status_code=202, content=job_data)


@app.get("/api/jobs/{job_id}")
async def get_job_status(job_id: str) -> Dict[str, Any]:
    job_data = job_manager.get(job_id)
    if job_data is None:
        raise HTTPException(status_code=404, detail=f"Job not found or expired: {job_id}")
    return job_data


# ---------------------------------------------------------------------------
# 3. POST /api/matting
# ---------------------------------------------------------------------------
@app.post("/api/matting")
def matting_endpoint(image: UploadFile = File(...)) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with admission_controller.byte_reservation() as res:
        raw_bytes = admission_controller.read_bounded_upload(image, res)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty image upload")

        prefix = f"matting_v4_{DEVICE_INFO.matting_engine}:".encode("utf-8")
        photo_hash = sha256_bytes(prefix, raw_bytes)
        ns = f"matting_{photo_hash}"
        cached = cache_store.get_json(ns)
        if cached is not None:
            cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return cached

        with admission_controller.heavy_slot(extra_active=job_manager.running_count()):
            try:
                rgb_orig, _, _ = decode_image_bytes(raw_bytes)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

            work_rgb, _ = resize_long_edge(rgb_orig, MAX_ANALYSIS_LONG_EDGE)
            seg = segment_selfie_multiclass(work_rgb)
            alpha_u8, decontam_rgb = compute_portrait_matting(work_rgb, seg=seg)

            alpha_url = cache_store.save_mask_png(ns, "alpha_matte", alpha_u8)
            fg_url = cache_store.save_rgb_jpg(ns, "decontaminated_fg", decontam_rgb, quality=93)

            payload = {
                "photoHash": photo_hash,
                "alphaMatteUrl": alpha_url,
                "decontaminatedFgUrl": fg_url,
                "timingMs": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            cache_store.set_json(ns, payload)
            return payload


# ---------------------------------------------------------------------------
# 4. POST /api/inpaint
# ---------------------------------------------------------------------------
@app.post("/api/inpaint")
def inpaint_endpoint(
    image: UploadFile = File(...),
    mask: UploadFile = File(...),
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with admission_controller.byte_reservation() as res:
        img_bytes = admission_controller.read_bounded_upload(image, res)
        mask_bytes = admission_controller.read_bounded_upload(mask, res)
        if not img_bytes or not mask_bytes:
            raise HTTPException(status_code=400, detail="Both image and mask files are required")

        combo_hash = sha256_bytes(b"inpaint_v3_lama:", img_bytes, b"::mask::", mask_bytes)
        ns = f"inpaint_{combo_hash}"
        cached = cache_store.get_json(ns)
        if cached is not None:
            cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return cached

        with admission_controller.heavy_slot(extra_active=job_manager.running_count()):
            try:
                rgb_orig, _, _ = decode_image_bytes(img_bytes)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

            work_rgb, _ = resize_long_edge(rgb_orig, MAX_ANALYSIS_LONG_EDGE)
            wh, ww = work_rgb.shape[:2]

            try:
                mask_f = decode_mask_bytes(mask_bytes, target_w=ww, target_h=wh)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid mask image: {exc}") from exc

            repaired = run_seamless_inpaint(work_rgb, mask_f)
            res_url = cache_store.save_rgb_jpg(ns, "inpaint_result", repaired, quality=94)

            payload = {
                "photoHash": combo_hash,
                "resultUrl": res_url,
                "timingMs": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            cache_store.set_json(ns, payload)
            return payload


# ---------------------------------------------------------------------------
# 5. POST /api/clothing-dewrinkle
# ---------------------------------------------------------------------------
@app.post("/api/clothing-dewrinkle")
def clothing_dewrinkle_endpoint(
    image: UploadFile = File(...),
    clothes_mask: Optional[UploadFile] = File(default=None),
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with admission_controller.byte_reservation() as res:
        img_bytes = admission_controller.read_bounded_upload(image, res)
        if not img_bytes:
            raise HTTPException(status_code=400, detail="Empty image upload")

        mask_bytes = (
            admission_controller.read_bounded_upload(clothes_mask, res)
            if clothes_mask is not None
            else b""
        )
        photo_hash = sha256_bytes(b"cloth_v2:", img_bytes, mask_bytes)
        ns = f"cloth_{photo_hash}"
        cached = cache_store.get_json(ns)
        if cached is not None:
            cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return cached

        with admission_controller.heavy_slot(extra_active=job_manager.running_count()):
            try:
                rgb_orig, _, _ = decode_image_bytes(img_bytes)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

            work_rgb, _ = resize_long_edge(rgb_orig, MAX_ANALYSIS_LONG_EDGE)
            wh, ww = work_rgb.shape[:2]

            mask_f = None
            if mask_bytes:
                try:
                    mask_f = decode_mask_bytes(mask_bytes, target_w=ww, target_h=wh)
                except Exception:
                    mask_f = None

            dewrinkled = run_clothing_dewrinkle(work_rgb, clothes_mask=mask_f)
            res_url = cache_store.save_rgb_jpg(ns, "cloth_dewrinkle", dewrinkled, quality=94)

            payload = {
                "photoHash": photo_hash,
                "resultUrl": res_url,
                "timingMs": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            cache_store.set_json(ns, payload)
            return payload


# ---------------------------------------------------------------------------
# 6. POST /api/pure-bg-clean
# ---------------------------------------------------------------------------
@app.post("/api/pure-bg-clean")
def pure_bg_clean_endpoint(
    image: UploadFile = File(...),
    person_mask: Optional[UploadFile] = File(default=None),
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with admission_controller.byte_reservation() as res:
        img_bytes = admission_controller.read_bounded_upload(image, res)
        if not img_bytes:
            raise HTTPException(status_code=400, detail="Empty image upload")

        mask_bytes = (
            admission_controller.read_bounded_upload(person_mask, res)
            if person_mask is not None
            else b""
        )
        photo_hash = sha256_bytes(b"purebg_v2:", img_bytes, mask_bytes)
        ns = f"purebg_{photo_hash}"
        cached = cache_store.get_json(ns)
        if cached is not None:
            cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return cached

        with admission_controller.heavy_slot(extra_active=job_manager.running_count()):
            try:
                rgb_orig, _, _ = decode_image_bytes(img_bytes)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

            work_rgb, _ = resize_long_edge(rgb_orig, MAX_ANALYSIS_LONG_EDGE)
            wh, ww = work_rgb.shape[:2]

            mask_f = None
            if mask_bytes:
                try:
                    mask_f = decode_mask_bytes(mask_bytes, target_w=ww, target_h=wh)
                except Exception:
                    mask_f = None

            cleaned = run_pure_bg_clean(work_rgb, person_mask=mask_f)
            res_url = cache_store.save_rgb_jpg(ns, "pure_bg_clean", cleaned, quality=94)

            payload = {
                "photoHash": photo_hash,
                "resultUrl": res_url,
                "timingMs": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            cache_store.set_json(ns, payload)
            return payload


# ---------------------------------------------------------------------------
# 7. POST /api/color-match
# ---------------------------------------------------------------------------
@app.post("/api/color-match")
def color_match_endpoint(
    target: UploadFile = File(...),
    reference: UploadFile = File(...),
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with admission_controller.byte_reservation() as res:
        target_bytes = admission_controller.read_bounded_upload(target, res)
        ref_bytes = admission_controller.read_bounded_upload(reference, res)
        if not target_bytes or not ref_bytes:
            raise HTTPException(status_code=400, detail="Both target and reference images are required")

        target_hash = sha256_bytes(b"tgt:", target_bytes)
        ref_hash = sha256_bytes(b"ref:", ref_bytes)
        ns = f"colormatch_{target_hash[:16]}_{ref_hash[:16]}"
        cached = cache_store.get_json(ns)
        if cached is not None:
            cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return cached

        with admission_controller.heavy_slot(extra_active=job_manager.running_count()):
            try:
                target_rgb, _, _ = decode_image_bytes(target_bytes)
                ref_rgb, _, _ = decode_image_bytes(ref_bytes)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid image upload: {exc}") from exc

            lut_data_url, suggested = compute_color_match_lut(target_rgb, ref_rgb)

            payload = {
                "photoHash": target_hash,
                "refHash": ref_hash,
                "lutDataUrl": lut_data_url,
                "suggestedParams": suggested,
                "timingMs": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            cache_store.set_json(ns, payload)
            return payload


# ---------------------------------------------------------------------------
# 8. POST /api/auto-color
# ---------------------------------------------------------------------------
@app.post("/api/auto-color")
def auto_color_endpoint(image: UploadFile = File(...)) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with admission_controller.byte_reservation() as res:
        raw_bytes = admission_controller.read_bounded_upload(image, res)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty image upload")

        photo_hash = sha256_bytes(b"autocolor_v2:", raw_bytes)
        ns = f"autocolor_{photo_hash}"
        cached = cache_store.get_json(ns)
        if cached is not None:
            cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return cached

        with admission_controller.heavy_slot(extra_active=job_manager.running_count()):
            try:
                rgb_orig, _, _ = decode_image_bytes(raw_bytes)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

            params = compute_auto_color(rgb_orig)
            payload = {
                "photoHash": photo_hash,
                **params,
                "timingMs": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            cache_store.set_json(ns, payload)
            return payload


# ---------------------------------------------------------------------------
# 9. POST /api/enhance
# ---------------------------------------------------------------------------
@app.post("/api/enhance")
def enhance_endpoint(image: UploadFile = File(...)) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with admission_controller.byte_reservation() as res:
        raw_bytes = admission_controller.read_bounded_upload(image, res)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty image upload")

        photo_hash = sha256_bytes(b"enhance_v2:", raw_bytes)
        ns = f"enhance_{photo_hash}"
        cached = cache_store.get_json(ns)
        if cached is not None:
            cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return cached

        with admission_controller.heavy_slot(extra_active=job_manager.running_count()):
            try:
                rgb_orig, _, _ = decode_image_bytes(raw_bytes)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

            work_rgb, _ = resize_long_edge(rgb_orig, MAX_ANALYSIS_LONG_EDGE)
            enhanced = run_ai_enhance(work_rgb)
            res_url = cache_store.save_rgb_jpg(ns, "enhance_result", enhanced, quality=94)

            payload = {
                "photoHash": photo_hash,
                "resultUrl": res_url,
                "timingMs": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            cache_store.set_json(ns, payload)
            return payload


# ---------------------------------------------------------------------------
# 10. POST /api/decode-raw
# ---------------------------------------------------------------------------
@app.post("/api/decode-raw")
def decode_raw_endpoint(image: UploadFile = File(...)) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with admission_controller.byte_reservation() as res:
        raw_bytes = admission_controller.read_bounded_upload(image, res)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty file upload")

        filename = image.filename or "photo.jpg"
        photo_hash = sha256_bytes(b"raw_v2:", raw_bytes)
        ns = f"raw_{photo_hash}"
        cached = cache_store.get_json(ns)
        if cached is not None:
            cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return cached

        with admission_controller.heavy_slot(extra_active=job_manager.running_count()):
            try:
                proxy_rgb, orig_w, orig_h, exif = decode_raw_or_image(raw_bytes, filename=filename)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Failed to decode RAW/image: {exc}") from exc

            proxy_url = cache_store.save_rgb_jpg(ns, "raw_proxy", proxy_rgb, quality=94)
            payload = {
                "photoHash": photo_hash,
                "proxyUrl": proxy_url,
                "width": orig_w,
                "height": orig_h,
                "exif": exif,
                "timingMs": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            cache_store.set_json(ns, payload)
            return payload


# ---------------------------------------------------------------------------
# 11. POST /api/export/batch-zip
# ---------------------------------------------------------------------------
@app.post("/api/export/batch-zip")
def export_batch_zip(files: List[UploadFile] = File(...)) -> Response:
    if not files:
        raise HTTPException(status_code=400, detail="No files provided for ZIP export")

    with admission_controller.byte_reservation() as res:
        with admission_controller.heavy_slot(extra_active=job_manager.running_count()):
            buf = io.BytesIO()
            seen_names: Dict[str, int] = {}
            with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                for idx, up in enumerate(files):
                    raw_name = Path(up.filename or f"export_{idx + 1}.jpg").name
                    if raw_name in seen_names:
                        seen_names[raw_name] += 1
                        stem = Path(raw_name).stem
                        suf = Path(raw_name).suffix or ".jpg"
                        arc_name = f"{stem}_{seen_names[raw_name]}{suf}"
                    else:
                        seen_names[raw_name] = 0
                        arc_name = raw_name
                    content = admission_controller.read_bounded_upload(up, res)
                    zf.writestr(arc_name, content)

            buf.seek(0)
            return StreamingResponse(
                buf,
                media_type="application/zip",
                headers={
                    "Content-Disposition": 'attachment; filename="pixcake_batch_export.zip"',
                },
            )


# ---------------------------------------------------------------------------
# Production Frontend Static Hosting (with SPA Fallback, never intercepting /api/* or missing static assets)
# ---------------------------------------------------------------------------
_STATIC_ASSET_PREFIXES = ("demo/", "assets/")
_STATIC_ASSET_ROOTS = {"demo", "assets"}


def _is_static_asset_path(rel: str) -> bool:
    norm = rel.strip("/")
    if not norm:
        return False
    if norm in _STATIC_ASSET_ROOTS or norm.startswith(_STATIC_ASSET_PREFIXES):
        return True
    last = norm.rsplit("/", 1)[-1]
    return "." in last and not last.startswith(".") and not last.endswith(".")


@app.api_route("/{full_path:path}", methods=["GET", "HEAD"], include_in_schema=False)
def serve_frontend_spa(full_path: str):
    # Never swallow unknown /api/* routes
    if full_path == "api" or full_path.startswith("api/"):
        return JSONResponse(status_code=404, content={"detail": f"API route /{full_path} not found"})

    dist = FRONTEND_DIST_DIR
    if not dist.exists() or not (dist / "index.html").exists():
        if _is_static_asset_path(full_path):
            return JSONResponse(
                status_code=404,
                content={"detail": f"Static resource /{full_path.lstrip('/')} not found"},
            )
        return JSONResponse(
            status_code=200,
            content={
                "service": "PixCake Web Studio L2 Backend",
                "status": "ok",
                "note": "frontend/dist not built yet. Run `npm run build` in frontend/ or open Vite dev server.",
            },
        )

    # Resolve requested static file safely inside frontend/dist
    rel = full_path.lstrip("/")
    if rel:
        candidate = (dist / rel).resolve()
        try:
            candidate.relative_to(dist.resolve())
            if candidate.is_file():
                media_type, _ = mimetypes.guess_type(str(candidate))
                return FileResponse(str(candidate), media_type=media_type)
        except ValueError:
            pass

        # Return proper 404 for absent static assets instead of index.html 200
        if _is_static_asset_path(rel):
            return JSONResponse(
                status_code=404,
                content={"detail": f"Static resource /{rel} not found"},
            )

    return FileResponse(str(dist / "index.html"), media_type="text/html")
