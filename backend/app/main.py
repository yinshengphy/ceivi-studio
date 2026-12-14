"""Ceivi Studio (曦微影像) — FastAPI Backend & Strict Zero-Fallback 7-Model AI Engine.

Mobile-first API surface: health, portrait analysis (Parse-Pro-Max 512px + MediaPipe 478-pt Face
Landmarker + RetouchNet-Commercial 768px), jobs, matting (MODNet + Parse-Pro-Max ear guard),
inpaint (MI-GAN v2 local + LaMa wide), and AI color/preset recommendation (ColorNet-Pro-Max v5).
All legacy/fallback models and rule approximations have been permanently removed.
"""

from __future__ import annotations

import logging
import mimetypes
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import accounts_repo
from app.admission import AdmissionRejected, admission_controller
from app.algorithms.clarity_enhance import DEFAULT_FACE_BLEND, run_clarity_enhance
from app.algorithms.clutterseg import run_clutterseg_detect
from app.algorithms.color_ai import (
    compute_best_auto_color,
    compute_preset_recommendations,
)
from app.algorithms.inpaint import run_seamless_inpaint
from app.algorithms.matting import compute_portrait_matting
from app.algorithms.parsematte_pro import (
    refine_parsematte_small_faces,
    run_parsematte_full,
    run_parsematte_zones,
)
from app.algorithms.portrait import (
    build_semantic_masks_parsematte,
    detect_faces,
)
from app.algorithms.retouchnet_pro import run_retouchnet_pro
from app.algorithms.sculptflow import (
    compute_recommended_beauty,
    run_bodysculpt_pro,
    run_facesculpt_pro,
)
from app.auth import AuthResult, auth_guard
from app.cache_store import cache_store, sha256_bytes
from app.config import (
    CACHE_DIR,
    CORS_ALLOW_ORIGIN_REGEX,
    CORS_ALLOW_ORIGINS,
    FRONTEND_DIST_DIR,
    MAX_ANALYSIS_LONG_EDGE,
    MAX_INPAINT_LONG_EDGE,
)
from app.free_trial import (
    extract_client_ip,
    free_trial_guard,
    guest_cache_prefix,
    hash_ip_tag,
    is_free_trial_enabled,
    is_guest_auth,
    max_guest_upload_bytes,
)
from app.image_utils import decode_image_bytes, decode_mask_bytes, resize_long_edge
from app.job_queue import ProgressCallback, job_manager
from app.routes_accounts import router as accounts_router
from app.storage_fs import tenant_storage
from app.task_worker import task_worker
from core.db import db
from core.device import DEVICE_INFO, required_model_names_for_device
from core.env import ceivi_env_int
from core.model_manager import StrictModelUnavailableError, model_manager
from core.pro_models import REQUIRED_PRO_MODELS, default_color_style, pro_model_manager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ceivi.api")

APP_VERSION = "3.1.0"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info(
        "Starting Ceivi Studio (曦微影像) backend (%s, strict_no_fallback=%s) on device=%s (%s, VRAM cap=%dMB, CPU RAM cap=%dMB, matting=%s, face_parsing=%s, inpaint=%s, auth=%s, max_heavy=%d, max_jobs=%d, max_inflight_mb=%0.1f, cors=%s)",
        APP_VERSION,
        DEVICE_INFO.strict_no_fallback,
        DEVICE_INFO.device,
        DEVICE_INFO.gpu_name,
        DEVICE_INFO.vram_limit_mb,
        DEVICE_INFO.cpu_ram_limit_mb,
        DEVICE_INFO.matting_engine,
        DEVICE_INFO.face_parsing_engine,
        DEVICE_INFO.inpaint_engine,
        auth_guard.mode(),
        admission_controller.max_concurrent_heavy,
        admission_controller.max_queued_jobs,
        admission_controller.max_inflight_upload_bytes / (1024 * 1024),
        ",".join(CORS_ALLOW_ORIGINS) + (f" + {CORS_ALLOW_ORIGIN_REGEX}" if CORS_ALLOW_ORIGIN_REGEX else ""),
    )
    model_manager.warmup_resident_models()
    _app.state.cuda_ready = False
    if DEVICE_INFO.device == "cuda" and os.environ.get("CEIVI_VERIFY_CUDA_STARTUP") == "1":
        missing_pro = pro_model_manager.missing_required_models()
        if missing_pro:
            raise StrictModelUnavailableError(
                ",".join(missing_pro),
                f"Required Pro-Max model weights missing or invalid at startup: {', '.join(missing_pro)}",
            )
        pro_model_manager.require_session("parsematte_pro")
        _app.state.cuda_ready = True
    if auth_guard.mode() == "account":
        db.configure()
        accounts_repo.ensure_bootstrap_admin()
        task_worker.start(_analyze_persisted_task)
    yield
    logger.info("Shutting down Ceivi Studio jobs & models cleanly...")
    task_worker.stop()
    job_manager.shutdown()
    model_manager.shutdown()
    db.close()


app = FastAPI(
    title="Ceivi Studio (曦微影像) L2 AI Engine",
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


# CORS allowlist (CEIVI_CORS_ORIGINS): Capacitor WebView (capacitor://localhost, https://localhost),
# local dev servers on any port, plus same-origin (no CORS needed). `*` = legacy allow-all, no credentials.
_cors_allow_all = "*" in CORS_ALLOW_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if _cors_allow_all else CORS_ALLOW_ORIGINS,
    allow_origin_regex=CORS_ALLOW_ORIGIN_REGEX,
    # Explicit origins may send cookies (e.g. Cloudflare Access) / Authorization headers.
    allow_credentials=not _cors_allow_all,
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


_FREE_TRIAL_PUBLIC_PATHS = frozenset({"/api/free/session", "/api/free/status"})


@app.middleware("http")
async def enforce_fail_closed_auth(request: Request, call_next):
    """Fail-closed authentication gate covering ALL /api/* (including /api/jobs/* & /api/cache/*)."""
    if request.url.path in _FREE_TRIAL_PUBLIC_PATHS:
        request.state.auth = None
        return await call_next(request)

    if auth_guard.requires_auth(request.url.path):
        auth_res = auth_guard.authenticate_request(request)
        if not auth_res.authenticated:
            guest_res = free_trial_guard.authenticate_guest_request(request)
            if guest_res is not None:
                request.state.auth = guest_res
                return await call_next(request)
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


# Serve generated masks, delta maps, matting plates, and inpaint results from /api/cache
# Enforces strict per-user and per-guest namespace isolation when CEIVI_AUTH_MODE=account.
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _is_guest_request(request: Request) -> bool:
    return is_guest_auth(getattr(request.state, "auth", None))


def _owner_user_id(request: Request) -> Optional[str]:
    if auth_guard.mode() != "account":
        return None
    auth: Optional[AuthResult] = getattr(request.state, "auth", None)
    return auth.user_id if (auth and auth.authenticated and auth.user_id) else None


def _cache_ns_prefix(request: Request) -> str:
    auth: Optional[AuthResult] = getattr(request.state, "auth", None)
    if is_guest_auth(auth):
        return guest_cache_prefix(auth)
    uid = _owner_user_id(request)
    return f"u_{uid}_" if uid else ""


def _enforce_guest_guard(
    request: Request,
    *,
    raw_bytes: Optional[bytes] = None,
    consume_daily: bool = False,
) -> None:
    """Enforce upload cap, burst rate guard, and opportunistic cache cleanup for /free guests."""
    if not _is_guest_request(request):
        return
    free_trial_guard.maybe_prune_guest_cache(cache_store.cache_dir)
    if raw_bytes is not None and len(raw_bytes) > max_guest_upload_bytes():
        limit_mb = max_guest_upload_bytes() // (1024 * 1024)
        raise HTTPException(
            status_code=413,
            detail=f"免登录体验单张图片不能超过 {limit_mb} MB",
        )
    ip_tag = hash_ip_tag(extract_client_ip(request))
    err = free_trial_guard.check_and_record_rate(ip_tag, consume_daily=consume_daily)
    if err:
        raise HTTPException(status_code=429, detail=err)


@app.get("/api/cache/{namespace}/{filename}", include_in_schema=False)
def serve_cache_artifact(namespace: str, filename: str, request: Request) -> FileResponse:
    if (
        not namespace
        or not filename
        or "/" in namespace
        or "\\" in namespace
        or ".." in namespace
        or "/" in filename
        or "\\" in filename
        or ".." in filename
    ):
        raise HTTPException(status_code=400, detail="Invalid cache artifact path")

    if auth_guard.mode() == "account":
        expected_prefix = _cache_ns_prefix(request)
        if not expected_prefix or not namespace.startswith(expected_prefix):
            raise HTTPException(status_code=403, detail="无权访问其他账号的缓存资源")

    base = cache_store.cache_dir.resolve()
    target = (base / namespace / filename).resolve()
    try:
        target.relative_to(base)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid cache path") from exc
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Cached artifact not found")
    media_type, _ = mimetypes.guess_type(str(target))
    return FileResponse(target, media_type=media_type or "application/octet-stream")


app.include_router(accounts_router)


# ---------------------------------------------------------------------------
# 0. Login-Free Trial (/free) Session & Status Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/free/status")
async def free_trial_status() -> JSONResponse:
    if not is_free_trial_enabled():
        return JSONResponse(status_code=404, content={"enabled": False, "detail": "免登录体验未启用"})
    pro_status = pro_model_manager.status_report()
    return JSONResponse(
        status_code=200,
        content={
            "enabled": True,
            "unlimited": True,
            "maxUploadMb": max_guest_upload_bytes() // (1024 * 1024),
            "features": {
                "proColor": bool(pro_status["colornet_pro"]["active"]),
                "proParseMatte": bool(pro_status["parsematte_pro"]["active"]),
                "proRetouch": bool(pro_status["retouchnet_pro"]["active"]),
            },
        },
        headers={"Cache-Control": "no-store"},
    )


@app.post("/api/free/session")
async def free_trial_session(request: Request, response: Response) -> Dict[str, Any]:
    if not is_free_trial_enabled():
        raise HTTPException(status_code=404, detail="免登录体验未启用")
    free_trial_guard.maybe_prune_guest_cache(cache_store.cache_dir)
    payload = free_trial_guard.issue_session(request, response)
    response.headers["Cache-Control"] = "no-store"
    return payload


# ---------------------------------------------------------------------------
# 1. GET /api/health & /api/healthz (always non-blocking & probe-accessible)
# ---------------------------------------------------------------------------
@app.get("/api/health")
@app.get("/api/healthz")
async def health_check(request: Request) -> Dict[str, Any]:
    model_manager.unload_idle_heavy_models()
    os_models = model_manager.open_source_models_report()
    models_by_name = {m["name"]: m for m in os_models}
    pro_status = pro_model_manager.status_report()
    active_engines = pro_model_manager.active_engines_report()

    required_os = list(required_model_names_for_device(DEVICE_INFO))
    required_models = required_os + list(REQUIRED_PRO_MODELS)
    missing_os = [
        name for name in required_os if not models_by_name.get(name, {}).get("weightPresent", False)
    ]
    missing_pro = pro_model_manager.missing_required_models()
    missing_required = missing_os + missing_pro

    resident_loaded = any(m["loaded"] and m["resident"] for m in os_models) or any(
        p["loaded"] for p in pro_status.values()
    )
    mode = auth_guard.mode()
    db_ready = db.ping() if mode == "account" else True
    status_str = "ok" if (resident_loaded and not missing_required and db_ready) else "degraded"
    features = {
        "clarityEnhance": pro_model_manager.is_clarity_active(),
        "proColor": bool(pro_status["colornet_pro"]["active"]),
        "proParseMatte": bool(pro_status["parsematte_pro"]["active"]),
        "proRetouch": bool(pro_status["retouchnet_pro"]["active"]),
        "proSculptFlow": pro_model_manager.is_sculptflow_active(),
        "proClutterSeg": pro_model_manager.is_clutterseg_active(),
        "proEraseDiff": pro_model_manager.is_erasediff_active(),
        "freeTrial": is_free_trial_enabled(),
    }

    if auth_guard.is_enabled():
        auth_res = auth_guard.authenticate_request(request)
        if not auth_res.authenticated:
            if mode == "account":
                return {
                    "status": status_str,
                    "version": APP_VERSION,
                    "revision": os.environ.get("CEIVI_BUILD_REVISION", ""),
                    "authMode": mode,
                    "authConfigured": auth_guard.is_configured(),
                    "dbReady": db_ready,
                    "device": DEVICE_INFO.device,
                    "cuda_ready": getattr(request.app.state, "cuda_ready", False),
                    "missing_required_models": missing_required,
                    "features": features,
                }
            return {
                "status": status_str,
                "version": APP_VERSION,
                "authMode": mode,
                "authConfigured": auth_guard.is_configured(),
                "features": features,
            }

    models_summary: Dict[str, Any] = {
        m["name"]: (m["provider"] if m["loaded"] else False) for m in os_models
    }
    return {
        "status": status_str,
        "version": APP_VERSION,
        "revision": os.environ.get("CEIVI_BUILD_REVISION", ""),
        "authMode": mode,
        "authConfigured": auth_guard.is_configured(),
        "dbReady": db_ready,
        "features": features,
        "models": models_summary,
        "pro_models": pro_status,
        "extended_pro_models": pro_model_manager.extended_status_report(),
        "active_engines": active_engines,
        "cacheStats": cache_store.stats(),
        # Hardware & strict no-fallback telemetry
        "device": DEVICE_INFO.device,
        "cuda_ready": getattr(request.app.state, "cuda_ready", False),
        "gpu_name": DEVICE_INFO.gpu_name,
        "vram_limit_mb": DEVICE_INFO.vram_limit_mb,
        "cpu_ram_limit_mb": DEVICE_INFO.cpu_ram_limit_mb,
        "strict_no_fallback": DEVICE_INFO.strict_no_fallback,
        "required_models": required_models,
        "missing_required_models": missing_required,
        "matting_engine": DEVICE_INFO.matting_engine,
        "face_parsing_engine": DEVICE_INFO.face_parsing_engine,
        "inpaint_engine": DEVICE_INFO.inpaint_engine,
        "unload_heavy_after_use": DEVICE_INFO.unload_heavy_after_use,
        "estimated_active_vram_mb": model_manager.current_estimated_vram_mb(),
        "rss_mb": model_manager.current_rss_mb(),
        "active_jobs": job_manager.active_count(),
        "admission": admission_controller.stats(job_manager.active_count()),
        "open_source_models": os_models,
    }


def _portrait_hash(raw_bytes: bytes) -> str:
    sf_tag = "_sf1" if pro_model_manager.is_sculptflow_active() else ""
    prefix = f"analyze_v10_strict_parse_promax_retouchnet_commercial{sf_tag}"
    return sha256_bytes(f"{prefix}:".encode("utf-8"), raw_bytes)


def _run_portrait_analysis_pipeline(
    raw_bytes: bytes,
    photo_hash: str,
    progress_cb: Optional[ProgressCallback] = None,
    *,
    cache_prefix: str = "",
    task_target: Optional[tuple[str, str, str]] = None,
) -> Dict[str, Any]:
    """Strict zero-fallback portrait analysis: Parse-Pro-Max 512px + MediaPipe 478-pt Face
    Landmarker + RetouchNet-Commercial 768px (+ optional SculptFlow Dual Experts when staged).
    Hair-level matting runs on demand via `/api/matting`.
    """
    t0 = time.perf_counter()

    def _step(stage: str, label: str, pct: int) -> None:
        if progress_cb is not None:
            progress_cb(stage, label, pct)

    ns = f"{cache_prefix}portrait_{photo_hash}"
    if task_target is None:
        cached = cache_store.get_json(ns)
        if cached is not None:
            cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return cached

    _step("decoding", "正在读取照片…", 12)
    rgb_orig, orig_w, orig_h = decode_image_bytes(raw_bytes)
    work_rgb, _ = resize_long_edge(rgb_orig, MAX_ANALYSIS_LONG_EDGE)

    _step("segmentation", "正在识别人像轮廓…", 26)
    pm_full = run_parsematte_full(work_rgb)

    _step("landmarks", "正在识别面部五官…", 42)
    faces = detect_faces(
        work_rgb,
        hair_mask=pm_full["hair"],
        face_skin_mask=pm_full.get("faceSkinRaw", pm_full["faceSkin"]),
    )

    _step("face_parsing", "正在精细分割五官区域…", 54)
    pm_refined = refine_parsematte_small_faces(work_rgb, pm_full, faces)
    masks_f = build_semantic_masks_parsematte(work_rgb, faces, pm_refined)
    glasses_frame = pm_refined.get("glassesFrame")
    glasses_lens = pm_refined.get("glassesLens")

    _step("retouch", "正在优化人像肤质…", 72)
    rn_res = run_retouchnet_pro(
        work_rgb,
        masks_f,
        faces,
        glasses_frame=glasses_frame,
        glasses_lens=glasses_lens,
        source_rgb=rgb_orig,
    )
    neutral_gray = rn_res.neutral_gray_u8
    blemish_rgb = rn_res.blemish_rgb_u8
    wrinkle_rgb = rn_res.wrinkle_rgb_u8

    sculpt_faces: Optional[List[Dict[str, Any]]] = None
    sculpt_body: Optional[Dict[str, Any]] = None
    sculpt_reveal_u8: Optional[np.ndarray] = None
    if pro_model_manager.is_sculptflow_active():
        _step("sculptflow", "正在分析脸型与身形…", 85)
        sculpt_faces = run_facesculpt_pro(work_rgb, faces, pm_refined)
        body_out = run_bodysculpt_pro(work_rgb, pm_refined, faces, face_attrs=sculpt_faces)
        if body_out is not None:
            sculpt_body, sculpt_reveal_u8 = body_out

    recommended_beauty: Optional[Dict[str, int]] = None
    if faces:
        try:
            recommended_beauty = compute_recommended_beauty(
                work_rgb,
                masks_f,
                neutral_gray,
                blemish_rgb,
                wrinkle_rgb,
                sculpt_faces=sculpt_faces,
            )
        except Exception as exc:
            logger.warning("compute_recommended_beauty skipped: %s", exc)

    _step("saving", "即将完成人像分析…", 95)
    mask_urls: Dict[str, str] = {}
    bg_reveal_url: Optional[str] = None
    if task_target is not None:
        t_uid, t_pid, t_tid = task_target
        for m_key, m_arr in masks_f.items():
            m_u8 = np.clip(np.round(m_arr * 255.0), 0, 255).astype(np.uint8)
            mask_urls[m_key] = tenant_storage.save_ai_mask_png(t_uid, t_pid, t_tid, f"mask_{m_key}", m_u8)
        neutral_url = tenant_storage.save_ai_rgb_png(t_uid, t_pid, t_tid, "delta_neutral_gray", neutral_gray)
        blemish_url = tenant_storage.save_ai_rgb_jpg(t_uid, t_pid, t_tid, "delta_blemish", blemish_rgb, quality=94)
        wrinkle_url = tenant_storage.save_ai_rgb_jpg(t_uid, t_pid, t_tid, "delta_wrinkle", wrinkle_rgb, quality=94)
        if sculpt_reveal_u8 is not None:
            bg_reveal_url = tenant_storage.save_ai_mask_png(
                t_uid, t_pid, t_tid, "mask_body_bg_reveal", sculpt_reveal_u8
            )
    else:
        for m_key, m_arr in masks_f.items():
            m_u8 = np.clip(np.round(m_arr * 255.0), 0, 255).astype(np.uint8)
            mask_urls[m_key] = cache_store.save_mask_png(ns, f"mask_{m_key}", m_u8)

        neutral_url = cache_store.save_rgb_png(ns, "delta_neutral_gray", neutral_gray)
        blemish_url = cache_store.save_rgb_jpg(ns, "delta_blemish", blemish_rgb, quality=94)
        wrinkle_url = cache_store.save_rgb_jpg(ns, "delta_wrinkle", wrinkle_rgb, quality=94)
        if sculpt_reveal_u8 is not None:
            bg_reveal_url = cache_store.save_mask_png(ns, "mask_body_bg_reveal", sculpt_reveal_u8)

    deltas: Dict[str, str] = {
        "neutralGrayDelta": neutral_url,
        "blemishDelta": blemish_url,
        "wrinkleDelta": wrinkle_url,
    }

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    payload: Dict[str, Any] = {
        "photoHash": photo_hash,
        "width": orig_w,
        "height": orig_h,
        "faces": faces,
        "masks": mask_urls,
        "deltas": deltas,
        "timingMs": elapsed_ms,
    }
    if sculpt_faces is not None or sculpt_body is not None:
        payload["sculptFlow"] = {
            "faces": sculpt_faces or [],
            "body": sculpt_body,
            "bgRevealMaskUrl": bg_reveal_url,
        }
    if recommended_beauty is not None:
        payload["recommendedBeauty"] = recommended_beauty
    if task_target is None:
        cache_store.set_json(ns, payload)
    return payload


def _analyze_persisted_task(
    task: Dict[str, Any],
    raw_bytes: bytes,
    progress_cb: ProgressCallback,
) -> tuple[Dict[str, Any], bool]:
    photo_hash = _portrait_hash(raw_bytes)
    payload = _run_portrait_analysis_pipeline(
        raw_bytes,
        photo_hash,
        progress_cb=progress_cb,
        task_target=(task["user_id"], task["project_id"], task["id"]),
    )
    deltas = payload.get("deltas") or {}
    ai_assets: Dict[str, Any] = {
        "status": "ready",
        "photoHash": payload["photoHash"],
        "faces": payload.get("faces") or [],
        "pose": None,
        "poses": [],
        "masks": payload.get("masks") or {},
        "neutralGrayDelta": deltas.get("neutralGrayDelta"),
        "blemishDelta": deltas.get("blemishDelta"),
        "standardBlemishDelta": deltas.get("blemishDelta"),
        "wrinkleDelta": deltas.get("wrinkleDelta"),
        "timingMs": payload.get("timingMs"),
    }
    if payload.get("sculptFlow"):
        ai_assets["sculptFlow"] = payload["sculptFlow"]
    if payload.get("recommendedBeauty"):
        ai_assets["recommendedBeauty"] = payload["recommendedBeauty"]
    return ai_assets, False


# ---------------------------------------------------------------------------
# 2. POST /api/analyze/portrait (sync) & Async Job Routes (Cloudflare-safe!)
# ---------------------------------------------------------------------------
@app.post("/api/analyze/portrait")
def analyze_portrait(
    request: Request,
    image: UploadFile = File(...),
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    is_guest = _is_guest_request(request)
    with admission_controller.byte_reservation() as res:
        raw_bytes = admission_controller.read_bounded_upload(image, res)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty image upload")
        if is_guest:
            _enforce_guest_guard(request, raw_bytes=raw_bytes, consume_daily=True)

        photo_hash = _portrait_hash(raw_bytes)
        cache_prefix = _cache_ns_prefix(request)
        cached = cache_store.get_json(f"{cache_prefix}portrait_{photo_hash}")
        if cached is not None:
            cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return cached

        with admission_controller.heavy_slot():
            try:
                if cache_prefix:
                    return _run_portrait_analysis_pipeline(
                        raw_bytes,
                        photo_hash,
                        cache_prefix=cache_prefix,
                    )
                return _run_portrait_analysis_pipeline(raw_bytes, photo_hash)
            except (HTTPException, StrictModelUnavailableError):
                raise
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Portrait analysis failed: {exc}") from exc


@app.post("/api/analyze/portrait/jobs")
def submit_analyze_portrait_job(
    request: Request,
    image: UploadFile = File(...),
) -> JSONResponse:
    """Async job submission for public HTTPS / Cloudflare Tunnel / Traefik paths."""
    t0 = time.perf_counter()
    is_guest = _is_guest_request(request)
    with admission_controller.byte_reservation() as res:
        raw_bytes = admission_controller.read_bounded_upload(image, res)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty image upload")
        if is_guest:
            _enforce_guest_guard(request, raw_bytes=raw_bytes, consume_daily=True)

        photo_hash = _portrait_hash(raw_bytes)
        owner_uid = _owner_user_id(request)
        cache_prefix = _cache_ns_prefix(request)
        dedupe_key = f"{cache_prefix}{photo_hash}"

        existing = job_manager.get_active_by_key(dedupe_key)
        if existing is not None:
            return JSONResponse(status_code=202, content=existing)

        cached = cache_store.get_json(f"{cache_prefix}portrait_{photo_hash}")
        if cached is not None:
            cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
            job_data = job_manager.submit_completed(
                "analyze_portrait",
                dedupe_key,
                cached,
                owner_user_id=owner_uid,
            )
            return JSONResponse(status_code=200, content=job_data)

        try:
            decode_image_bytes(raw_bytes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image format: {exc}") from exc

        def _run_job(cb: ProgressCallback) -> Dict[str, Any]:
            if cache_prefix:
                return _run_portrait_analysis_pipeline(
                    raw_bytes,
                    photo_hash,
                    progress_cb=cb,
                    cache_prefix=cache_prefix,
                )
            return _run_portrait_analysis_pipeline(
                raw_bytes,
                photo_hash,
                progress_cb=cb,
            )

        job_data, is_new = job_manager.submit(
            kind="analyze_portrait",
            dedupe_key=dedupe_key,
            fn=_run_job,
            reserved_bytes=res.reserved_bytes,
            owner_user_id=owner_uid,
        )
        if is_new:
            res.transfer_out()
        return JSONResponse(status_code=202, content=job_data)


@app.get("/api/jobs/{job_id}")
async def get_job_status(job_id: str, request: Request) -> Dict[str, Any]:
    job_data = job_manager.get(job_id, owner_user_id=_owner_user_id(request))
    if job_data is None:
        raise HTTPException(status_code=404, detail=f"Job not found or expired: {job_id}")
    return job_data


# ---------------------------------------------------------------------------
# 3. POST /api/matting
# ---------------------------------------------------------------------------
@app.post("/api/matting")
def matting_endpoint(
    request: Request,
    image: UploadFile = File(...),
    task_id: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    is_guest = _is_guest_request(request)
    if is_guest:
        task_id = None
    owner_uid = _owner_user_id(request)
    task_row = None
    if task_id and owner_uid and not is_guest:
        task_row = accounts_repo.get_task_raw(owner_uid, task_id)
        if task_row is None:
            raise HTTPException(status_code=404, detail="任务不存在")
    with admission_controller.byte_reservation() as res:
        raw_bytes = admission_controller.read_bounded_upload(image, res)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty image upload")
        if is_guest:
            _enforce_guest_guard(request, raw_bytes=raw_bytes, consume_daily=False)

        prefix = b"matting_v6_modnet_parse_promax:"
        photo_hash = sha256_bytes(prefix, raw_bytes)
        ns = f"{_cache_ns_prefix(request)}matting_{photo_hash}"
        if task_row is None:
            cached = cache_store.get_json(ns)
            if cached is not None:
                cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return cached

        with admission_controller.heavy_slot():
            try:
                rgb_orig, _, _ = decode_image_bytes(raw_bytes)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

            work_rgb, _ = resize_long_edge(rgb_orig, MAX_ANALYSIS_LONG_EDGE)
            seg = run_parsematte_full(work_rgb)
            alpha_u8, decontam_rgb = compute_portrait_matting(work_rgb, seg=seg)

            if task_row is not None and owner_uid:
                pid = task_row["project_id"]
                tid = task_row["id"]
                alpha_url = tenant_storage.save_ai_mask_png(owner_uid, pid, tid, "alpha_matte", alpha_u8)
                fg_url = tenant_storage.save_ai_rgb_jpg(owner_uid, pid, tid, "decontaminated_fg", decontam_rgb, quality=93)
                total_bytes = tenant_storage.measure_task_bytes(owner_uid, pid, tid)
                accounts_repo.merge_task_ai_fields(
                    owner_uid,
                    tid,
                    {"alphaMatteUrl": alpha_url, "decontaminatedFgUrl": fg_url},
                    file_bytes=total_bytes,
                )
            else:
                alpha_url = cache_store.save_mask_png(ns, "alpha_matte", alpha_u8)
                fg_url = cache_store.save_rgb_jpg(ns, "decontaminated_fg", decontam_rgb, quality=93)

            payload = {
                "photoHash": photo_hash,
                "alphaMatteUrl": alpha_url,
                "decontaminatedFgUrl": fg_url,
                "timingMs": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            if task_row is None:
                cache_store.set_json(ns, payload)
            return payload


# ---------------------------------------------------------------------------
# 4a. POST /api/erase/detect  (Ceivi-ClutterSeg M Auto Passerby/Clutter Detection)
# ---------------------------------------------------------------------------
@app.post("/api/erase/detect")
def erase_detect_endpoint(
    request: Request,
    image: UploadFile = File(...),
    conf: float = Form(default=0.25),
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    is_guest = _is_guest_request(request)
    conf_clamped = round(max(0.10, min(0.80, float(conf))), 2)
    with admission_controller.byte_reservation() as res:
        img_bytes = admission_controller.read_bounded_upload(image, res)
        if not img_bytes:
            raise HTTPException(status_code=400, detail="Empty image upload")
        if is_guest:
            _enforce_guest_guard(request, raw_bytes=img_bytes, consume_daily=False)

        det_hash = sha256_bytes(
            f"clutterseg_oss_v34:{conf_clamped:.2f}:".encode("ascii"),
            img_bytes,
        )
        ns = f"{_cache_ns_prefix(request)}clutter_{det_hash}"
        cached = cache_store.get_json(ns)
        if cached is not None:
            cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return cached

        with admission_controller.heavy_slot(wait=True, timeout=6.0):
            try:
                rgb_orig, _, _ = decode_image_bytes(img_bytes)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

            work_rgb, _ = resize_long_edge(rgb_orig, MAX_ANALYSIS_LONG_EDGE)
            face_boxes_norm = None
            try:
                detected_faces = detect_faces(work_rgb)
                if detected_faces:
                    face_boxes_norm = [f["bbox"] for f in detected_faces if f.get("bbox")]
            except Exception:
                face_boxes_norm = None
            result = run_clutterseg_detect(
                work_rgb,
                conf_thr=conf_clamped,
                face_boxes_norm=face_boxes_norm,
            )
            payload: Dict[str, Any] = {
                "photoHash": det_hash,
                **result,
                "timingMs": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            cache_store.set_json(ns, payload)
            return payload


# ---------------------------------------------------------------------------
# 4. POST /api/inpaint  (Official ObjectClear Pure-ONNX INT8, source-res ROI crop)
# ---------------------------------------------------------------------------
@app.post("/api/inpaint")
def inpaint_endpoint(
    request: Request,
    mask: UploadFile = File(...),
    image: Optional[UploadFile] = File(default=None),
    protect_mask: Optional[UploadFile] = File(default=None),
    task_id: Optional[str] = Form(default=None),
    source_ai_file: Optional[str] = Form(default=None),
    steps: Optional[int] = Form(default=None),
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    is_guest = _is_guest_request(request)
    if is_guest:
        task_id = None
        source_ai_file = None
    owner_uid = _owner_user_id(request)
    task_row = None
    if task_id and owner_uid and not is_guest:
        task_row = accounts_repo.get_task_raw(owner_uid, task_id)
        if task_row is None:
            raise HTTPException(status_code=404, detail="任务不存在")
    eff_steps = (
        max(6, min(25, int(steps)))
        if steps is not None
        else max(6, min(25, ceivi_env_int("OBJECTCLEAR_STEPS", 10)))
    )
    with admission_controller.byte_reservation() as res:
        mask_bytes = admission_controller.read_bounded_upload(mask, res)
        protect_bytes = (
            admission_controller.read_bounded_upload(protect_mask, res)
            if protect_mask is not None
            else b""
        )
        img_bytes = b""
        if image is not None:
            img_bytes = admission_controller.read_bounded_upload(image, res)
        elif task_row is not None and owner_uid:
            # Fast path for cloud project tasks: read original or prior inpaint directly from NVMe without re-uploading 5MB+!
            try:
                if source_ai_file:
                    src_path = tenant_storage.resolve_ai_file(
                        owner_uid, task_row["project_id"], task_row["id"], source_ai_file.strip()
                    )
                else:
                    orig_rel = task_row.get("original_path") or ""
                    src_path = tenant_storage.resolve_relative(orig_rel) if orig_rel else None
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if src_path is None or not src_path.is_file():
                raise HTTPException(status_code=404, detail="源照片文件不存在")
            img_bytes = src_path.read_bytes()
        if not img_bytes or not mask_bytes:
            raise HTTPException(status_code=400, detail="Both image and mask files are required")
        if is_guest:
            _enforce_guest_guard(request, raw_bytes=img_bytes, consume_daily=False)

        combo_hash = sha256_bytes(
            f"inpaint_v8_objectclear_int8_s{eff_steps}:".encode("ascii"),
            img_bytes,
            b"::mask::",
            mask_bytes,
            b"::protect::" if protect_bytes else b"",
            protect_bytes,
        )
        ns = f"{_cache_ns_prefix(request)}inpaint_{combo_hash}"
        if task_row is None:
            cached = cache_store.get_json(ns)
            if cached is not None:
                cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return cached

        with admission_controller.heavy_slot():
            try:
                rgb_orig, _, _ = decode_image_bytes(img_bytes)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

            # Preserve source resolution up to MAX_INPAINT_LONG_EDGE (4096px) — fixes P0 1024px downscale loss!
            work_rgb, _ = resize_long_edge(rgb_orig, MAX_INPAINT_LONG_EDGE)
            wh, ww = work_rgb.shape[:2]

            try:
                mask_f = decode_mask_bytes(mask_bytes, target_w=ww, target_h=wh)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid mask image: {exc}") from exc

            protect_mask_f = None
            if protect_bytes:
                try:
                    protect_mask_f = decode_mask_bytes(protect_bytes, target_w=ww, target_h=wh)
                except Exception:
                    protect_mask_f = None

            repaired, eff_alpha_u8 = (
                run_seamless_inpaint(
                    work_rgb,
                    mask_f,
                    steps=eff_steps,
                    protect_mask_f=protect_mask_f,
                    return_effective_alpha=True,
                )
                if steps is not None
                else run_seamless_inpaint(
                    work_rgb,
                    mask_f,
                    protect_mask_f=protect_mask_f,
                    return_effective_alpha=True,
                )
            )
            # Save the exact dilated + closed + feathered effective alpha (<=2048px PNG) so frontend
            # WebGL compositing preserves 100% of bokeh-halo dilation & smooth feathering with zero outlines!
            if max(wh, ww) > 2048:
                scale_m = 2048.0 / float(max(wh, ww))
                mw_s = max(16, int(round(ww * scale_m)))
                mh_s = max(16, int(round(wh * scale_m)))
                eff_mask_save = cv2.resize(eff_alpha_u8, (mw_s, mh_s), interpolation=cv2.INTER_AREA)
            else:
                eff_mask_save = eff_alpha_u8

            if task_row is not None and owner_uid:
                pid = task_row["project_id"]
                tid = task_row["id"]
                res_url = tenant_storage.save_ai_rgb_jpg(
                    owner_uid, pid, tid, f"inpaint_{combo_hash[:12]}", repaired, quality=96
                )
                eff_mask_url = tenant_storage.save_ai_mask_png(
                    owner_uid, pid, tid, f"inpaint_mask_{combo_hash[:12]}", eff_mask_save
                )
                total_bytes = tenant_storage.measure_task_bytes(owner_uid, pid, tid)
                accounts_repo.merge_task_ai_fields(
                    owner_uid,
                    tid,
                    {"inpaintResultUrl": res_url, "inpaintMaskUrl": eff_mask_url},
                    file_bytes=total_bytes,
                )
            else:
                res_url = cache_store.save_rgb_jpg(ns, "inpaint_result", repaired, quality=96)
                eff_mask_url = cache_store.save_mask_png(ns, "inpaint_mask", eff_mask_save)

            payload = {
                "photoHash": combo_hash,
                "resultUrl": res_url,
                "effectiveMaskUrl": eff_mask_url,
                "engine": "objectclear_int8",
                "steps": eff_steps,
                "width": ww,
                "height": wh,
                "timingMs": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            if task_row is None:
                cache_store.set_json(ns, payload)
            return payload


# ---------------------------------------------------------------------------
# 4b. POST /api/enhance-clarity  (PASS 0: Real-ESRGAN-2x + GPEN-BFR-512 80%)
# ---------------------------------------------------------------------------
@app.post("/api/enhance-clarity")
def enhance_clarity_endpoint(
    request: Request,
    image: UploadFile = File(...),
    mode: str = Form(default="auto"),
    face_blend: float = Form(default=DEFAULT_FACE_BLEND),
    task_id: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    is_guest = _is_guest_request(request)
    if is_guest:
        task_id = None
    owner_uid = _owner_user_id(request)
    task_row = None
    if task_id and owner_uid and not is_guest:
        task_row = accounts_repo.get_task_raw(owner_uid, task_id)
        if task_row is None:
            raise HTTPException(status_code=404, detail="任务不存在")

    mode_norm = (mode or "auto").strip().lower()
    if mode_norm not in ("auto", "force"):
        mode_norm = "auto"
    blend_clamped = round(max(0.0, min(1.0, float(face_blend))), 2)

    with admission_controller.byte_reservation() as res:
        img_bytes = admission_controller.read_bounded_upload(image, res)
        if not img_bytes:
            raise HTTPException(status_code=400, detail="Empty image upload")
        if is_guest:
            _enforce_guest_guard(request, raw_bytes=img_bytes, consume_daily=False)

        photo_hash = sha256_bytes(
            f"clarity_v1:{mode_norm}:{blend_clamped:.2f}:".encode("ascii"),
            img_bytes,
        )
        ns = f"{_cache_ns_prefix(request)}clarity_{photo_hash}"
        if task_row is None:
            cached = cache_store.get_json(ns)
            if cached is not None:
                cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
                return cached

        with admission_controller.heavy_slot():
            try:
                rgb_orig, _, _ = decode_image_bytes(img_bytes)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

            enhanced_rgb, meta = run_clarity_enhance(
                rgb_orig,
                mode=mode_norm,
                face_blend=blend_clamped,
            )

            res_url: Optional[str] = None
            if meta.get("applied"):
                if task_row is not None and owner_uid:
                    pid = task_row["project_id"]
                    tid = task_row["id"]
                    res_url = tenant_storage.save_ai_rgb_jpg(
                        owner_uid,
                        pid,
                        tid,
                        f"clarity_{photo_hash[:12]}",
                        enhanced_rgb,
                        quality=96,
                    )
                    total_bytes = tenant_storage.measure_task_bytes(owner_uid, pid, tid)
                    accounts_repo.merge_task_ai_fields(
                        owner_uid,
                        tid,
                        {"clarityResultUrl": res_url},
                        file_bytes=total_bytes,
                    )
                else:
                    res_url = cache_store.save_rgb_jpg(ns, "clarity_enhanced", enhanced_rgb, quality=96)

            payload: Dict[str, Any] = {
                "photoHash": photo_hash,
                "resultUrl": res_url,
                **meta,
                "timingMs": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            if task_row is None:
                cache_store.set_json(ns, payload)
            return payload


# ---------------------------------------------------------------------------
# 5. POST /api/auto-color
# ---------------------------------------------------------------------------
@app.post("/api/auto-color")
def auto_color_endpoint(
    request: Request,
    image: UploadFile = File(...),
    style: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    is_guest = _is_guest_request(request)
    raw_style = style if style is not None else request.query_params.get("style")
    default_style = default_color_style()
    if raw_style is not None and str(raw_style).strip() in ("0", "1", "2", "3", "4"):
        style_idx = int(str(raw_style).strip())
    else:
        style_idx = default_style

    with admission_controller.byte_reservation() as res:
        raw_bytes = admission_controller.read_bounded_upload(image, res)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty image upload")
        if is_guest:
            _enforce_guest_guard(request, raw_bytes=raw_bytes, consume_daily=False)

        hash_prefix = f"autocolor_v9_colornet_promax_v5_z3_s{style_idx}:".encode("utf-8")
        photo_hash = sha256_bytes(hash_prefix, raw_bytes)
        ns = f"{_cache_ns_prefix(request)}autocolor_{photo_hash}"
        cached = cache_store.get_json(ns)
        if cached is not None:
            cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return cached

        with admission_controller.heavy_slot():
            try:
                rgb_orig, _, _ = decode_image_bytes(raw_bytes)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

            work_rgb, _ = resize_long_edge(rgb_orig, MAX_ANALYSIS_LONG_EDGE)
            zones_mask = run_parsematte_zones(work_rgb)
            person_mask = np.clip(1.0 - zones_mask[2], 0.0, 1.0).astype(np.float32)

            params = compute_best_auto_color(
                rgb_orig, person_mask=person_mask, zones_mask=zones_mask, style=style_idx
            )
            payload = {
                "photoHash": photo_hash,
                **params,
                "timingMs": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            cache_store.set_json(ns, payload)
            return payload


# 6. POST /api/recommend-presets
@app.post("/api/recommend-presets")
def recommend_presets_endpoint(
    request: Request,
    image: UploadFile = File(...),
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    is_guest = _is_guest_request(request)

    with admission_controller.byte_reservation() as res:
        raw_bytes = admission_controller.read_bounded_upload(image, res)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty image upload")
        if is_guest:
            _enforce_guest_guard(request, raw_bytes=raw_bytes, consume_daily=False)

        hash_prefix = b"rec_presets_v6_colornet_promax_v5_z3:"
        photo_hash = sha256_bytes(hash_prefix, raw_bytes)
        ns = f"{_cache_ns_prefix(request)}recpresets_{photo_hash}"
        cached = cache_store.get_json(ns)
        if cached is not None:
            cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return cached

        with admission_controller.heavy_slot(wait=True, timeout=6.0):
            try:
                rgb_orig, _, _ = decode_image_bytes(raw_bytes)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid image: {exc}") from exc

            work_rgb, _ = resize_long_edge(rgb_orig, MAX_ANALYSIS_LONG_EDGE)
            zones_mask = run_parsematte_zones(work_rgb)
            person_mask = np.clip(1.0 - zones_mask[2], 0.0, 1.0).astype(np.float32)

            rec = compute_preset_recommendations(
                rgb_orig, person_mask=person_mask, zones_mask=zones_mask
            )
            payload = {
                "photoHash": photo_hash,
                **rec,
                "timingMs": round((time.perf_counter() - t0) * 1000.0, 2),
            }
            cache_store.set_json(ns, payload)
            return payload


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


@app.api_route(
    "/api/{rest:path}",
    methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"],
    include_in_schema=False,
)
def api_not_found(rest: str):
    return JSONResponse(status_code=404, content={"detail": f"API route /api/{rest} not found"})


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
                "service": "Ceivi Studio (曦微影像) L2 Backend",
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
