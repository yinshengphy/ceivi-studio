"""Ceivi Studio (曦微影像) — FastAPI Backend & L2 Open-Source AI Vision Engine.

Mobile-first API surface (docs/mobile-redesign/CONTRACT.md §3): health, portrait analysis (face +
parsing + ABPN, optional RetouchFormer deep retouch), jobs, matting, inpaint and auto-color.
Supports automatic CUDA (Linux RTX 2060 6GB VRAM safe) & CPU execution via `core/device.py`.
"""

from __future__ import annotations

import logging
import mimetypes
import os
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import accounts_repo
from app.admission import AdmissionRejected, admission_controller
from app.algorithms.color_ai import (
    compute_auto_color,
    compute_best_auto_color,
    compute_preset_recommendations,
)
from app.algorithms.deltas import (
    generate_blemish_delta,
    generate_deep_retouch_delta,
    generate_neutral_gray_delta,
    generate_wrinkle_delta,
)
from app.algorithms.inpaint import run_seamless_inpaint
from app.algorithms.matting import compute_portrait_matting
from app.algorithms.portrait import (
    build_semantic_masks,
    build_semantic_masks_parsematte,
    detect_faces,
    segment_selfie_multiclass,
)
from app.algorithms.retouchformer_skin import has_eligible_deep_retouch_faces
from app.auth import AuthResult, auth_guard
from app.cache_store import cache_store, sha256_bytes
from app.config import (
    CACHE_DIR,
    CORS_ALLOW_ORIGIN_REGEX,
    CORS_ALLOW_ORIGINS,
    FRONTEND_DIST_DIR,
    MAX_ANALYSIS_LONG_EDGE,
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
from core.device import DEVICE_INFO, cuda_free_memory_mib, required_model_names_for_device
from core.env import ceivi_env_int
from core.model_manager import StrictModelUnavailableError, model_manager
from core.pro_models import default_color_style, pro_model_manager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ceivi.api")

APP_VERSION = "3.0.0"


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
        if pro_model_manager.is_active("parsematte_pro"):
            pro_model_manager.require_session("parsematte_pro")
        else:
            model_manager.require_model("easyportrait_face_parsing")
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
    superseded_legacy = set()
    if pro_model_manager.is_active("parsematte_pro"):
        superseded_legacy.update(("easyportrait_face_parsing", "mediapipe_selfie_multiclass"))
    if pro_model_manager.is_matting_active():
        superseded_legacy.update(("birefnet_matting", "ben2_matting", "birefnet_lite_matting", "modnet_portrait_matting"))
    if pro_model_manager.is_active("retouchnet_pro"):
        superseded_legacy.update(("abpn_retouch_generator", "abpn_local_detection", "abpn_local_inpainting"))

    required_models = [
        name for name in required_model_names_for_device(DEVICE_INFO) if name not in superseded_legacy
    ]
    missing_required = [
        name for name in required_models if not models_by_name.get(name, {}).get("weightPresent", False)
    ]
    resident_loaded = any(m["loaded"] and m["resident"] for m in os_models) or any(
        p["loaded"] for p in pro_status.values()
    )
    mode = auth_guard.mode()
    db_ready = db.ping() if mode == "account" else True
    status_str = "ok" if (resident_loaded and not missing_required and db_ready) else "degraded"
    # OPTIONAL models never affect `status` / `missing_required_models` (strict policy unchanged).
    deep_status = model_manager.optional_model_status(DEEP_RETOUCH_MODEL)
    features = {
        "deepRetouch": bool(deep_status["available"]),
        "proColor": bool(pro_status["colornet_pro"]["active"]),
        "proParseMatte": bool(pro_status["parsematte_pro"]["active"]),
        "proRetouch": bool(pro_status["retouchnet_pro"]["active"]),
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
        "optional_models": {DEEP_RETOUCH_MODEL: deep_status},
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


# ---------------------------------------------------------------------------
# Optional deep retouch (RetouchFormer) request options
# ---------------------------------------------------------------------------
DEEP_RETOUCH_MODEL = "retouchformer"
DEEP_RETOUCH_DEFAULT_STRENGTH = 0.6
DEEP_RETOUCH_MIN_FREE_MIB = 3000
_TRUTHY = ("1", "true", "yes", "on")


def _deep_retouch_min_free_mib() -> int:
    return max(0, ceivi_env_int("RETOUCHFORMER_MIN_FREE_MB", DEEP_RETOUCH_MIN_FREE_MIB))


def _parse_deep_options(
    request: Optional[Request],
    deep_retouch: Optional[str],
    deep_strength: Optional[str],
) -> Optional[float]:
    """Return the requested deep-retouch strength (0..1), or None when not requested.

    Accepted as multipart form fields or query parameters: `deep_retouch` (bool-ish, default false)
    and `deep_strength` (float 0..1, default 0.6). Strength is quantised to 0.05 so cache keys stay
    stable for slider values.
    """
    if request is not None:
        qp = request.query_params
        if deep_retouch is None:
            deep_retouch = qp.get("deep_retouch")
        if deep_strength is None:
            deep_strength = qp.get("deep_strength")
    if deep_retouch is None or str(deep_retouch).strip().lower() not in _TRUTHY:
        return None
    strength = DEEP_RETOUCH_DEFAULT_STRENGTH
    if deep_strength not in (None, ""):
        try:
            strength = float(deep_strength)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid deep_strength: {deep_strength!r}") from exc
        if not np.isfinite(strength):
            raise HTTPException(status_code=400, detail=f"Invalid deep_strength: {deep_strength!r}")
    return float(round(float(np.clip(strength, 0.0, 1.0)) * 20.0) / 20.0)


def _deep_unavailable_status(strength: float) -> Dict[str, Any]:
    st = model_manager.optional_model_status(DEEP_RETOUCH_MODEL)
    return {
        "requested": True,
        "applied": False,
        "available": False,
        "strength": strength,
        "reason": st.get("reason") or "retouchformer unavailable",
    }


def _resolve_deep_request(deep_strength: Optional[float]) -> tuple:
    """-> (strength to run or None, status dict to attach when requested-but-unavailable or None)."""
    if deep_strength is None:
        return None, None
    if not model_manager.optional_model_status(DEEP_RETOUCH_MODEL)["available"]:
        return None, _deep_unavailable_status(deep_strength)
    return deep_strength, None


def _portrait_hash(raw_bytes: bytes, deep_strength: Optional[float] = None) -> str:
    # v7: lazy analysis (no matting / pose / clean-bg plate in the analysis payload)
    parse_eng = pro_model_manager.active_variant_engine_name("parsematte_pro")
    retouch_eng = pro_model_manager.active_variant_engine_name("retouchnet_pro")
    if parse_eng == "parsematte_pro":
        parsing_tag = "parsematte_pro_v2"
    elif parse_eng:
        parsing_tag = f"{parse_eng}_v1"
    else:
        parsing_tag = DEVICE_INFO.face_parsing_engine
    if retouch_eng == "retouchnet_pro":
        retouch_tag = "_retouchnet_v2"
    elif retouch_eng:
        retouch_tag = f"_{retouch_eng}_v1"
    else:
        retouch_tag = ""
    prefix = f"analyze_v7_lazy_{parsing_tag}{retouch_tag}"
    if deep_strength is not None:
        prefix += f"_deep_v1_s{deep_strength:.2f}"
    return sha256_bytes(f"{prefix}:".encode("utf-8"), raw_bytes)


def _run_portrait_analysis_pipeline(
    raw_bytes: bytes,
    photo_hash: str,
    progress_cb: Optional[ProgressCallback] = None,
    deep_strength: Optional[float] = None,
    *,
    cache_prefix: str = "",
    task_target: Optional[tuple[str, str, str]] = None,
) -> Dict[str, Any]:
    """Lazy portrait analysis: face landmarks + semantic parsing + retouch (+ optional deep retouch).

    When self-trained Pro/Pro-Max weights (`parsematte_pro` / `retouchnet_pro`) are present and
    verified, automatically routes parsing/retouching through the unified FP16 ONNX Pro stack.
    Hair-level matting is computed on demand by `/api/matting` when the background tool is opened.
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

    _step("decoding", "解析图像与色彩空间…", 12)
    rgb_orig, orig_w, orig_h = decode_image_bytes(raw_bytes)
    work_rgb, _ = resize_long_edge(rgb_orig, MAX_ANALYSIS_LONG_EDGE)

    glasses_frame: Optional[np.ndarray] = None
    glasses_lens: Optional[np.ndarray] = None

    if pro_model_manager.is_active("parsematte_pro"):
        from app.algorithms.parsematte_pro import refine_parsematte_small_faces, run_parsematte_full

        parse_label = (
            "Ceivi-Parse-Pro-Max 512px 精细人像解析…"
            if pro_model_manager.active_variant_engine_name("parsematte_pro") == "parse_promax"
            else "Ceivi-ParseMatte-Pro 全身解析与发丝分割…"
        )
        _step("segmentation", parse_label, 26)
        pm_full = run_parsematte_full(work_rgb)

        _step("landmarks", "478 点人脸关键点识别…", 42)
        faces = detect_faces(
            work_rgb,
            hair_mask=pm_full["hair"],
            face_skin_mask=pm_full.get("faceSkinRaw", pm_full["faceSkin"]),
        )

        _step("face_parsing", "Pro-Max 精细五官与眼镜保护解析…", 54)
        pm_refined = refine_parsematte_small_faces(work_rgb, pm_full, faces)
        masks_f = build_semantic_masks_parsematte(work_rgb, faces, pm_refined)
        glasses_frame = pm_refined.get("glassesFrame")
        glasses_lens = pm_refined.get("glassesLens")
    else:
        _step("segmentation", "人像基础分割…", 26)
        seg = segment_selfie_multiclass(work_rgb)

        _step("landmarks", "478 点人脸关键点识别…", 42)
        faces = detect_faces(work_rgb, hair_mask=seg["hair"], face_skin_mask=seg.get("faceSkin"))

        _step("face_parsing", "512px EasyPortrait 精细五官解析…", 54)
        masks_f = build_semantic_masks(work_rgb, faces, precomputed_seg=seg)

    if pro_model_manager.is_active("retouchnet_pro"):
        from app.algorithms.retouchnet_pro import run_retouchnet_pro

        retouch_eng = pro_model_manager.active_variant_engine_name("retouchnet_pro")
        retouch_label = (
            "Ceivi-RetouchNet-Commercial 768px 商业级精修…"
            if retouch_eng == "retouchnet_commercial"
            else (
                "Ceivi-RetouchNet-Pro-Max 768px 商业级精修…"
                if retouch_eng == "retouchnet_promax"
                else "Ceivi-RetouchNet-Pro 神经皮肤精修…"
            )
        )
        _step("abpn_skin", retouch_label, 72)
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
    else:
        _step("abpn_skin", "ABPN 神经中性灰磨皮生成…", 66)
        neutral_gray = generate_neutral_gray_delta(work_rgb, masks_f, faces)

        _step("abpn_blemish", "神经局部祛痘祛斑与祛纹…", 78)
        blemish_rgb = generate_blemish_delta(work_rgb, masks_f, faces, neutral_gray_u8=neutral_gray)
        wrinkle_rgb = generate_wrinkle_delta(work_rgb, masks_f, faces)

    deep_result = None
    deep_info: Optional[Dict[str, Any]] = None
    cacheable = True
    if deep_strength is not None:
        _step("deep_retouch", "RetouchFormer 深度祛瑕融合…", 82)
        evicted_for_deep: List[str] = []
        try:
            needs_gpu_load = (
                DEVICE_INFO.device == "cuda"
                and not model_manager.is_loaded(DEEP_RETOUCH_MODEL)
                and has_eligible_deep_retouch_faces(blemish_rgb, faces, strength=deep_strength)
            )
            if needs_gpu_load:
                min_free_mib = _deep_retouch_min_free_mib()
                free_mib = cuda_free_memory_mib()
                if free_mib is None or free_mib < min_free_mib:
                    evicted_for_deep = model_manager.unload_cuda_models(exclude=(DEEP_RETOUCH_MODEL,))
                    free_mib = cuda_free_memory_mib()
                if free_mib is None or free_mib < min_free_mib:
                    logger.warning(
                        "Skipping RetouchFormer due to low free VRAM (free=%s MiB, min=%d MiB, evicted=%s)",
                        free_mib,
                        min_free_mib,
                        evicted_for_deep,
                    )
                    raise RuntimeError("当前 GPU 可用显存不足，已保留标准祛瑕结果，请稍后重试深度祛瑕")
            # Base = ABPN-cleaned image (local repair + neutral-gray spot blend), so the deep result is a
            # drop-in alternative to blemishDelta with all original high frequencies preserved.
            deep_result = generate_deep_retouch_delta(blemish_rgb, masks_f, faces, strength=deep_strength)
            deep_info = {
                "requested": True,
                "applied": deep_result.faces_processed > 0,
                "available": True,
                "strength": deep_strength,
                "faces": deep_result.faces_processed,
                "provider": model_manager.optional_model_status(DEEP_RETOUCH_MODEL).get("provider"),
                "weightFile": model_manager.weight_path(DEEP_RETOUCH_MODEL).name,
                "timingMs": deep_result.timing_ms,
                "params": deep_result.info,
                "reason": None if deep_result.faces_processed > 0 else deep_result.info.get("skipped", "no_aligned_faces"),
            }
        except Exception as exc:  # optional feature: never fail the whole analysis
            logger.exception("Deep retouch (RetouchFormer) failed; returning ABPN-only result")
            deep_result = None
            cacheable = False
            deep_info = {
                "requested": True,
                "applied": False,
                "available": False,
                "strength": deep_strength,
                "reason": f"deep retouch failed: {exc}",
            }
        finally:
            if evicted_for_deep and not model_manager.is_loaded(DEEP_RETOUCH_MODEL):
                model_manager.schedule_rewarm_residents(evicted_for_deep)

    _step("saving", "写入缓存与纹理打包…", 95)
    mask_urls: Dict[str, str] = {}
    if task_target is not None:
        t_uid, t_pid, t_tid = task_target
        for m_key, m_arr in masks_f.items():
            m_u8 = np.clip(np.round(m_arr * 255.0), 0, 255).astype(np.uint8)
            mask_urls[m_key] = tenant_storage.save_ai_mask_png(t_uid, t_pid, t_tid, f"mask_{m_key}", m_u8)
        neutral_url = tenant_storage.save_ai_rgb_png(t_uid, t_pid, t_tid, "delta_neutral_gray", neutral_gray)
        blemish_url = tenant_storage.save_ai_rgb_jpg(t_uid, t_pid, t_tid, "delta_blemish", blemish_rgb, quality=94)
        wrinkle_url = tenant_storage.save_ai_rgb_jpg(t_uid, t_pid, t_tid, "delta_wrinkle", wrinkle_rgb, quality=94)
    else:
        for m_key, m_arr in masks_f.items():
            m_u8 = np.clip(np.round(m_arr * 255.0), 0, 255).astype(np.uint8)
            mask_urls[m_key] = cache_store.save_mask_png(ns, f"mask_{m_key}", m_u8)

        neutral_url = cache_store.save_rgb_png(ns, "delta_neutral_gray", neutral_gray)
        blemish_url = cache_store.save_rgb_jpg(ns, "delta_blemish", blemish_rgb, quality=94)
        wrinkle_url = cache_store.save_rgb_jpg(ns, "delta_wrinkle", wrinkle_rgb, quality=94)

    deltas: Dict[str, str] = {
        "neutralGrayDelta": neutral_url,
        "blemishDelta": blemish_url,
        "wrinkleDelta": wrinkle_url,
    }
    if deep_result is not None:
        imp_u8 = np.clip(np.round(deep_result.imperfection_mask * 255.0), 0, 255).astype(np.uint8)
        if task_target is not None:
            t_uid, t_pid, t_tid = task_target
            deltas["deepRetouchDelta"] = tenant_storage.save_ai_rgb_jpg(
                t_uid, t_pid, t_tid, "delta_deep_retouch", deep_result.rgb, quality=94
            )
            deltas["imperfectionMask"] = tenant_storage.save_ai_mask_png(
                t_uid, t_pid, t_tid, "mask_imperfection", imp_u8
            )
        else:
            deltas["deepRetouchDelta"] = cache_store.save_rgb_jpg(ns, "delta_deep_retouch", deep_result.rgb, quality=94)
            deltas["imperfectionMask"] = cache_store.save_mask_png(ns, "mask_imperfection", imp_u8)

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
    if deep_info is not None:
        payload["deepRetouch"] = deep_info
    if cacheable and task_target is None:
        cache_store.set_json(ns, payload)
    return payload


def _analyze_persisted_task(
    task: Dict[str, Any],
    raw_bytes: bytes,
    progress_cb: ProgressCallback,
) -> tuple[Dict[str, Any], bool]:
    want_deep = bool(task.get("deep_retouch_requested"))
    req_strength = float(task.get("deep_retouch_strength") or DEEP_RETOUCH_DEFAULT_STRENGTH) if want_deep else None
    run_strength, deep_status = _resolve_deep_request(req_strength)
    photo_hash = _portrait_hash(raw_bytes, run_strength)
    payload = _run_portrait_analysis_pipeline(
        raw_bytes,
        photo_hash,
        progress_cb=progress_cb,
        deep_strength=run_strength,
        task_target=(task["user_id"], task["project_id"], task["id"]),
    )
    payload = _attach_deep_status(payload, deep_status)
    deep_info = payload.get("deepRetouch") or {}
    deep_applied = bool(deep_info.get("applied"))
    deltas = payload.get("deltas") or {}
    ai_assets: Dict[str, Any] = {
        "status": "ready",
        "photoHash": payload["photoHash"],
        "faces": payload.get("faces") or [],
        "pose": None,
        "poses": [],
        "masks": payload.get("masks") or {},
        "neutralGrayDelta": deltas.get("neutralGrayDelta"),
        "blemishDelta": deltas.get("deepRetouchDelta") if deep_applied else deltas.get("blemishDelta"),
        "standardBlemishDelta": deltas.get("blemishDelta"),
        "deepRetouchDelta": deltas.get("deepRetouchDelta"),
        "imperfectionMask": deltas.get("imperfectionMask"),
        "wrinkleDelta": deltas.get("wrinkleDelta"),
        "deepRetouch": deep_info or None,
        "timingMs": payload.get("timingMs"),
    }
    return ai_assets, deep_applied


def _attach_deep_status(payload: Dict[str, Any], deep_status: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Attach a requested-but-unavailable deepRetouch status to a (possibly cached) ABPN-only payload."""
    if deep_status is None:
        return payload
    out = dict(payload)
    out["deepRetouch"] = deep_status
    return out


# ---------------------------------------------------------------------------
# 2. POST /api/analyze/portrait (sync) & Async Job Routes (Cloudflare-safe!)
# ---------------------------------------------------------------------------
@app.post("/api/analyze/portrait")
def analyze_portrait(
    request: Request,
    image: UploadFile = File(...),
    deep_retouch: Optional[str] = Form(default=None),
    deep_strength: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    is_guest = _is_guest_request(request)
    requested_strength = None if is_guest else _parse_deep_options(request, deep_retouch, deep_strength)
    with admission_controller.byte_reservation() as res:
        raw_bytes = admission_controller.read_bounded_upload(image, res)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty image upload")
        if is_guest:
            _enforce_guest_guard(request, raw_bytes=raw_bytes, consume_daily=True)

        run_strength, deep_status = _resolve_deep_request(requested_strength)
        photo_hash = _portrait_hash(raw_bytes, run_strength)
        cache_prefix = _cache_ns_prefix(request)
        cached = cache_store.get_json(f"{cache_prefix}portrait_{photo_hash}")
        if cached is not None:
            cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
            return _attach_deep_status(cached, deep_status)

        with admission_controller.heavy_slot():
            try:
                if cache_prefix:
                    payload = _run_portrait_analysis_pipeline(
                        raw_bytes,
                        photo_hash,
                        deep_strength=run_strength,
                        cache_prefix=cache_prefix,
                    )
                else:
                    payload = _run_portrait_analysis_pipeline(
                        raw_bytes,
                        photo_hash,
                        deep_strength=run_strength,
                    )
                return _attach_deep_status(payload, deep_status)
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Portrait analysis failed: {exc}") from exc


@app.post("/api/analyze/portrait/jobs")
def submit_analyze_portrait_job(
    request: Request,
    image: UploadFile = File(...),
    deep_retouch: Optional[str] = Form(default=None),
    deep_strength: Optional[str] = Form(default=None),
) -> JSONResponse:
    """Async job submission for public HTTPS / Cloudflare Tunnel / Traefik paths.

    Returns 200 with completed payload immediately on cache hit, or 202 Accepted in <50ms
    with a pollable jobId so slow CPU inference never triggers a 524/504 gateway timeout.
    Enforces hard admission caps on active/queued jobs and aggregate in-flight upload bytes
    while preserving duplicate-submission deduplication even when saturated.
    Optional `deep_retouch` / `deep_strength` (form or query) enable RetouchFormer deep retouch.
    """
    t0 = time.perf_counter()
    is_guest = _is_guest_request(request)
    requested_strength = None if is_guest else _parse_deep_options(request, deep_retouch, deep_strength)
    with admission_controller.byte_reservation() as res:
        raw_bytes = admission_controller.read_bounded_upload(image, res)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty image upload")
        if is_guest:
            _enforce_guest_guard(request, raw_bytes=raw_bytes, consume_daily=True)

        run_strength, deep_status = _resolve_deep_request(requested_strength)
        photo_hash = _portrait_hash(raw_bytes, run_strength)
        owner_uid = _owner_user_id(request)
        cache_prefix = _cache_ns_prefix(request)
        base_dedupe = f"{cache_prefix}{photo_hash}"
        dedupe_key = base_dedupe if deep_status is None else f"{base_dedupe}:deep_unavailable"

        # Preserve duplicate submission coalescing even when queue is saturated
        existing = job_manager.get_active_by_key(dedupe_key)
        if existing is not None:
            return JSONResponse(status_code=202, content=existing)

        cached = cache_store.get_json(f"{cache_prefix}portrait_{photo_hash}")
        if cached is not None:
            cached["timingMs"] = round((time.perf_counter() - t0) * 1000.0, 2)
            job_data = job_manager.submit_completed(
                "analyze_portrait",
                dedupe_key,
                _attach_deep_status(cached, deep_status),
                owner_user_id=owner_uid,
            )
            return JSONResponse(status_code=200, content=job_data)

        # Validate image header quickly before queueing
        try:
            decode_image_bytes(raw_bytes)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid image format: {exc}") from exc

        def _run_job(cb: ProgressCallback) -> Dict[str, Any]:
            if cache_prefix:
                res_payload = _run_portrait_analysis_pipeline(
                    raw_bytes,
                    photo_hash,
                    progress_cb=cb,
                    deep_strength=run_strength,
                    cache_prefix=cache_prefix,
                )
            else:
                res_payload = _run_portrait_analysis_pipeline(
                    raw_bytes,
                    photo_hash,
                    progress_cb=cb,
                    deep_strength=run_strength,
                )
            return _attach_deep_status(res_payload, deep_status)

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

        use_parsematte = pro_model_manager.is_matting_active()
        use_ben2_prior = (
            not use_parsematte
            and DEVICE_INFO.matting_engine == "ben2"
            and pro_model_manager.is_active("parsematte_pro")
        )
        prefix = (
            b"matting_v5_parsematte_pro:"
            if use_parsematte
            else (
                b"matting_v5_ben2_pm:"
                if use_ben2_prior
                else f"matting_v4_{DEVICE_INFO.matting_engine}:".encode("utf-8")
            )
        )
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
            seg = None
            if not use_parsematte and DEVICE_INFO.matting_engine == "modnet":
                if pro_model_manager.is_active("parsematte_pro"):
                    from app.algorithms.parsematte_pro import run_parsematte_full

                    seg = run_parsematte_full(work_rgb)
                else:
                    seg = segment_selfie_multiclass(work_rgb)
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
# 4. POST /api/inpaint
# ---------------------------------------------------------------------------
@app.post("/api/inpaint")
def inpaint_endpoint(
    request: Request,
    image: UploadFile = File(...),
    mask: UploadFile = File(...),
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
        img_bytes = admission_controller.read_bounded_upload(image, res)
        mask_bytes = admission_controller.read_bounded_upload(mask, res)
        if not img_bytes or not mask_bytes:
            raise HTTPException(status_code=400, detail="Both image and mask files are required")
        if is_guest:
            _enforce_guest_guard(request, raw_bytes=img_bytes, consume_daily=False)

        combo_hash = sha256_bytes(b"inpaint_v3_lama:", img_bytes, b"::mask::", mask_bytes)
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

            work_rgb, _ = resize_long_edge(rgb_orig, MAX_ANALYSIS_LONG_EDGE)
            wh, ww = work_rgb.shape[:2]

            try:
                mask_f = decode_mask_bytes(mask_bytes, target_w=ww, target_h=wh)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid mask image: {exc}") from exc

            repaired = run_seamless_inpaint(work_rgb, mask_f)
            if task_row is not None and owner_uid:
                pid = task_row["project_id"]
                tid = task_row["id"]
                res_url = tenant_storage.save_ai_rgb_jpg(
                    owner_uid, pid, tid, f"inpaint_{combo_hash[:12]}", repaired, quality=94
                )
                total_bytes = tenant_storage.measure_task_bytes(owner_uid, pid, tid)
                accounts_repo.merge_task_ai_fields(
                    owner_uid, tid, {"inpaintResultUrl": res_url}, file_bytes=total_bytes
                )
            else:
                res_url = cache_store.save_rgb_jpg(ns, "inpaint_result", repaired, quality=94)

            payload = {
                "photoHash": combo_hash,
                "resultUrl": res_url,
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

        effective_style: Optional[int] = None
        for cand_style in (style_idx, default_style, 0):
            if pro_model_manager.is_active("colornet_pro", style=cand_style):
                effective_style = cand_style
                break

        color_engine_tag = (
            pro_model_manager.active_variant_engine_name("colornet_pro", style=effective_style)
            if effective_style is not None
            else None
        )
        lut_zones = (
            pro_model_manager.colornet_lut_zones(style=effective_style)
            if effective_style is not None
            else 0
        )
        use_pm_mask = (
            effective_style is not None
            and DEVICE_INFO.device == "cuda"
            and pro_model_manager.is_active("parsematte_pro")
        )
        hash_prefix = (
            f"autocolor_v6_{color_engine_tag or 'colornet_pro'}_z{lut_zones}_s{effective_style}_{'m1' if use_pm_mask else 'm0'}:".encode(
                "utf-8"
            )
            if effective_style is not None
            else b"autocolor_v3:"
        )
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

            person_mask: Optional[np.ndarray] = None
            zones_mask: Optional[np.ndarray] = None
            if use_pm_mask:
                try:
                    work_rgb, _ = resize_long_edge(rgb_orig, MAX_ANALYSIS_LONG_EDGE)
                    if lut_zones == 3:
                        from app.algorithms.parsematte_pro import run_parsematte_zones

                        zones_mask = run_parsematte_zones(work_rgb)
                        person_mask = np.clip(1.0 - zones_mask[2], 0.0, 1.0).astype(np.float32)
                    else:
                        from app.algorithms.parsematte_pro import run_parsematte_alpha

                        person_mask = run_parsematte_alpha(work_rgb)
                except Exception as exc:
                    logger.warning("Parse-Pro-Max mask for auto-color skipped: %s", exc)
                    person_mask = None
                    zones_mask = None

            params = compute_best_auto_color(
                rgb_orig, person_mask=person_mask, zones_mask=zones_mask, style=effective_style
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

        active_styles = pro_model_manager.available_color_styles()
        color_engine_tag = (
            pro_model_manager.active_variant_engine_name("colornet_pro")
            if active_styles
            else "rule"
        ) or "rule"
        lut_zones = pro_model_manager.colornet_lut_zones() if active_styles else 0
        use_pm_mask = (
            bool(active_styles)
            and DEVICE_INFO.device == "cuda"
            and pro_model_manager.is_active("parsematte_pro")
        )
        style_sig = ",".join(str(s) for s in active_styles) if active_styles else "rule"
        hash_prefix = f"rec_presets_v3_{color_engine_tag}_z{lut_zones}_{style_sig}_{'m1' if use_pm_mask else 'm0'}:".encode(
            "utf-8"
        )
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

            person_mask: Optional[np.ndarray] = None
            zones_mask: Optional[np.ndarray] = None
            if use_pm_mask:
                try:
                    work_rgb, _ = resize_long_edge(rgb_orig, MAX_ANALYSIS_LONG_EDGE)
                    if lut_zones == 3:
                        from app.algorithms.parsematte_pro import run_parsematte_zones

                        zones_mask = run_parsematte_zones(work_rgb)
                        person_mask = np.clip(1.0 - zones_mask[2], 0.0, 1.0).astype(np.float32)
                    else:
                        from app.algorithms.parsematte_pro import run_parsematte_alpha

                        person_mask = run_parsematte_alpha(work_rgb)
                except Exception as exc:
                    logger.warning("Parse-Pro-Max mask for recommend-presets skipped: %s", exc)
                    person_mask = None
                    zones_mask = None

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
