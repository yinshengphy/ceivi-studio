"""v2.6.1 Pre-Internet-Exposure Release Gate Tests:
  - Gate 1: Hard admission limits (active+queued jobs, legacy heavy concurrency,
            single upload size, aggregate in-flight upload memory), duplicate-submission
            coalescing under saturation, responsive /api/health, and clean recovery.
  - Gate 2: Fail-closed authentication (`cloudflare_access` RS256 JWKS via header/cookie
            and `proxy_header` shared secret + user header) blocking unauthenticated
            uploads, `/api/jobs/*`, and `/api/cache/*`, plus sanitized `/api/health`.
  - Weight Integrity: Pinned `weights_manifest.json` SHA-256 verification and tamper rejection.
"""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.admission import admission_controller
from app.auth import auth_guard
from app.job_queue import job_manager
from app.main import app
from core.model_manager import WEIGHTS_MANIFEST_PATH, model_manager

client = TestClient(app)


def _make_jpeg_bytes(seed: int = 0, w: int = 160, h: int = 160) -> bytes:
    rng = np.random.default_rng(seed)
    img = rng.integers(40, 220, size=(h, w, 3), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    assert ok
    return enc.tobytes()


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _generate_ephemeral_cf_access_keys() -> Tuple[rsa.RSAPrivateKey, str, str]:
    """Generate an ephemeral RSA-2048 keypair + JWKS JSON (zero hardcoded secrets)."""
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub_nums = priv.public_key().public_numbers()
    n_bytes = pub_nums.n.to_bytes((pub_nums.n.bit_length() + 7) // 8, "big")
    e_bytes = pub_nums.e.to_bytes((pub_nums.e.bit_length() + 7) // 8, "big")
    kid = "ephemeral-test-kid-01"
    jwks = {
        "keys": [
            {
                "kty": "RSA",
                "kid": kid,
                "alg": "RS256",
                "use": "sig",
                "n": _b64url(n_bytes),
                "e": _b64url(e_bytes),
            }
        ]
    }
    return priv, kid, json.dumps(jwks)


def _sign_cf_jwt(
    priv: rsa.RSAPrivateKey,
    kid: str,
    *,
    iss: str,
    aud: str,
    email: str = "tester@example.invalid",
    exp_offset: int = 300,
) -> str:
    now = int(time.time())
    hdr = _b64url(json.dumps({"alg": "RS256", "kid": kid, "typ": "JWT"}).encode("utf-8"))
    pld = _b64url(
        json.dumps(
            {
                "iss": iss,
                "aud": [aud],
                "email": email,
                "sub": "sub-test-user",
                "iat": now,
                "nbf": now - 10,
                "exp": now + exp_offset,
            }
        ).encode("utf-8")
    )
    signing_input = f"{hdr}.{pld}".encode("ascii")
    sig = priv.sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
    return f"{hdr}.{pld}.{_b64url(sig)}"


@pytest.fixture(autouse=True)
def _restore_admission_and_auth_state():
    orig_env = dict(os.environ)
    orig_heavy = admission_controller.max_concurrent_heavy
    orig_jobs = admission_controller.max_queued_jobs
    orig_up = admission_controller.max_upload_bytes
    orig_inflight = admission_controller.max_inflight_upload_bytes
    try:
        os.environ["CEIVI_AUTH_MODE"] = "off"
        os.environ["CEIVI_AUTH_PROTECT_FRONTEND"] = "0"
        auth_guard.clear_jwks_cache()
        yield
    finally:
        os.environ.clear()
        os.environ.update(orig_env)
        auth_guard.clear_jwks_cache()
        admission_controller.configure(
            max_concurrent_heavy=orig_heavy,
            max_queued_jobs=orig_jobs,
            max_upload_bytes=orig_up,
            max_inflight_upload_bytes=orig_inflight,
        )


# ---------------------------------------------------------------------------
# GATE 1: Hard Admission Limits, Deduplication Under Saturation & Recovery
# ---------------------------------------------------------------------------
def test_gate1_job_queue_saturation_dedupe_health_and_recovery(monkeypatch):
    """When active+queued jobs hit max_queued_jobs:
    - New distinct job gets explicit recoverable 429 + Retry-After + retryable=True
    - Duplicate submission for an already-queued photo STILL coalesces (202 same jobId)
    - /api/health stays fast (200 OK) while saturated
    - After jobs finish, normal admission succeeds cleanly and inflight bytes return to 0.
    """
    admission_controller.configure(max_queued_jobs=2, max_concurrent_heavy=2)
    gate_release = threading.Event()
    job1_started = threading.Event()

    def _fake_slow_pipeline(_raw: bytes, photo_hash: str, progress_cb=None, deep_strength=None):
        if progress_cb:
            progress_cb("running", "模拟慢速推理…", 50)
        job1_started.set()
        gate_release.wait(timeout=10.0)
        return {
            "photoHash": photo_hash,
            "width": 160,
            "height": 160,
            "faces": [],
            "masks": {},
            "deltas": {"neutralGrayDelta": "", "blemishDelta": "", "wrinkleDelta": ""},
            "timingMs": 50.0,
        }

    import app.main as main_mod

    monkeypatch.setattr(main_mod, "_run_portrait_analysis_pipeline", _fake_slow_pipeline)

    img1 = _make_jpeg_bytes(seed=101)
    img2 = _make_jpeg_bytes(seed=102)
    img3 = _make_jpeg_bytes(seed=103)

    try:
        # 1. Submit 2 distinct jobs -> fills max_queued_jobs=2
        r1 = client.post("/api/analyze/portrait/jobs", files={"image": ("p1.jpg", img1, "image/jpeg")})
        assert r1.status_code == 202, r1.text
        jid1 = r1.json()["jobId"]
        assert job1_started.wait(timeout=5.0)

        r2 = client.post("/api/analyze/portrait/jobs", files={"image": ("p2.jpg", img2, "image/jpeg")})
        assert r2.status_code == 202, r2.text
        jid2 = r2.json()["jobId"]
        assert jid2 != jid1

        # 2. 3rd distinct photo MUST be rejected with 429 + Retry-After + retryable=True
        r3 = client.post("/api/analyze/portrait/jobs", files={"image": ("p3.jpg", img3, "image/jpeg")})
        assert r3.status_code == 429, r3.text
        assert int(r3.headers.get("Retry-After", "0")) >= 1
        body3 = r3.json()
        assert body3["code"] == "job_queue_saturated"
        assert body3["retryable"] is True

        # 3. Duplicate submission of img2 while queue is SATURATED MUST still coalesce (202 same jobId!)
        r2_dup = client.post("/api/analyze/portrait/jobs", files={"image": ("p2.jpg", img2, "image/jpeg")})
        assert r2_dup.status_code == 202, r2_dup.text
        assert r2_dup.json()["jobId"] == jid2

        # 4. /api/health MUST stay fast & responsive while saturated
        t0 = time.perf_counter()
        rh = client.get("/api/health")
        health_ms = (time.perf_counter() - t0) * 1000.0
        assert rh.status_code == 200
        assert health_ms < 1000.0
        hdata = rh.json()
        assert hdata["admission"]["activeQueuedJobs"] == 2
        assert hdata["admission"]["inflightUploadBytes"] == len(img1) + len(img2)

        # 5. Release blocked jobs & wait for completion
        gate_release.set()
        for jid in (jid1, jid2):
            for _ in range(50):
                rj = client.get(f"/api/jobs/{jid}")
                assert rj.status_code == 200
                if rj.json()["status"] == "completed":
                    break
                time.sleep(0.05)
            assert rj.json()["status"] == "completed"

        # 6. Verify recovery: inflight bytes back to 0 and img3 is now admitted normally!
        rh_after = client.get("/api/health").json()
        assert rh_after["admission"]["activeQueuedJobs"] == 0
        assert rh_after["admission"]["inflightUploadBytes"] == 0

        r3_ok = client.post("/api/analyze/portrait/jobs", files={"image": ("p3.jpg", img3, "image/jpeg")})
        assert r3_ok.status_code == 202, r3_ok.text
        jid3 = r3_ok.json()["jobId"]
        for _ in range(50):
            rj3 = client.get(f"/api/jobs/{jid3}")
            if rj3.json()["status"] == "completed":
                break
            time.sleep(0.05)
        assert rj3.json()["status"] == "completed"
    finally:
        gate_release.set()


def test_gate1_legacy_heavy_concurrency_and_upload_memory_bounds(monkeypatch):
    """Prove sync heavy endpoints share max_concurrent_heavy (503 on saturation),
    enforce single-file max_upload_bytes (413), and enforce aggregate inflight upload RAM (429),
    then recover cleanly.
    """
    import app.main as main_mod

    monkeypatch.setattr(
        main_mod,
        "run_parsematte_zones",
        lambda rgb: np.stack(
            [
                np.zeros(rgb.shape[:2], dtype=np.float32),
                np.zeros(rgb.shape[:2], dtype=np.float32),
                np.ones(rgb.shape[:2], dtype=np.float32),
            ],
            axis=0,
        ),
    )
    monkeypatch.setattr(
        main_mod,
        "compute_best_auto_color",
        lambda rgb, **kwargs: {
            "temp": 0.0,
            "tint": 0.0,
            "exposure": 0.1,
            "contrast": 0.0,
            "highlights": 0.0,
            "shadows": 0.0,
            "whites": 0.0,
            "blacks": 0.0,
            "clarity": 0.0,
            "vibrance": 0.0,
            "sceneLabel": "测试场景",
            "engine": "colornet_promax_v5",
            "style": 0,
            "lutZones": 3,
            "dualLut": False,
        },
    )

    img_a = _make_jpeg_bytes(seed=201, w=120, h=120)
    img_b = _make_jpeg_bytes(seed=202, w=120, h=120)

    # A. Single upload oversize -> 413
    admission_controller.configure(max_upload_bytes=1024, max_inflight_upload_bytes=64 * 1024 * 1024)
    r_big = client.post("/api/auto-color", files={"image": ("big.jpg", img_a, "image/jpeg")})
    assert r_big.status_code == 413
    assert r_big.json()["code"] == "upload_too_large"
    assert r_big.json()["retryable"] is False

    # B. Aggregate in-flight upload memory saturation -> 429 + Retry-After, then recover!
    admission_controller.configure(max_upload_bytes=1024 * 1024, max_inflight_upload_bytes=len(img_a) + 512)
    with admission_controller.byte_reservation() as held:
        held.add(len(img_a))
        r_mem = client.post("/api/auto-color", files={"image": ("b.jpg", img_b, "image/jpeg")})
        assert r_mem.status_code == 429, r_mem.text
        assert r_mem.json()["code"] == "upload_memory_saturated"
        assert r_mem.json()["retryable"] is True
        assert int(r_mem.headers.get("Retry-After", "0")) >= 1
    # Released -> normal admission succeeds immediately!
    r_mem_ok = client.post("/api/auto-color", files={"image": ("b.jpg", img_b, "image/jpeg")})
    assert r_mem_ok.status_code == 200, r_mem_ok.text

    # C. Sync heavy concurrency saturation -> 503 + Retry-After, then recover!
    admission_controller.configure(max_concurrent_heavy=1, max_inflight_upload_bytes=64 * 1024 * 1024)
    with admission_controller.heavy_slot():
        img_c = _make_jpeg_bytes(seed=203, w=120, h=120)
        r_sync_busy = client.post("/api/analyze/portrait", files={"image": ("c.jpg", img_c, "image/jpeg")})
        assert r_sync_busy.status_code == 503, r_sync_busy.text
        assert r_sync_busy.json()["code"] == "heavy_concurrency_saturated"
        assert r_sync_busy.json()["retryable"] is True
        assert int(r_sync_busy.headers.get("Retry-After", "0")) >= 1

        # /api/matting and /api/auto-color also respect the shared heavy concurrency cap
        r_mat_busy = client.post("/api/matting", files={"image": ("c.jpg", img_c, "image/jpeg")})
        assert r_mat_busy.status_code == 503
        r_ac_busy = client.post("/api/auto-color", files={"image": ("c.jpg", img_c, "image/jpeg")})
        assert r_ac_busy.status_code == 503

        # /api/health still responds 200 OK while saturated
        assert client.get("/api/health").status_code == 200

    # After heavy slot released -> route recovers cleanly
    img_d = _make_jpeg_bytes(seed=204, w=120, h=120)
    r_recover = client.post("/api/auto-color", files={"image": ("d.jpg", img_d, "image/jpeg")})
    assert r_recover.status_code == 200
    assert admission_controller.stats(job_manager.active_count())["inflightUploadBytes"] == 0


# ---------------------------------------------------------------------------
# GATE 2: Fail-Closed Private HTTPS Trial Authentication
# ---------------------------------------------------------------------------
def test_gate2_fail_closed_misconfigured_auth_modes():
    """Missing config or invalid auth mode MUST fail closed (503) — never fail open!"""
    img = _make_jpeg_bytes(seed=301)

    # 1. Invalid CEIVI_AUTH_MODE -> 503 fail-closed
    os.environ["CEIVI_AUTH_MODE"] = "typo_mode"
    r = client.post("/api/auto-color", files={"image": ("a.jpg", img, "image/jpeg")})
    assert r.status_code == 503
    assert r.json()["code"] == "auth_misconfigured"

    # 2. proxy_header without secret -> 503 fail-closed
    os.environ["CEIVI_AUTH_MODE"] = "proxy_header"
    os.environ.pop("CEIVI_PROXY_SHARED_SECRET", None)
    r2 = client.post("/api/auto-color", files={"image": ("a.jpg", img, "image/jpeg")})
    assert r2.status_code == 503

    # 3. cloudflare_access with valid-looking header but missing AUD/team domain -> 503 fail-closed
    os.environ["CEIVI_AUTH_MODE"] = "cloudflare_access"
    os.environ.pop("CEIVI_CF_ACCESS_TEAM_DOMAIN", None)
    os.environ.pop("CEIVI_CF_ACCESS_AUD", None)
    r3 = client.post(
        "/api/auto-color",
        headers={"Cf-Access-Jwt-Assertion": "a.b.c"},
        files={"image": ("a.jpg", img, "image/jpeg")},
    )
    assert r3.status_code == 503


def test_gate2_cloudflare_access_blocks_unauth_upload_jobs_and_cache(monkeypatch):
    """In `cloudflare_access` mode:
    - Unauthenticated requests CANNOT upload, read /api/jobs/{id}, or read /api/cache/* (401)
    - /api/health returns 200 sanitized JSON without leaking RSS/models/cacheStats
    - Valid RS256 Cloudflare Access JWT (header OR CF_Authorization cookie) succeeds across
      upload, job polling, and /api/cache/* reads with Cache-Control: private!
    """
    import app.main as main_mod

    priv, kid, jwks_json = _generate_ephemeral_cf_access_keys()
    team_domain = "trial-team.cloudflareaccess.com"
    expected_iss = f"https://{team_domain}"
    expected_aud = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

    os.environ["CEIVI_AUTH_MODE"] = "cloudflare_access"
    os.environ["CEIVI_AUTH_PROTECT_FRONTEND"] = "1"
    os.environ["CEIVI_CF_ACCESS_TEAM_DOMAIN"] = team_domain
    os.environ["CEIVI_CF_ACCESS_AUD"] = expected_aud
    os.environ["CEIVI_CF_ACCESS_JWKS_JSON"] = jwks_json
    auth_guard.clear_jwks_cache()

    valid_jwt = _sign_cf_jwt(priv, kid, iss=expected_iss, aud=expected_aud)
    expired_jwt = _sign_cf_jwt(priv, kid, iss=expected_iss, aud=expected_aud, exp_offset=-120)
    wrong_aud_jwt = _sign_cf_jwt(priv, kid, iss=expected_iss, aud="wrong-aud-value")

    img = _make_jpeg_bytes(seed=302, w=128, h=128)
    mask_png = cv2.imencode(".png", np.full((128, 128), 255, dtype=np.uint8))[1].tobytes()
    monkeypatch.setattr(main_mod, "run_seamless_inpaint", lambda rgb, mask_f: rgb.copy())

    # 1. Unauthenticated /api/health -> 200 sanitized (NO models/rss/cacheStats leak, features present)
    rh_unauth = client.get("/api/health")
    assert rh_unauth.status_code == 200
    h_unauth = rh_unauth.json()
    assert h_unauth["authMode"] == "cloudflare_access"
    assert h_unauth["authConfigured"] is True
    assert "deepRetouch" not in h_unauth["features"]
    assert isinstance(h_unauth["features"]["proColor"], bool)
    assert "rss_mb" not in h_unauth
    assert "cacheStats" not in h_unauth

    # 2. Unauthenticated frontend, upload, expired JWT, wrong AUD -> 401
    assert client.get("/").status_code == 401
    assert client.post("/api/analyze/portrait/jobs", files={"image": ("p.jpg", img, "image/jpeg")}).status_code == 401
    assert (
        client.post(
            "/api/auto-color",
            headers={"Cf-Access-Jwt-Assertion": expired_jwt},
            files={"image": ("p.jpg", img, "image/jpeg")},
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/api/auto-color",
            headers={"Cf-Access-Jwt-Assertion": wrong_aud_jwt},
            files={"image": ("p.jpg", img, "image/jpeg")},
        ).status_code
        == 401
    )

    # 3. Authenticated upload via header produces a real /api/cache/* file
    r_inp = client.post(
        "/api/inpaint",
        headers={"Cf-Access-Jwt-Assertion": valid_jwt},
        files={
            "image": ("p.jpg", img, "image/jpeg"),
            "mask": ("m.png", mask_png, "image/png"),
        },
    )
    assert r_inp.status_code == 200, r_inp.text
    cache_url = r_inp.json()["resultUrl"]
    assert cache_url.startswith("/api/cache/")

    # 4. Unauthenticated read of that EXACT /api/cache/* artifact MUST be 401!
    r_cache_unauth = client.get(cache_url)
    assert r_cache_unauth.status_code == 401

    # 5. Authenticated read of /api/cache/* via CF_Authorization cookie MUST be 200 + private cache-control!
    r_cache_auth = client.get(cache_url, cookies={"CF_Authorization": valid_jwt})
    assert r_cache_auth.status_code == 200
    assert "private" in r_cache_auth.headers.get("Cache-Control", "")

    # 6. Authenticated job submission + unauthenticated job status read MUST be 401!
    monkeypatch.setattr(
        main_mod,
        "_run_portrait_analysis_pipeline",
        lambda _raw, ph, progress_cb=None, **kwargs: {
            "photoHash": ph,
            "width": 128,
            "height": 128,
            "faces": [],
            "masks": {},
            "deltas": {"neutralGrayDelta": "", "blemishDelta": "", "wrinkleDelta": ""},
            "timingMs": 5.0,
        },
    )
    r_job = client.post(
        "/api/analyze/portrait/jobs",
        headers={"Cf-Access-Jwt-Assertion": valid_jwt},
        files={"image": ("p.jpg", img, "image/jpeg")},
    )
    assert r_job.status_code in (200, 202)
    jid = r_job.json()["jobId"]

    assert client.get(f"/api/jobs/{jid}").status_code == 401
    assert client.get(f"/api/jobs/{jid}", cookies={"CF_Authorization": valid_jwt}).status_code == 200


def test_gate2_proxy_header_mode_fail_closed_and_success(monkeypatch):
    """In `proxy_header` mode, constant-time shared secret + user header are strictly required."""
    import app.main as main_mod

    ephemeral_secret = "ephemeral-unit-test-shared-secret-32chars"
    os.environ["CEIVI_AUTH_MODE"] = "proxy_header"
    os.environ["CEIVI_PROXY_SHARED_SECRET"] = ephemeral_secret
    os.environ["CEIVI_PROXY_SECRET_HEADER"] = "X-Ceivi-Proxy-Secret"
    os.environ["CEIVI_AUTH_USER_HEADER"] = "X-Forwarded-User"

    img = _make_jpeg_bytes(seed=303, w=128, h=128)
    mask_png = cv2.imencode(".png", np.full((128, 128), 255, dtype=np.uint8))[1].tobytes()
    monkeypatch.setattr(main_mod, "run_seamless_inpaint", lambda rgb, mask_f: rgb.copy())

    # Missing secret -> 401
    assert client.post("/api/auto-color", files={"image": ("a.jpg", img, "image/jpeg")}).status_code == 401
    # Wrong secret -> 401
    assert (
        client.post(
            "/api/auto-color",
            headers={"X-Ceivi-Proxy-Secret": "wrong-secret-value-1234", "X-Forwarded-User": "alice"},
            files={"image": ("a.jpg", img, "image/jpeg")},
        ).status_code
        == 401
    )
    # Valid secret but missing user header -> 401
    assert (
        client.post(
            "/api/auto-color",
            headers={"X-Ceivi-Proxy-Secret": ephemeral_secret},
            files={"image": ("a.jpg", img, "image/jpeg")},
        ).status_code
        == 401
    )

    # Valid secret + user header -> 200 + private cache
    ok_headers = {"X-Ceivi-Proxy-Secret": ephemeral_secret, "X-Forwarded-User": "alice@trial.invalid"}
    r_ok = client.post(
        "/api/inpaint",
        headers=ok_headers,
        files={
            "image": ("a.jpg", img, "image/jpeg"),
            "mask": ("m.png", mask_png, "image/png"),
        },
    )
    assert r_ok.status_code == 200, r_ok.text
    cache_url = r_ok.json()["resultUrl"]

    assert client.get(cache_url).status_code == 401
    r_cache = client.get(cache_url, headers=ok_headers)
    assert r_cache.status_code == 200
    assert "private" in r_cache.headers.get("Cache-Control", "")


# ---------------------------------------------------------------------------
# WEIGHT INTEGRITY: Pinned SHA-256 Manifest Verification & Tamper Rejection
# ---------------------------------------------------------------------------
def test_weights_manifest_sha256_verify_and_tamper_rejection():
    """All weights are pinned in weights_manifest.json, --verify-only succeeds on local weights,
    and tampered files are strictly rejected by verify_weight_integrity().
    """
    from app.config import MODEL_SPECS

    manifest = json.loads(WEIGHTS_MANIFEST_PATH.read_text(encoding="utf-8"))["models"]
    assert len(manifest) == len(MODEL_SPECS) == 2
    for name, entry in manifest.items():
        assert len(entry["sha256"]) == 64, f"Invalid SHA-256 for {name}"
        assert entry["sizeBytes"] > 10_000, f"Invalid byte size for {name}"

    # Verify tamper rejection on a temporary fake weight file
    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tf:
        tf.write(b"tampered-corrupted-weight-payload" * 500)
        tampered_path = Path(tf.name)
    try:
        os.environ["CEIVI_VERIFY_WEIGHT_SHA256"] = "1"
        assert model_manager.verify_weight_integrity("modnet_portrait_matting", tampered_path) is False
        assert model_manager.verify_weight_integrity("unpinned_unknown_model", tampered_path) is False
    finally:
        tampered_path.unlink(missing_ok=True)

    # Verify CLI --verify-only validates every locally present pinned weight without SHA-256 mismatch
    proc = subprocess.run(
        [sys.executable, str(BACKEND_ROOT / "download_weights.py"), "--verify-only"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert "SHA-256 MISMATCH" not in proc.stdout and "SHA-256 MISMATCH" not in proc.stderr
    assert "SHA-256 OK" in proc.stdout


def test_spa_fallback_returns_404_for_absent_static_assets_and_200_for_spa_routes(monkeypatch, tmp_path):
    """Absent static resources (/demo/*.jpg, /assets/*.js, *.png, etc.) MUST return HTTP 404
    (never index.html 200), while extensionless SPA routes preserve index.html 200 fallback.
    """
    import app.main as main_mod

    dist_dir = tmp_path / "dist"
    (dist_dir / "assets").mkdir(parents=True)
    (dist_dir / "index.html").write_text("<!doctype html><html><body>SPA</body></html>", encoding="utf-8")
    (dist_dir / "assets" / "app.js").write_text("console.log('ok');", encoding="utf-8")
    monkeypatch.setattr(main_mod, "FRONTEND_DIST_DIR", dist_dir)

    # Existing static file -> 200 with JS content
    r_ok_js = client.get("/assets/app.js")
    assert r_ok_js.status_code == 200
    assert "console.log" in r_ok_js.text

    # Absent static resources -> strict HTTP 404 (never HTML 200!)
    for missing in (
        "/demo/portrait_studio.jpg",
        "/demo/ref_film_nc.jpg",
        "/demo/bg_studio_grey.jpg",
        "/demo/unknown-asset",
        "/assets/missing-chunk.js",
        "/favicon.ico",
        "/robots.txt",
    ):
        r = client.get(missing)
        assert r.status_code == 404, f"Expected 404 for {missing}, got {r.status_code}: {r.text[:120]}"
        assert "text/html" not in r.headers.get("content-type", "")

    # Extensionless SPA routes -> preserved HTTP 200 text/html!
    for spa_route in ("/", "/studio", "/projects/session-1"):
        r = client.get(spa_route)
        assert r.status_code == 200, f"Expected 200 SPA fallback for {spa_route}, got {r.status_code}"
        assert "text/html" in r.headers.get("content-type", "")
        assert "SPA" in r.text

