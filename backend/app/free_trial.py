"""Login-free single-photo trial (/free) guest session, IP identification & safety guards.

Design:
  - Identifies visitors by real client IP (Cloudflare `CF-Connecting-IP` / proxy headers -> HMAC tag)
    paired with a signed `HttpOnly` guest cookie (`ceivi_guest`) so visitors behind shared NAT / Wi-Fi
    never collide on cache namespaces or jobs.
  - Strictly allowlists ONLY stateless AI inference endpoints + the guest's own cache namespace
    (`g_<ipTag>_<gid>_`). Account/project/task/admin endpoints remain 100% blocked (fail-closed).
  - Daily quota is unlimited by default (`CEIVI_FREE_TRIAL_DAILY_LIMIT=0`), with a generous per-IP
    burst rate limit (`CEIVI_FREE_TRIAL_RATE_PER_MIN=30`) and upload cap (`CEIVI_FREE_TRIAL_MAX_UPLOAD_MB=20`)
    to protect the single RTX 2060 from automated scripts.
  - Guest cache folders (`g_*`) are opportunistically pruned after `CEIVI_FREE_TRIAL_CACHE_TTL_SEC` (2h).
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
import shutil
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Tuple

from fastapi import Request, Response

from app.auth import AuthResult
from core.env import ceivi_env_int, ceivi_env_str

logger = logging.getLogger("ceivi.free_trial")

FREE_GUEST_COOKIE = "ceivi_guest"
FREE_GUEST_TTL_SEC = 86_400
_PROCESS_FALLBACK_SECRET = secrets.token_hex(32)

_TRUTHY = ("1", "true", "yes", "on")
_FALSY = ("0", "false", "no", "off")

_ALLOWED_GUEST_POST_PATHS = frozenset(
    {
        "/api/enhance-clarity",
        "/api/analyze/portrait",
        "/api/analyze/portrait/jobs",
        "/api/matting",
        "/api/erase/detect",
        "/api/inpaint",
        "/api/auto-color",
        "/api/recommend-presets",
    }
)


def is_free_trial_enabled() -> bool:
    return ceivi_env_str("FREE_TRIAL_ENABLED", "1").strip().lower() not in _FALSY


def max_guest_upload_bytes() -> int:
    mb = max(2, ceivi_env_int("FREE_TRIAL_MAX_UPLOAD_MB", 20))
    return mb * 1024 * 1024


def guest_daily_limit() -> int:
    """0 = unlimited (default)."""
    return max(0, ceivi_env_int("FREE_TRIAL_DAILY_LIMIT", 0))


def guest_rate_per_min() -> int:
    return max(0, ceivi_env_int("FREE_TRIAL_RATE_PER_MIN", 30))


def guest_cache_ttl_sec() -> int:
    return max(300, ceivi_env_int("FREE_TRIAL_CACHE_TTL_SEC", 7200))


def _signing_key() -> bytes:
    secret = ceivi_env_str("SESSION_SECRET", "").strip()
    if len(secret) >= 16:
        return hashlib.sha256(f"ceivi_free_guest:{secret}".encode("utf-8")).digest()
    return hashlib.sha256(f"ceivi_free_guest:{_PROCESS_FALLBACK_SECRET}".encode("utf-8")).digest()


def extract_client_ip(request: Request) -> str:
    """Resolve real client IP preferring Cloudflare Tunnel headers over spoofable proxies."""
    for header in ("cf-connecting-ip", "true-client-ip"):
        val = (request.headers.get(header) or "").strip()
        if val:
            return val
    xff = (request.headers.get("x-forwarded-for") or "").strip()
    if xff:
        first = xff.split(",")[0].strip()
        if first:
            return first
    if request.client and request.client.host:
        return str(request.client.host).strip()
    return "127.0.0.1"


def hash_ip_tag(ip: str) -> str:
    """Stable non-reversible 12-hex-char IP tag (never leaks raw IPs in cache paths or logs)."""
    return hmac.new(_signing_key(), f"ip:{ip}".encode("utf-8"), hashlib.sha256).hexdigest()[:12]


def _sign_token_payload(payload: str) -> str:
    return hmac.new(_signing_key(), payload.encode("ascii"), hashlib.sha256).hexdigest()[:32]


def mint_guest_token(ip_tag: str, gid: Optional[str] = None, now: Optional[float] = None) -> Tuple[str, str, int]:
    gid_clean = gid or secrets.token_hex(8)
    exp = int((now if now is not None else time.time()) + FREE_GUEST_TTL_SEC)
    payload = f"{gid_clean}.{ip_tag}.{exp}"
    sig = _sign_token_payload(payload)
    return f"{payload}.{sig}", gid_clean, exp


def verify_guest_token(token: str, now: Optional[float] = None) -> Optional[Tuple[str, str]]:
    """Verify signed `ceivi_guest` token -> `(gid, ip_tag)` or None if invalid/expired."""
    if not token or len(token) > 160:
        return None
    parts = token.split(".")
    if len(parts) != 4:
        return None
    gid, ip_tag, exp_str, sig = parts
    if len(gid) < 8 or len(gid) > 32 or len(ip_tag) != 12 or len(sig) != 32:
        return None
    if not (gid.isalnum() and ip_tag.isalnum() and sig.isalnum()):
        return None
    try:
        exp = int(exp_str)
    except ValueError:
        return None
    cur = time.time() if now is None else now
    if exp < cur:
        return None
    expected = _sign_token_payload(f"{gid}.{ip_tag}.{exp}")
    if not hmac.compare_digest(sig, expected):
        return None
    return gid, ip_tag


def is_allowed_guest_route(path: str, method: str) -> bool:
    """Strict allowlist of API routes accessible by an anonymous `/free` guest session."""
    m = method.upper()
    if m == "POST" and path in _ALLOWED_GUEST_POST_PATHS:
        return True
    if m == "GET":
        if path.startswith("/api/jobs/") and "/" not in path[len("/api/jobs/") :]:
            return True
        if path.startswith("/api/cache/"):
            return True
    return False


def is_guest_auth(auth: Optional[AuthResult]) -> bool:
    return bool(auth is not None and auth.authenticated and auth.role == "guest")


def guest_cache_prefix(auth: Optional[AuthResult]) -> str:
    """Return `g_<ipTag>_<gid>_` prefix for a guest AuthResult, or empty string."""
    if not is_guest_auth(auth) or not auth or not auth.user_id.startswith("guest:"):
        return ""
    rest = auth.user_id[len("guest:") :].replace(":", "_")
    return f"g_{rest}_"


class FreeTrialGuard:
    """In-memory per-IP burst limiter, optional daily quota tracker, and guest cache pruner."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._minute_hits: Dict[str, Deque[float]] = {}
        self._daily_counts: Dict[Tuple[str, str], int] = {}
        self._last_prune_ts: float = 0.0

    def reset(self) -> None:
        with self._lock:
            self._minute_hits.clear()
            self._daily_counts.clear()
            self._last_prune_ts = 0.0

    def _today_key(self) -> str:
        return time.strftime("%Y-%m-%d", time.gmtime())

    def check_and_record_rate(self, ip_tag: str, *, consume_daily: bool = False) -> Optional[str]:
        """Return an error message if rate/quota exceeded, else None."""
        now_mono = time.monotonic()
        rpm = guest_rate_per_min()
        daily = guest_daily_limit()
        today = self._today_key()

        with self._lock:
            if rpm > 0:
                dq = self._minute_hits.setdefault(ip_tag, deque())
                cutoff = now_mono - 60.0
                while dq and dq[0] < cutoff:
                    dq.popleft()
                if len(dq) >= rpm:
                    return "请求过于频繁，请稍后再试"
                dq.append(now_mono)

            if consume_daily and daily > 0:
                key = (ip_tag, today)
                used = self._daily_counts.get(key, 0)
                if used >= daily:
                    return f"今日免登录体验次数已达上限（{daily} 次），请登录后继续使用"
                self._daily_counts[key] = used + 1
                # Opportunistic cleanup of stale date buckets
                if len(self._daily_counts) > 2048:
                    for k in [k for k in self._daily_counts if k[1] != today]:
                        self._daily_counts.pop(k, None)
        return None

    def daily_usage(self, ip_tag: str) -> Tuple[int, int]:
        """Return `(used_today, daily_limit)` where limit=0 means unlimited."""
        daily = guest_daily_limit()
        today = self._today_key()
        with self._lock:
            used = self._daily_counts.get((ip_tag, today), 0)
        return used, daily

    def issue_session(self, request: Request, response: Response) -> Dict[str, Any]:
        """Create or refresh a signed HttpOnly guest session cookie bound to the visitor's IP tag."""
        ip = extract_client_ip(request)
        live_ip_tag = hash_ip_tag(ip)

        existing = verify_guest_token(request.cookies.get(FREE_GUEST_COOKIE, ""))
        if existing is not None:
            gid, cookie_ip_tag = existing
            token, gid, exp = mint_guest_token(cookie_ip_tag, gid=gid)
            active_ip_tag = cookie_ip_tag
        else:
            token, gid, exp = mint_guest_token(live_ip_tag)
            active_ip_tag = live_ip_tag

        is_https = (
            request.url.scheme == "https"
            or (request.headers.get("x-forwarded-proto") or "").strip().lower() == "https"
        )
        response.set_cookie(
            key=FREE_GUEST_COOKIE,
            value=token,
            max_age=FREE_GUEST_TTL_SEC,
            httponly=True,
            samesite="lax",
            secure=is_https,
            path="/",
        )
        used, daily = self.daily_usage(live_ip_tag)
        return {
            "enabled": True,
            "guestId": gid,
            "ipTag": active_ip_tag,
            "unlimited": daily == 0,
            "dailyLimit": daily,
            "usedToday": used,
            "remaining": None if daily == 0 else max(0, daily - used),
            "maxUploadMb": max_guest_upload_bytes() // (1024 * 1024),
            "expiresAt": exp,
        }

    def authenticate_guest_request(self, request: Request) -> Optional[AuthResult]:
        """Authenticate an anonymous `/free` guest request on strictly allowlisted AI paths only."""
        if not is_free_trial_enabled():
            return None
        if not is_allowed_guest_route(request.url.path, request.method):
            return None
        token = request.cookies.get(FREE_GUEST_COOKIE, "")
        verified = verify_guest_token(token)
        if verified is None:
            return None
        gid, ip_tag = verified
        return AuthResult(
            authenticated=True,
            status_code=200,
            subject=f"guest:{ip_tag}",
            user_id=f"guest:{ip_tag}:{gid}",
            role="guest",
            display_name="免登录体验",
            session_id=gid,
        )

    def maybe_prune_guest_cache(self, cache_dir: Path) -> int:
        """Opportunistically delete expired `g_*` guest cache namespaces (at most once per 5 min)."""
        now = time.time()
        with self._lock:
            if now - self._last_prune_ts < 300.0:
                return 0
            self._last_prune_ts = now

        ttl = guest_cache_ttl_sec()
        removed = 0
        try:
            if not cache_dir.is_dir():
                return 0
            for child in cache_dir.iterdir():
                if not child.is_dir() or not child.name.startswith("g_"):
                    continue
                try:
                    age = now - child.stat().st_mtime
                    if age > ttl:
                        shutil.rmtree(child, ignore_errors=True)
                        removed += 1
                except OSError:
                    continue
        except OSError:
            pass
        if removed:
            logger.info("Pruned %d expired /free guest cache directories", removed)
        return removed


free_trial_guard = FreeTrialGuard()
