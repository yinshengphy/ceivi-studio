"""Fail-closed authentication guard for private HTTPS trials behind Cloudflare Access or an Auth Proxy.

Modes (`CEIVI_AUTH_MODE`, legacy `PIXCAKE_AUTH_MODE` alias accepted):
  - `off`               : Disabled (local development / automated unit tests only).
  - `cloudflare_access` : Cryptographically verifies Cloudflare Access RS256 JWT
                          (`Cf-Access-Jwt-Assertion` header or `CF_Authorization` cookie)
                          against Cloudflare Access JWKS (`/cdn-cgi/access/certs`), checking
                          `alg=RS256`, RSA signature, `exp`/`nbf`, `aud`, and `iss`.
                          FAIL-CLOSED when team domain/AUD are missing or JWKS cannot be loaded.
  - `proxy_header`      : Verifies a shared secret header injected by an external authentication
                          proxy (e.g., Traefik ForwardAuth/BasicAuth + Headers middleware or
                          oauth2-proxy) using constant-time comparison plus an authenticated
                          user identity header. FAIL-CLOSED if shared secret is unconfigured.

Protected surface:
  - ALL `/api/*` endpoints, including uploads, `/api/jobs/*`, and `/api/cache/*`!
  - Optionally frontend `/` routes when `CEIVI_AUTH_PROTECT_FRONTEND=1`.
  - ONLY `/api/health` and `/api/healthz` remain probe-accessible unauthenticated, and
    return sanitized minimal health JSON when unauthenticated in protected modes.

TODO (Capacitor Android/iOS WebView):
  - Cross-origin requests from `capacitor://localhost` / `https://localhost` to a remote
    HTTPS backend often cannot rely on `SameSite` `CF_Authorization` cookies. Add a
    dedicated bearer/API-token header mode (or pass Cloudflare Access Service Token /
    `Cf-Access-Jwt-Assertion` / `Authorization: Bearer` headers from the native client)
    before shipping private-auth mobile builds.
"""

from __future__ import annotations

import base64
import hmac
import json
import logging
import threading
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from fastapi import Request

from core.env import ceivi_env_str

logger = logging.getLogger("ceivi.auth")


@dataclass(frozen=True)
class AuthResult:
    authenticated: bool
    status_code: int = 200
    subject: str = ""
    reason: str = ""


def _b64url_decode(data: str) -> bytes:
    rem = len(data) % 4
    if rem:
        data += "=" * (4 - rem)
    return base64.urlsafe_b64decode(data.encode("ascii"))


def _rsa_key_from_jwk(jwk: Dict[str, Any]) -> Optional[rsa.RSAPublicKey]:
    if jwk.get("kty") != "RSA" or not jwk.get("n") or not jwk.get("e"):
        return None
    n = int.from_bytes(_b64url_decode(jwk["n"]), "big")
    e = int.from_bytes(_b64url_decode(jwk["e"]), "big")
    return rsa.RSAPublicNumbers(e, n).public_key()


class FailClosedAuthGuard:
    def __init__(self) -> None:
        self._jwks_lock = threading.Lock()
        self._jwks_keys: Dict[str, rsa.RSAPublicKey] = {}
        self._jwks_fetched_at: float = 0.0
        self._jwks_ttl_sec: float = 300.0

    def mode(self) -> str:
        raw = ceivi_env_str("AUTH_MODE", "off").strip().lower()
        if raw in ("off", "cloudflare_access", "proxy_header"):
            return raw
        # Unknown mode -> fail closed!
        return "invalid"

    def protect_frontend(self) -> bool:
        val = ceivi_env_str("AUTH_PROTECT_FRONTEND", "0").strip().lower()
        return val in ("1", "true", "yes", "on")

    def is_enabled(self) -> bool:
        return self.mode() != "off"

    def is_configured(self) -> bool:
        m = self.mode()
        if m == "off":
            return True
        if m == "cloudflare_access":
            team = ceivi_env_str("CF_ACCESS_TEAM_DOMAIN", "").strip()
            aud = ceivi_env_str("CF_ACCESS_AUD", "").strip()
            return bool(team and aud)
        if m == "proxy_header":
            secret = ceivi_env_str("PROXY_SHARED_SECRET", "").strip()
            return len(secret) >= 16
        return False

    def clear_jwks_cache(self) -> None:
        with self._jwks_lock:
            self._jwks_keys = {}
            self._jwks_fetched_at = 0.0

    def _load_jwks(self, force_refresh: bool = False) -> Dict[str, rsa.RSAPublicKey]:
        now = time.time()
        with self._jwks_lock:
            if not force_refresh and self._jwks_keys and (now - self._jwks_fetched_at) < self._jwks_ttl_sec:
                return dict(self._jwks_keys)

        # Optional static JWKS JSON (for air-gapped CI / offline deterministic testing)
        static_json = ceivi_env_str("CF_ACCESS_JWKS_JSON", "").strip()
        if static_json:
            data = json.loads(static_json)
        else:
            team = ceivi_env_str("CF_ACCESS_TEAM_DOMAIN", "").strip().rstrip("/")
            if not team.startswith("https://"):
                team = f"https://{team}"
            url = f"{team}/cdn-cgi/access/certs"
            req = urllib.request.Request(url, headers={"User-Agent": "CeiviStudio/3.0.0"})
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8"))

        keys: Dict[str, rsa.RSAPublicKey] = {}
        for jwk in data.get("keys", []):
            kid = str(jwk.get("kid", "")).strip()
            pub = _rsa_key_from_jwk(jwk)
            if kid and pub is not None:
                keys[kid] = pub

        if not keys:
            raise ValueError("Cloudflare Access JWKS contained zero valid RSA public keys")

        with self._jwks_lock:
            self._jwks_keys = keys
            self._jwks_fetched_at = now
        return dict(keys)

    def _verify_cloudflare_jwt(self, token: str) -> AuthResult:
        team = ceivi_env_str("CF_ACCESS_TEAM_DOMAIN", "").strip().rstrip("/")
        aud_expected = ceivi_env_str("CF_ACCESS_AUD", "").strip()
        if not team or not aud_expected:
            return AuthResult(
                authenticated=False,
                status_code=503,
                reason="Authentication misconfigured (fail-closed): missing Cloudflare Access team domain or AUD.",
            )
        expected_iss = team if team.startswith("https://") else f"https://{team}"

        parts = token.split(".")
        if len(parts) != 3:
            return AuthResult(authenticated=False, status_code=401, reason="Malformed Cloudflare Access JWT.")

        try:
            header = json.loads(_b64url_decode(parts[0]).decode("utf-8"))
            payload = json.loads(_b64url_decode(parts[1]).decode("utf-8"))
            signature = _b64url_decode(parts[2])
        except Exception:
            return AuthResult(authenticated=False, status_code=401, reason="Invalid JWT encoding.")

        if header.get("alg") != "RS256":
            return AuthResult(authenticated=False, status_code=401, reason="Unsupported JWT algorithm.")

        kid = str(header.get("kid", "")).strip()
        if not kid:
            return AuthResult(authenticated=False, status_code=401, reason="JWT missing key ID (kid).")

        try:
            jwks = self._load_jwks(force_refresh=False)
            pub = jwks.get(kid)
            if pub is None:
                jwks = self._load_jwks(force_refresh=True)
                pub = jwks.get(kid)
        except Exception as exc:
            logger.warning("Fail-closed: unable to load Cloudflare Access JWKS (%s)", exc)
            return AuthResult(
                authenticated=False,
                status_code=503,
                reason="Authentication verifier unavailable (fail-closed).",
            )

        if pub is None:
            return AuthResult(authenticated=False, status_code=401, reason="Unknown JWT signing key.")

        signing_input = f"{parts[0]}.{parts[1]}".encode("ascii")
        try:
            pub.verify(signature, signing_input, padding.PKCS1v15(), hashes.SHA256())
        except Exception:
            return AuthResult(authenticated=False, status_code=401, reason="Invalid JWT signature.")

        now = time.time()
        skew = 30.0
        exp = payload.get("exp")
        if not isinstance(exp, (int, float)) or now > float(exp) + skew:
            return AuthResult(authenticated=False, status_code=401, reason="Cloudflare Access JWT expired.")

        nbf = payload.get("nbf")
        if isinstance(nbf, (int, float)) and now + skew < float(nbf):
            return AuthResult(authenticated=False, status_code=401, reason="Cloudflare Access JWT not yet valid.")

        iss = str(payload.get("iss", "")).rstrip("/")
        if iss != expected_iss:
            return AuthResult(authenticated=False, status_code=401, reason="JWT issuer mismatch.")

        aud = payload.get("aud")
        aud_list: List[str] = [aud] if isinstance(aud, str) else list(aud) if isinstance(aud, list) else []
        if aud_expected not in aud_list:
            return AuthResult(authenticated=False, status_code=401, reason="JWT audience mismatch.")

        subject = str(payload.get("email") or payload.get("sub") or "cf-access-user")
        return AuthResult(authenticated=True, status_code=200, subject=subject)

    def _verify_proxy_header(self, request: Request) -> AuthResult:
        expected_secret = ceivi_env_str("PROXY_SHARED_SECRET", "").strip()
        if len(expected_secret) < 16:
            return AuthResult(
                authenticated=False,
                status_code=503,
                reason="Authentication misconfigured (fail-closed): CEIVI_PROXY_SHARED_SECRET not set (>=16 chars).",
            )

        secret_hdr = ceivi_env_str("PROXY_SECRET_HEADER", "X-Ceivi-Proxy-Secret").strip()
        user_hdr = ceivi_env_str("AUTH_USER_HEADER", "X-Forwarded-User").strip()

        provided_secret = request.headers.get(secret_hdr, "").strip()
        if not provided_secret and secret_hdr == "X-Ceivi-Proxy-Secret":
            provided_secret = request.headers.get("X-PixCake-Proxy-Secret", "").strip()
        if not provided_secret or not hmac.compare_digest(provided_secret, expected_secret):
            return AuthResult(authenticated=False, status_code=401, reason="Authentication required.")

        require_user = ceivi_env_str("PROXY_REQUIRE_USER_HEADER", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        user_val = request.headers.get(user_hdr, "").strip()
        if require_user and not user_val:
            return AuthResult(
                authenticated=False,
                status_code=401,
                reason=f"Missing authenticated identity header ({user_hdr}).",
            )

        return AuthResult(authenticated=True, status_code=200, subject=user_val or "proxy-user")

    def authenticate_request(self, request: Request) -> AuthResult:
        m = self.mode()
        if m == "off":
            return AuthResult(authenticated=True, status_code=200, subject="anonymous")
        if m == "invalid":
            return AuthResult(
                authenticated=False,
                status_code=503,
                reason="Invalid CEIVI_AUTH_MODE configured (fail-closed).",
            )
        if m == "cloudflare_access":
            token = request.headers.get("Cf-Access-Jwt-Assertion", "").strip()
            if not token:
                token = request.cookies.get("CF_Authorization", "").strip()
            if not token:
                return AuthResult(
                    authenticated=False,
                    status_code=401,
                    reason="Authentication required (missing Cloudflare Access token).",
                )
            return self._verify_cloudflare_jwt(token)
        if m == "proxy_header":
            return self._verify_proxy_header(request)
        return AuthResult(authenticated=False, status_code=503, reason="Fail-closed auth error.")

    def requires_auth(self, path: str) -> bool:
        if not self.is_enabled():
            return False
        if path in ("/api/health", "/api/healthz"):
            return False
        if path == "/api" or path.startswith("/api/"):
            return True
        return self.protect_frontend()


auth_guard = FailClosedAuthGuard()
