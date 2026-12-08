"""Password hashing and credential validation helpers for Ceivi Studio accounts."""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets

USERNAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{1,31}$")

try:
    from argon2 import PasswordHasher
    from argon2.exceptions import InvalidHashError, VerificationError

    _ARGON2 = PasswordHasher(time_cost=2, memory_cost=65536, parallelism=1)
except Exception:  # pragma: no cover - fallback when argon2-cffi is absent in minimal test envs
    _ARGON2 = None
    InvalidHashError = ValueError  # type: ignore[assignment]
    VerificationError = ValueError  # type: ignore[assignment]


def normalize_username(raw: str) -> tuple[str, str]:
    """Validate and return (canonical_username, lowercase_key)."""
    username = (raw or "").strip()
    if not USERNAME_RE.fullmatch(username):
        raise ValueError("用户名需为 2-32 位字母、数字、点、下划线或连字符，且以字母或数字开头")
    return username, username.lower()


def validate_password(password: str) -> str:
    if not isinstance(password, str) or len(password) < 8:
        raise ValueError("密码长度不能少于 8 位")
    if len(password) > 128:
        raise ValueError("密码长度不能超过 128 位")
    return password


def hash_password(password: str) -> str:
    validate_password(password)
    if _ARGON2 is not None:
        return _ARGON2.hash(password)
    salt = secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=16384, r=8, p=1, dklen=32)
    return "scrypt$16384$8$1$" + base64.b64encode(salt).decode("ascii") + "$" + base64.b64encode(dk).decode("ascii")


def verify_password(password: str, stored_hash: str) -> bool:
    if not password or not stored_hash:
        return False
    if stored_hash.startswith("$argon2"):
        if _ARGON2 is None:
            return False
        try:
            return bool(_ARGON2.verify(stored_hash, password))
        except (VerificationError, InvalidHashError):
            return False
    if stored_hash.startswith("scrypt$"):
        try:
            _, n_s, r_s, p_s, salt_b64, dk_b64 = stored_hash.split("$", 5)
            salt = base64.b64decode(salt_b64.encode("ascii"))
            expected = base64.b64decode(dk_b64.encode("ascii"))
            actual = hashlib.scrypt(
                password.encode("utf-8"),
                salt=salt,
                n=int(n_s),
                r=int(r_s),
                p=int(p_s),
                dklen=len(expected),
            )
            return hmac.compare_digest(actual, expected)
        except Exception:
            return False
    return False


def hash_session_token(token: str, secret: str) -> str:
    return hmac.new(secret.encode("utf-8"), token.encode("utf-8"), hashlib.sha256).hexdigest()


def generate_session_token() -> str:
    return secrets.token_urlsafe(32)
