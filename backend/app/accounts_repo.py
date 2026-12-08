"""Repository layer for users, sessions, projects, and multi-image tasks."""

from __future__ import annotations

import json
import uuid
from datetime import timedelta
from typing import Any, Dict, List, Optional, Tuple

from app.config import DEFAULT_USER_QUOTA_BYTES
from core.db import db, iso_utc, parse_utc, utc_now
from core.env import ceivi_env_int, ceivi_env_str
from core.passwords import (
    generate_session_token,
    hash_password,
    hash_session_token,
    normalize_username,
    validate_password,
    verify_password,
)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def _parse_json_obj(val: Any) -> Dict[str, Any]:
    if val is None:
        return {}
    if isinstance(val, dict):
        return val
    try:
        parsed = json.loads(str(val))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _as_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    return bool(val)


def _format_user(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "username": row["username"],
        "displayName": row.get("display_name") or row["username"],
        "role": row["role"],
        "isActive": _as_bool(row["is_active"]),
        "mustChangePassword": _as_bool(row.get("must_change_password", False)),
        "storageQuotaBytes": int(row.get("storage_quota_bytes") or DEFAULT_USER_QUOTA_BYTES),
        "usedBytes": int(row.get("used_bytes") or 0),
        "projectCount": int(row.get("project_count") or 0),
        "taskCount": int(row.get("task_count") or 0),
        "createdAt": iso_utc(row.get("created_at")),
        "updatedAt": iso_utc(row.get("updated_at")),
        "lastLoginAt": iso_utc(row.get("last_login_at")),
    }


def _format_project(row: Dict[str, Any]) -> Dict[str, Any]:
    cover_task_id = row.get("cover_task_id") or row.get("latest_task_id")
    return {
        "id": row["id"],
        "userId": row["user_id"],
        "name": row["name"],
        "description": row.get("description") or "",
        "coverTaskId": cover_task_id,
        "coverThumbUrl": f"/api/tasks/{cover_task_id}/files/thumb" if cover_task_id else None,
        "taskCount": int(row.get("task_count") or 0),
        "completedCount": int(row.get("completed_count") or 0),
        "pendingCount": int(row.get("pending_count") or 0),
        "failedCount": int(row.get("failed_count") or 0),
        "createdAt": iso_utc(row.get("created_at")),
        "updatedAt": iso_utc(row.get("updated_at")),
    }


def _format_task(row: Dict[str, Any], *, include_detail: bool = False) -> Dict[str, Any]:
    tid = row["id"]
    out: Dict[str, Any] = {
        "id": tid,
        "projectId": row["project_id"],
        "userId": row["user_id"],
        "name": row["name"],
        "status": row["status"],
        "stage": row.get("stage") or row["status"],
        "stageLabel": row.get("stage_label") or "",
        "progress": int(row.get("progress") or 0),
        "width": int(row.get("width") or 0),
        "height": int(row.get("height") or 0),
        "proxyWidth": int(row.get("proxy_width") or 0),
        "proxyHeight": int(row.get("proxy_height") or 0),
        "mimeType": row.get("mime_type") or "image/jpeg",
        "fileBytes": int(row.get("file_bytes") or 0),
        "thumbUrl": f"/api/tasks/{tid}/files/thumb",
        "proxyUrl": f"/api/tasks/{tid}/files/proxy",
        "originalUrl": f"/api/tasks/{tid}/files/original",
        "deepRetouchRequested": _as_bool(row.get("deep_retouch_requested", False)),
        "deepRetouchStrength": float(row.get("deep_retouch_strength") or 0.6),
        "deepRetouchApplied": _as_bool(row.get("deep_retouch_applied", False)),
        "errorMessage": row.get("error_message"),
        "createdAt": iso_utc(row.get("created_at")),
        "updatedAt": iso_utc(row.get("updated_at")),
    }
    if include_detail:
        out["recipe"] = _parse_json_obj(row.get("recipe_json"))
        out["aiAssets"] = _parse_json_obj(row.get("ai_assets_json"))
    return out


# ---------------------------------------------------------------------------
# Bootstrap & User Management
# ---------------------------------------------------------------------------
def ensure_bootstrap_admin() -> Optional[Dict[str, Any]]:
    """Ensure at least one admin user exists on startup in account mode (fail-closed)."""
    with db.transaction() as cur:
        cur.execute("SELECT id, username, role FROM users WHERE role = 'admin' LIMIT 1")
        existing = cur.fetchone()
        if existing is not None:
            return existing

        init_password = ceivi_env_str("ADMIN_INIT_PASSWORD", "").strip()
        if not init_password:
            raise RuntimeError(
                "Fail-closed: no admin user exists in DB and CEIVI_ADMIN_INIT_PASSWORD is not configured."
            )
        validate_password(init_password)
        now = utc_now()
        uid = _new_id("usr")
        pw_hash = hash_password(init_password)
        cur.execute(
            """
            INSERT INTO users (
                id, username, username_lower, display_name, role, password_hash,
                is_active, must_change_password, storage_quota_bytes, created_at, updated_at
            ) VALUES (%s, %s, %s, %s, 'admin', %s, %s, %s, %s, %s, %s)
            """,
            (
                uid,
                "admin",
                "admin",
                "管理员",
                pw_hash,
                True,
                False,
                DEFAULT_USER_QUOTA_BYTES * 4,
                now,
                now,
            ),
        )
        return {"id": uid, "username": "admin", "role": "admin"}


def create_user(
    username: str,
    password: str,
    *,
    display_name: str = "",
    role: str = "user",
    storage_quota_bytes: Optional[int] = None,
) -> Dict[str, Any]:
    uname, uname_lower = normalize_username(username)
    validate_password(password)
    if role not in ("admin", "user"):
        raise ValueError("角色必须为 admin 或 user")
    quota = int(storage_quota_bytes) if storage_quota_bytes is not None else DEFAULT_USER_QUOTA_BYTES
    if quota < 10 * 1024 * 1024:
        raise ValueError("存储配额不能小于 10 MB")
    disp = (display_name or "").strip()[:64] or uname
    now = utc_now()
    uid = _new_id("usr")
    pw_hash = hash_password(password)

    with db.transaction() as cur:
        cur.execute("SELECT id FROM users WHERE username_lower = %s", (uname_lower,))
        if cur.fetchone() is not None:
            raise FileExistsError(f"用户名 {uname} 已存在")
        cur.execute(
            """
            INSERT INTO users (
                id, username, username_lower, display_name, role, password_hash,
                is_active, must_change_password, storage_quota_bytes, created_at, updated_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (uid, uname, uname_lower, disp, role, pw_hash, True, False, quota, now, now),
        )
    user = get_user_by_id(uid)
    assert user is not None
    return user


def get_user_by_id(user_id: str) -> Optional[Dict[str, Any]]:
    with db.transaction() as cur:
        cur.execute(
            """
            SELECT u.*,
                   (SELECT COUNT(*) FROM projects p WHERE p.user_id = u.id) AS project_count,
                   (SELECT COUNT(*) FROM tasks t WHERE t.user_id = u.id) AS task_count,
                   (SELECT COALESCE(SUM(t.file_bytes), 0) FROM tasks t WHERE t.user_id = u.id) AS used_bytes
            FROM users u
            WHERE u.id = %s
            """,
            (user_id,),
        )
        row = cur.fetchone()
        return _format_user(row) if row else None


def list_users() -> List[Dict[str, Any]]:
    with db.transaction() as cur:
        cur.execute(
            """
            SELECT u.*,
                   (SELECT COUNT(*) FROM projects p WHERE p.user_id = u.id) AS project_count,
                   (SELECT COUNT(*) FROM tasks t WHERE t.user_id = u.id) AS task_count,
                   (SELECT COALESCE(SUM(t.file_bytes), 0) FROM tasks t WHERE t.user_id = u.id) AS used_bytes
            FROM users u
            ORDER BY CASE WHEN u.role = 'admin' THEN 0 ELSE 1 END, u.created_at ASC
            """
        )
        return [_format_user(r) for r in cur.fetchall()]


def authenticate_credentials(username: str, password: str) -> Optional[Dict[str, Any]]:
    uname_lower = (username or "").strip().lower()
    if not uname_lower or not password:
        return None
    with db.transaction() as cur:
        cur.execute(
            """
            SELECT u.*,
                   (SELECT COUNT(*) FROM projects p WHERE p.user_id = u.id) AS project_count,
                   (SELECT COUNT(*) FROM tasks t WHERE t.user_id = u.id) AS task_count,
                   (SELECT COALESCE(SUM(t.file_bytes), 0) FROM tasks t WHERE t.user_id = u.id) AS used_bytes
            FROM users u
            WHERE u.username_lower = %s
            """,
            (uname_lower,),
        )
        row = cur.fetchone()
        if not row or not _as_bool(row["is_active"]):
            return None
        if not verify_password(password, row["password_hash"]):
            return None
        now = utc_now()
        cur.execute("UPDATE users SET last_login_at = %s WHERE id = %s", (now, row["id"]))
        row["last_login_at"] = now
        return _format_user(row)


def update_user_admin(
    target_user_id: str,
    *,
    actor_user_id: str,
    display_name: Optional[str] = None,
    is_active: Optional[bool] = None,
    role: Optional[str] = None,
    storage_quota_bytes: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    with db.transaction() as cur:
        cur.execute("SELECT * FROM users WHERE id = %s", (target_user_id,))
        row = cur.fetchone()
        if row is None:
            return None

        new_role = role if role is not None else row["role"]
        new_active = is_active if is_active is not None else _as_bool(row["is_active"])
        if new_role not in ("admin", "user"):
            raise ValueError("角色必须为 admin 或 user")

        if target_user_id == actor_user_id and (not new_active or new_role != "admin"):
            raise ValueError("不能停用或降级当前登录的管理员账号")

        if row["role"] == "admin" and (new_role != "admin" or not new_active):
            cur.execute("SELECT COUNT(*) AS cnt FROM users WHERE role = 'admin' AND is_active = %s", (True,))
            active_admins = int(cur.fetchone()["cnt"])
            if active_admins <= 1:
                raise ValueError("系统必须至少保留一个活跃的管理员账号")

        new_disp = (display_name.strip()[:64] if display_name is not None else row["display_name"]) or row["username"]
        new_quota = int(storage_quota_bytes) if storage_quota_bytes is not None else int(row["storage_quota_bytes"])
        if new_quota < 10 * 1024 * 1024:
            raise ValueError("存储配额不能小于 10 MB")

        now = utc_now()
        cur.execute(
            """
            UPDATE users
            SET display_name = %s, role = %s, is_active = %s, storage_quota_bytes = %s, updated_at = %s
            WHERE id = %s
            """,
            (new_disp, new_role, new_active, new_quota, now, target_user_id),
        )
        if not new_active:
            cur.execute(
                "UPDATE user_sessions SET revoked_at = %s WHERE user_id = %s AND revoked_at IS NULL",
                (now, target_user_id),
            )
    return get_user_by_id(target_user_id)


def change_password(
    user_id: str,
    new_password: str,
    *,
    current_password: Optional[str] = None,
    keep_session_id: Optional[str] = None,
) -> bool:
    validate_password(new_password)
    new_hash = hash_password(new_password)
    now = utc_now()
    with db.transaction() as cur:
        cur.execute("SELECT id, password_hash FROM users WHERE id = %s", (user_id,))
        row = cur.fetchone()
        if row is None:
            return False
        if current_password is not None and not verify_password(current_password, row["password_hash"]):
            raise PermissionError("当前密码不正确")
        cur.execute(
            "UPDATE users SET password_hash = %s, must_change_password = %s, updated_at = %s WHERE id = %s",
            (new_hash, False, now, user_id),
        )
        if keep_session_id:
            cur.execute(
                "UPDATE user_sessions SET revoked_at = %s WHERE user_id = %s AND id != %s AND revoked_at IS NULL",
                (now, user_id, keep_session_id),
            )
        else:
            cur.execute(
                "UPDATE user_sessions SET revoked_at = %s WHERE user_id = %s AND revoked_at IS NULL",
                (now, user_id),
            )
    return True


def delete_user(target_user_id: str, *, actor_user_id: str) -> bool:
    if target_user_id == actor_user_id:
        raise ValueError("不能删除当前登录的管理员账号")
    with db.transaction() as cur:
        cur.execute("SELECT id, role, is_active FROM users WHERE id = %s", (target_user_id,))
        row = cur.fetchone()
        if row is None:
            return False
        if row["role"] == "admin":
            cur.execute("SELECT COUNT(*) AS cnt FROM users WHERE role = 'admin' AND is_active = %s", (True,))
            if int(cur.fetchone()["cnt"]) <= 1:
                raise ValueError("系统必须至少保留一个活跃的管理员账号")
        cur.execute("DELETE FROM users WHERE id = %s", (target_user_id,))
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------
def _session_secret() -> str:
    secret = ceivi_env_str("SESSION_SECRET", "").strip()
    if len(secret) < 16:
        raise RuntimeError("CEIVI_SESSION_SECRET is not configured (>= 16 chars)")
    return secret


def create_session(user_id: str, user_agent: str = "") -> Tuple[str, str, str]:
    """Create a revocable session and return (raw_token, session_id, expires_iso)."""
    ttl_days = max(1, ceivi_env_int("SESSION_TTL_DAYS", 14))
    raw_token = generate_session_token()
    tok_hash = hash_session_token(raw_token, _session_secret())
    sid = _new_id("ses")
    now = utc_now()
    expires = now + timedelta(days=ttl_days)
    with db.transaction() as cur:
        cur.execute(
            """
            INSERT INTO user_sessions (id, user_id, token_hash, expires_at, user_agent, created_at)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (sid, user_id, tok_hash, expires, (user_agent or "")[:256], now),
        )
    return raw_token, sid, iso_utc(expires) or ""


def lookup_session(raw_token: str) -> Optional[Dict[str, Any]]:
    if not raw_token:
        return None
    try:
        tok_hash = hash_session_token(raw_token, _session_secret())
    except Exception:
        return None
    now = utc_now()
    with db.transaction() as cur:
        cur.execute(
            """
            SELECT s.id AS session_id, s.expires_at, s.revoked_at,
                   u.id AS user_id, u.username, u.display_name, u.role, u.is_active
            FROM user_sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token_hash = %s
            """,
            (tok_hash,),
        )
        row = cur.fetchone()
        if not row:
            return None
        if row.get("revoked_at") is not None:
            return None
        if not _as_bool(row["is_active"]):
            return None
        exp = parse_utc(row.get("expires_at"))
        if exp is None or exp <= now:
            return None
        return {
            "session_id": row["session_id"],
            "user_id": row["user_id"],
            "username": row["username"],
            "display_name": row.get("display_name") or row["username"],
            "role": row["role"],
        }


def revoke_session_by_token(raw_token: str) -> None:
    if not raw_token:
        return
    try:
        tok_hash = hash_session_token(raw_token, _session_secret())
    except Exception:
        return
    now = utc_now()
    with db.transaction() as cur:
        cur.execute(
            "UPDATE user_sessions SET revoked_at = %s WHERE token_hash = %s AND revoked_at IS NULL",
            (now, tok_hash),
        )


# ---------------------------------------------------------------------------
# Projects (strictly user-scoped)
# ---------------------------------------------------------------------------
def list_projects(user_id: str) -> List[Dict[str, Any]]:
    with db.transaction() as cur:
        cur.execute(
            """
            SELECT p.*,
                   (SELECT COUNT(*) FROM tasks t WHERE t.project_id = p.id) AS task_count,
                   (SELECT COUNT(*) FROM tasks t WHERE t.project_id = p.id AND t.status = 'completed') AS completed_count,
                   (SELECT COUNT(*) FROM tasks t WHERE t.project_id = p.id AND t.status IN ('queued', 'running')) AS pending_count,
                   (SELECT COUNT(*) FROM tasks t WHERE t.project_id = p.id AND t.status = 'failed') AS failed_count,
                   (SELECT t.id FROM tasks t WHERE t.project_id = p.id ORDER BY t.created_at DESC LIMIT 1) AS latest_task_id
            FROM projects p
            WHERE p.user_id = %s
            ORDER BY p.updated_at DESC, p.created_at DESC
            """,
            (user_id,),
        )
        return [_format_project(r) for r in cur.fetchall()]


def create_project(user_id: str, name: str, description: str = "") -> Dict[str, Any]:
    clean_name = (name or "").strip()[:100]
    if not clean_name:
        raise ValueError("项目名称不能为空")
    clean_desc = (description or "").strip()[:400]
    pid = _new_id("prj")
    now = utc_now()
    with db.transaction() as cur:
        cur.execute(
            """
            INSERT INTO projects (id, user_id, name, description, created_at, updated_at)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (pid, user_id, clean_name, clean_desc, now, now),
        )
    proj = get_project(user_id, pid)
    assert proj is not None
    return proj


def get_project(user_id: str, project_id: str) -> Optional[Dict[str, Any]]:
    with db.transaction() as cur:
        cur.execute(
            """
            SELECT p.*,
                   (SELECT COUNT(*) FROM tasks t WHERE t.project_id = p.id) AS task_count,
                   (SELECT COUNT(*) FROM tasks t WHERE t.project_id = p.id AND t.status = 'completed') AS completed_count,
                   (SELECT COUNT(*) FROM tasks t WHERE t.project_id = p.id AND t.status IN ('queued', 'running')) AS pending_count,
                   (SELECT COUNT(*) FROM tasks t WHERE t.project_id = p.id AND t.status = 'failed') AS failed_count,
                   (SELECT t.id FROM tasks t WHERE t.project_id = p.id ORDER BY t.created_at DESC LIMIT 1) AS latest_task_id
            FROM projects p
            WHERE p.id = %s AND p.user_id = %s
            """,
            (project_id, user_id),
        )
        row = cur.fetchone()
        return _format_project(row) if row else None


def update_project(
    user_id: str,
    project_id: str,
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    with db.transaction() as cur:
        cur.execute("SELECT id, name, description FROM projects WHERE id = %s AND user_id = %s", (project_id, user_id))
        row = cur.fetchone()
        if row is None:
            return None
        new_name = (name.strip()[:100] if name is not None else row["name"])
        if not new_name:
            raise ValueError("项目名称不能为空")
        new_desc = (description.strip()[:400] if description is not None else row["description"])
        now = utc_now()
        cur.execute(
            "UPDATE projects SET name = %s, description = %s, updated_at = %s WHERE id = %s AND user_id = %s",
            (new_name, new_desc, now, project_id, user_id),
        )
    return get_project(user_id, project_id)


def delete_project(user_id: str, project_id: str) -> bool:
    with db.transaction() as cur:
        cur.execute("DELETE FROM projects WHERE id = %s AND user_id = %s", (project_id, user_id))
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Tasks (multi-image processing items inside a project, strictly user-scoped)
# ---------------------------------------------------------------------------
def get_user_storage_usage(user_id: str) -> Tuple[int, int]:
    """Return (used_bytes, quota_bytes)."""
    with db.transaction() as cur:
        cur.execute("SELECT storage_quota_bytes FROM users WHERE id = %s", (user_id,))
        u = cur.fetchone()
        if u is None:
            return 0, 0
        cur.execute("SELECT COALESCE(SUM(file_bytes), 0) AS used FROM tasks WHERE user_id = %s", (user_id,))
        used = int(cur.fetchone()["used"] or 0)
        return used, int(u["storage_quota_bytes"] or DEFAULT_USER_QUOTA_BYTES)


def create_task(
    *,
    task_id: str,
    user_id: str,
    project_id: str,
    name: str,
    width: int,
    height: int,
    proxy_width: int,
    proxy_height: int,
    mime_type: str,
    original_path: str,
    proxy_path: str,
    thumb_path: str,
    file_bytes: int,
    recipe: Optional[Dict[str, Any]] = None,
    deep_retouch_requested: bool = False,
    deep_retouch_strength: float = 0.6,
    initial_status: str = "queued",
) -> Dict[str, Any]:
    clean_name = (name or "photo.jpg").strip()[:160] or "photo.jpg"
    now = utc_now()
    stage = "queued" if initial_status == "queued" else "idle"
    stage_label = "排队等待 AI 分析…" if initial_status == "queued" else "待分析"
    with db.transaction() as cur:
        cur.execute(
            """
            INSERT INTO tasks (
                id, project_id, user_id, name, status, stage, stage_label, progress,
                width, height, proxy_width, proxy_height, mime_type,
                original_path, proxy_path, thumb_path, file_bytes,
                recipe_json, ai_assets_json,
                deep_retouch_requested, deep_retouch_strength, deep_retouch_applied,
                created_at, updated_at
            ) VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s,
                %s, %s,
                %s, %s, %s,
                %s, %s
            )
            """,
            (
                task_id,
                project_id,
                user_id,
                clean_name,
                initial_status,
                stage,
                stage_label,
                0,
                width,
                height,
                proxy_width,
                proxy_height,
                mime_type,
                original_path,
                proxy_path,
                thumb_path,
                file_bytes,
                json.dumps(recipe or {}, ensure_ascii=False),
                "{}",
                deep_retouch_requested,
                float(deep_retouch_strength),
                False,
                now,
                now,
            ),
        )
        cur.execute(
            "UPDATE projects SET cover_task_id = COALESCE(cover_task_id, %s), updated_at = %s WHERE id = %s AND user_id = %s",
            (task_id, now, project_id, user_id),
        )
    task = get_task(user_id, task_id, include_detail=True)
    assert task is not None
    return task


def list_tasks(user_id: str, project_id: str) -> Optional[List[Dict[str, Any]]]:
    with db.transaction() as cur:
        cur.execute("SELECT id FROM projects WHERE id = %s AND user_id = %s", (project_id, user_id))
        if cur.fetchone() is None:
            return None
        cur.execute(
            """
            SELECT * FROM tasks
            WHERE project_id = %s AND user_id = %s
            ORDER BY created_at DESC
            """,
            (project_id, user_id),
        )
        return [_format_task(r, include_detail=False) for r in cur.fetchall()]


def get_task(user_id: str, task_id: str, *, include_detail: bool = True) -> Optional[Dict[str, Any]]:
    with db.transaction() as cur:
        cur.execute("SELECT * FROM tasks WHERE id = %s AND user_id = %s", (task_id, user_id))
        row = cur.fetchone()
        return _format_task(row, include_detail=include_detail) if row else None


def get_task_raw(user_id: str, task_id: str) -> Optional[Dict[str, Any]]:
    with db.transaction() as cur:
        cur.execute("SELECT * FROM tasks WHERE id = %s AND user_id = %s", (task_id, user_id))
        return cur.fetchone()


def update_task(
    user_id: str,
    task_id: str,
    *,
    name: Optional[str] = None,
    recipe: Optional[Dict[str, Any]] = None,
    ai_assets: Optional[Dict[str, Any]] = None,
    deep_retouch_applied: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    with db.transaction() as cur:
        cur.execute("SELECT * FROM tasks WHERE id = %s AND user_id = %s", (task_id, user_id))
        row = cur.fetchone()
        if row is None:
            return None
        new_name = (name.strip()[:160] if name is not None else row["name"]) or row["name"]
        new_recipe = json.dumps(recipe, ensure_ascii=False) if recipe is not None else (
            row["recipe_json"] if isinstance(row["recipe_json"], str) else json.dumps(row["recipe_json"] or {}, ensure_ascii=False)
        )
        new_ai = json.dumps(ai_assets, ensure_ascii=False) if ai_assets is not None else (
            row["ai_assets_json"] if isinstance(row["ai_assets_json"], str) else json.dumps(row["ai_assets_json"] or {}, ensure_ascii=False)
        )
        new_deep = deep_retouch_applied if deep_retouch_applied is not None else _as_bool(row["deep_retouch_applied"])
        now = utc_now()
        cur.execute(
            """
            UPDATE tasks
            SET name = %s, recipe_json = %s, ai_assets_json = %s, deep_retouch_applied = %s, updated_at = %s
            WHERE id = %s AND user_id = %s
            """,
            (new_name, new_recipe, new_ai, new_deep, now, task_id, user_id),
        )
        cur.execute(
            "UPDATE projects SET updated_at = %s WHERE id = %s AND user_id = %s",
            (now, row["project_id"], user_id),
        )
    return get_task(user_id, task_id, include_detail=True)


def requeue_task_analysis(
    user_id: str,
    task_id: str,
    *,
    deep_retouch: bool = False,
    deep_strength: float = 0.6,
) -> Optional[Dict[str, Any]]:
    now = utc_now()
    with db.transaction() as cur:
        cur.execute("SELECT id, project_id FROM tasks WHERE id = %s AND user_id = %s", (task_id, user_id))
        row = cur.fetchone()
        if row is None:
            return None
        cur.execute(
            """
            UPDATE tasks
            SET status = 'queued', stage = 'queued', stage_label = '排队等待 AI 分析…',
                progress = 0, error_message = NULL,
                deep_retouch_requested = %s, deep_retouch_strength = %s,
                updated_at = %s
            WHERE id = %s AND user_id = %s
            """,
            (deep_retouch, float(deep_strength), now, task_id, user_id),
        )
    return get_task(user_id, task_id, include_detail=True)


def delete_task(user_id: str, task_id: str) -> Optional[Tuple[str, str]]:
    """Delete task row and return (project_id, task_id) if deleted."""
    with db.transaction() as cur:
        cur.execute("SELECT id, project_id FROM tasks WHERE id = %s AND user_id = %s", (task_id, user_id))
        row = cur.fetchone()
        if row is None:
            return None
        project_id = row["project_id"]
        cur.execute("DELETE FROM tasks WHERE id = %s AND user_id = %s", (task_id, user_id))
        cur.execute(
            """
            UPDATE projects
            SET cover_task_id = CASE WHEN cover_task_id = %s THEN NULL ELSE cover_task_id END,
                updated_at = %s
            WHERE id = %s AND user_id = %s
            """,
            (task_id, utc_now(), project_id, user_id),
        )
        return project_id, task_id


# ---------------------------------------------------------------------------
# Background Persistent Task Worker Helpers
# ---------------------------------------------------------------------------
def reset_stale_running_tasks() -> int:
    now = utc_now()
    with db.transaction() as cur:
        cur.execute(
            """
            UPDATE tasks
            SET status = 'queued', stage = 'queued', stage_label = '服务重启，重新排队分析…',
                progress = 0, updated_at = %s
            WHERE status = 'running'
            """,
            (now,),
        )
        return cur.rowcount


def claim_next_queued_task() -> Optional[Dict[str, Any]]:
    now = utc_now()
    with db.transaction() as cur:
        cur.execute(
            """
            SELECT * FROM tasks
            WHERE status = 'queued'
            ORDER BY created_at ASC
            LIMIT 1
            FOR UPDATE SKIP LOCKED
            """
        )
        row = cur.fetchone()
        if row is None:
            return None
        cur.execute(
            """
            UPDATE tasks
            SET status = 'running', stage = 'starting', stage_label = '正在启动人像分析…',
                progress = 5, error_message = NULL, updated_at = %s
            WHERE id = %s
            """,
            (now, row["id"]),
        )
        row["status"] = "running"
        return row


def update_task_progress(task_id: str, stage: str, stage_label: str, progress: int) -> None:
    with db.transaction() as cur:
        cur.execute(
            """
            UPDATE tasks
            SET stage = %s, stage_label = %s, progress = %s, updated_at = %s
            WHERE id = %s AND status = 'running'
            """,
            (stage, stage_label, max(0, min(99, int(progress))), utc_now(), task_id),
        )


def complete_task_analysis(
    task_id: str,
    *,
    ai_assets: Dict[str, Any],
    deep_retouch_applied: bool,
    file_bytes: Optional[int] = None,
) -> bool:
    now = utc_now()
    with db.transaction() as cur:
        cur.execute("SELECT id, project_id, ai_assets_json, file_bytes FROM tasks WHERE id = %s", (task_id,))
        row = cur.fetchone()
        if row is None:
            return False
        existing_ai = _parse_json_obj(row.get("ai_assets_json"))
        # Preserve existing matting/inpaint urls if re-analyzing
        merged = dict(existing_ai)
        merged.update(ai_assets)
        new_bytes = int(file_bytes) if file_bytes is not None else int(row.get("file_bytes") or 0)
        cur.execute(
            """
            UPDATE tasks
            SET status = 'completed', stage = 'completed', stage_label = '分析完成',
                progress = 100, error_message = NULL,
                ai_assets_json = %s, deep_retouch_applied = %s, file_bytes = %s,
                updated_at = %s
            WHERE id = %s
            """,
            (json.dumps(merged, ensure_ascii=False), deep_retouch_applied, new_bytes, now, task_id),
        )
        cur.execute("UPDATE projects SET updated_at = %s WHERE id = %s", (now, row["project_id"]))
        return True


def fail_task_analysis(task_id: str, error_message: str) -> None:
    now = utc_now()
    with db.transaction() as cur:
        cur.execute(
            """
            UPDATE tasks
            SET status = 'failed', stage = 'failed', stage_label = '分析失败',
                error_message = %s, updated_at = %s
            WHERE id = %s
            """,
            ((error_message or "分析失败")[:500], now, task_id),
        )


def merge_task_ai_fields(user_id: str, task_id: str, fields: Dict[str, Any], file_bytes: Optional[int] = None) -> None:
    now = utc_now()
    with db.transaction() as cur:
        cur.execute("SELECT ai_assets_json, file_bytes FROM tasks WHERE id = %s AND user_id = %s", (task_id, user_id))
        row = cur.fetchone()
        if row is None:
            return
        merged = _parse_json_obj(row.get("ai_assets_json"))
        merged.update(fields)
        new_bytes = int(file_bytes) if file_bytes is not None else int(row.get("file_bytes") or 0)
        cur.execute(
            "UPDATE tasks SET ai_assets_json = %s, file_bytes = %s, updated_at = %s WHERE id = %s AND user_id = %s",
            (json.dumps(merged, ensure_ascii=False), new_bytes, now, task_id, user_id),
        )
