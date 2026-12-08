"""Account authentication, admin user management, projects, and multi-image task routes."""

from __future__ import annotations

import logging
import mimetypes
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app import accounts_repo
from app.admission import admission_controller
from app.auth import AuthResult, SESSION_COOKIE_NAME, auth_guard, login_rate_limiter
from app.storage_fs import tenant_storage
from app.task_worker import task_worker
from core.db import db
from core.env import ceivi_env_int

logger = logging.getLogger("ceivi.accounts")

router = APIRouter(prefix="/api", tags=["accounts"])


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------
class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class ChangeOwnPasswordRequest(BaseModel):
    currentPassword: str = Field(..., min_length=1, max_length=128)
    newPassword: str = Field(..., min_length=8, max_length=128)


class AdminCreateUserRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=32)
    password: str = Field(..., min_length=8, max_length=128)
    displayName: str = Field(default="", max_length=64)
    role: str = Field(default="user")
    storageQuotaMb: Optional[int] = Field(default=None, ge=10, le=512_000)


class AdminUpdateUserRequest(BaseModel):
    displayName: Optional[str] = Field(default=None, max_length=64)
    isActive: Optional[bool] = Field(default=None)
    role: Optional[str] = Field(default=None)
    storageQuotaMb: Optional[int] = Field(default=None, ge=10, le=512_000)


class AdminResetPasswordRequest(BaseModel):
    newPassword: str = Field(..., min_length=8, max_length=128)


class ProjectCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    description: str = Field(default="", max_length=400)


class ProjectUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=100)
    description: Optional[str] = Field(default=None, max_length=400)


class TaskUpdateRequest(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=160)
    recipe: Optional[Dict[str, Any]] = Field(default=None)
    aiAssets: Optional[Dict[str, Any]] = Field(default=None)
    deepRetouchApplied: Optional[bool] = Field(default=None)


class TaskAnalyzeRequest(BaseModel):
    deepRetouch: bool = Field(default=False)
    deepStrength: float = Field(default=0.6, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _require_account_mode() -> None:
    if auth_guard.mode() != "account":
        raise HTTPException(status_code=404, detail="Account mode is not enabled on this server")
    if not db.is_ready:
        raise HTTPException(status_code=503, detail="数据库暂不可用，请稍后重试")


def _current_auth(request: Request) -> AuthResult:
    _require_account_mode()
    auth: Optional[AuthResult] = getattr(request.state, "auth", None)
    if auth is None or not auth.authenticated or not auth.user_id:
        raise HTTPException(status_code=401, detail="请先登录账号")
    return auth


def _require_admin(request: Request) -> AuthResult:
    auth = _current_auth(request)
    if auth.role != "admin":
        raise HTTPException(status_code=403, detail="仅管理员可执行此操作")
    return auth


def _is_secure_request(request: Request) -> bool:
    proto = request.headers.get("X-Forwarded-Proto", "").split(",")[0].strip().lower()
    if proto:
        return proto == "https"
    return request.url.scheme == "https"


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
    if fwd:
        return fwd
    return request.client.host if request.client else "unknown"


# ---------------------------------------------------------------------------
# 1. Authentication (/api/auth/*)
# ---------------------------------------------------------------------------
@router.post("/auth/login")
def login(body: LoginRequest, request: Request) -> JSONResponse:
    _require_account_mode()
    ip = _client_ip(request)
    uname_key = f"user:{body.username.strip().lower()}"
    ip_key = f"ip:{ip}"
    if login_rate_limiter.is_limited(ip_key, uname_key):
        raise HTTPException(status_code=429, detail="登录失败次数过多，请 5 分钟后再试")

    user = accounts_repo.authenticate_credentials(body.username, body.password)
    if user is None:
        login_rate_limiter.record_failure(ip_key, uname_key)
        raise HTTPException(status_code=401, detail="用户名或密码错误，或账号已停用")

    login_rate_limiter.clear(uname_key)
    raw_token, _, expires_at = accounts_repo.create_session(
        user["id"], user_agent=request.headers.get("User-Agent", "")
    )
    ttl_sec = max(1, ceivi_env_int("SESSION_TTL_DAYS", 14)) * 86400
    resp = JSONResponse(
        status_code=200,
        content={"user": user, "token": raw_token, "expiresAt": expires_at},
        headers={"Cache-Control": "no-store"},
    )
    resp.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=raw_token,
        httponly=True,
        secure=_is_secure_request(request),
        samesite="lax",
        max_age=ttl_sec,
        path="/",
    )
    return resp


@router.post("/auth/logout")
def logout(request: Request) -> JSONResponse:
    if auth_guard.mode() == "account" and db.is_ready:
        token = auth_guard.extract_session_token(request)
        if token:
            accounts_repo.revoke_session_by_token(token)
    resp = JSONResponse(status_code=200, content={"ok": True}, headers={"Cache-Control": "no-store"})
    resp.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return resp


@router.get("/auth/me")
def get_me(request: Request) -> Dict[str, Any]:
    auth = _current_auth(request)
    user = accounts_repo.get_user_by_id(auth.user_id)
    if user is None or not user["isActive"]:
        raise HTTPException(status_code=401, detail="账号不存在或已停用")
    return {"user": user}


@router.put("/auth/password")
def change_own_password(body: ChangeOwnPasswordRequest, request: Request) -> Dict[str, Any]:
    auth = _current_auth(request)
    try:
        ok = accounts_repo.change_password(
            auth.user_id,
            body.newPassword,
            current_password=body.currentPassword,
            keep_session_id=auth.session_id,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not ok:
        raise HTTPException(status_code=404, detail="账号不存在")
    return {"ok": True}


# ---------------------------------------------------------------------------
# 2. Admin User Management (/api/admin/users/*)
# ---------------------------------------------------------------------------
@router.get("/admin/users")
def admin_list_users(request: Request) -> Dict[str, Any]:
    _require_admin(request)
    return {"users": accounts_repo.list_users()}


@router.post("/admin/users", status_code=201)
def admin_create_user(body: AdminCreateUserRequest, request: Request) -> Dict[str, Any]:
    _require_admin(request)
    quota = body.storageQuotaMb * 1024 * 1024 if body.storageQuotaMb is not None else None
    try:
        user = accounts_repo.create_user(
            body.username,
            body.password,
            display_name=body.displayName,
            role=body.role,
            storage_quota_bytes=quota,
        )
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"user": user}


@router.patch("/admin/users/{user_id}")
def admin_update_user(user_id: str, body: AdminUpdateUserRequest, request: Request) -> Dict[str, Any]:
    admin = _require_admin(request)
    quota = body.storageQuotaMb * 1024 * 1024 if body.storageQuotaMb is not None else None
    try:
        user = accounts_repo.update_user_admin(
            user_id,
            actor_user_id=admin.user_id,
            display_name=body.displayName,
            is_active=body.isActive,
            role=body.role,
            storage_quota_bytes=quota,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if user is None:
        raise HTTPException(status_code=404, detail="用户不存在")
    return {"user": user}


@router.put("/admin/users/{user_id}/password")
def admin_reset_password(user_id: str, body: AdminResetPasswordRequest, request: Request) -> Dict[str, Any]:
    _require_admin(request)
    try:
        ok = accounts_repo.change_password(user_id, body.newPassword)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not ok:
        raise HTTPException(status_code=404, detail="用户不存在")
    return {"ok": True}


@router.delete("/admin/users/{user_id}")
def admin_delete_user(user_id: str, request: Request) -> Dict[str, Any]:
    admin = _require_admin(request)
    try:
        deleted = accounts_repo.delete_user(user_id, actor_user_id=admin.user_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="用户不存在")
    tenant_storage.delete_user_files(user_id)
    return {"ok": True, "deletedUserId": user_id}


# ---------------------------------------------------------------------------
# 3. Projects (/api/projects/*) — strictly scoped to current user
# ---------------------------------------------------------------------------
@router.get("/projects")
def list_projects(request: Request) -> Dict[str, Any]:
    auth = _current_auth(request)
    return {"projects": accounts_repo.list_projects(auth.user_id)}


@router.post("/projects", status_code=201)
def create_project(body: ProjectCreateRequest, request: Request) -> Dict[str, Any]:
    auth = _current_auth(request)
    try:
        project = accounts_repo.create_project(auth.user_id, body.name, body.description)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"project": project}


@router.get("/projects/{project_id}")
def get_project(project_id: str, request: Request) -> Dict[str, Any]:
    auth = _current_auth(request)
    project = accounts_repo.get_project(auth.user_id, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    return {"project": project}


@router.patch("/projects/{project_id}")
def update_project(project_id: str, body: ProjectUpdateRequest, request: Request) -> Dict[str, Any]:
    auth = _current_auth(request)
    try:
        project = accounts_repo.update_project(
            auth.user_id, project_id, name=body.name, description=body.description
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if project is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    return {"project": project}


@router.delete("/projects/{project_id}")
def delete_project(project_id: str, request: Request) -> Dict[str, Any]:
    auth = _current_auth(request)
    deleted = accounts_repo.delete_project(auth.user_id, project_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="项目不存在")
    tenant_storage.delete_project_files(auth.user_id, project_id)
    return {"ok": True, "deletedProjectId": project_id}


# ---------------------------------------------------------------------------
# 4. Multi-Image Tasks inside a Project (/api/projects/{id}/tasks, /api/tasks/*)
# ---------------------------------------------------------------------------
@router.get("/projects/{project_id}/tasks")
def list_project_tasks(project_id: str, request: Request) -> Dict[str, Any]:
    auth = _current_auth(request)
    tasks = accounts_repo.list_tasks(auth.user_id, project_id)
    if tasks is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    return {"tasks": tasks}


@router.post("/projects/{project_id}/tasks", status_code=201)
def create_project_tasks(
    project_id: str,
    request: Request,
    images: List[UploadFile] = File(...),
    deep_retouch: Optional[str] = Form(default=None),
    deep_strength: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    """Upload 1..N images into a project and immediately queue ALL for GPU portrait analysis."""
    auth = _current_auth(request)
    project = accounts_repo.get_project(auth.user_id, project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="项目不存在")
    if not images:
        raise HTTPException(status_code=400, detail="请至少选择一张照片")

    max_batch = ceivi_env_int("MAX_BATCH_UPLOAD_FILES", 30)
    if len(images) > max_batch:
        raise HTTPException(status_code=400, detail=f"单次最多导入 {max_batch} 张照片")

    want_deep = str(deep_retouch or "").strip().lower() in ("1", "true", "yes", "on")
    strength = 0.6
    if deep_strength not in (None, ""):
        try:
            strength = max(0.0, min(1.0, float(deep_strength)))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid deep_strength") from exc

    used_bytes, quota_bytes = accounts_repo.get_user_storage_usage(auth.user_id)
    created: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []

    for upload in images:
        fname = (upload.filename or "photo.jpg").strip() or "photo.jpg"
        task_id = f"tsk_{uuid.uuid4().hex[:16]}"
        try:
            with admission_controller.byte_reservation() as res:
                raw_bytes = admission_controller.read_bounded_upload(upload, res)
            if not raw_bytes:
                errors.append({"name": fname, "error": "空文件"})
                continue
            if used_bytes + len(raw_bytes) > quota_bytes:
                errors.append({"name": fname, "error": "已超出当前账号存储配额"})
                continue
            stored = tenant_storage.save_task_upload(
                auth.user_id,
                project_id,
                task_id,
                raw_bytes,
                mime_type=upload.content_type or "image/jpeg",
                filename=fname,
            )
            used_bytes += stored.total_bytes
            task = accounts_repo.create_task(
                task_id=task_id,
                user_id=auth.user_id,
                project_id=project_id,
                name=fname,
                width=stored.width,
                height=stored.height,
                proxy_width=stored.proxy_width,
                proxy_height=stored.proxy_height,
                mime_type=stored.mime_type,
                original_path=stored.original_rel,
                proxy_path=stored.proxy_rel,
                thumb_path=stored.thumb_rel,
                file_bytes=stored.total_bytes,
                deep_retouch_requested=want_deep,
                deep_retouch_strength=strength,
                initial_status="queued",
            )
            created.append(task)
        except HTTPException as exc:
            tenant_storage.delete_task_files(auth.user_id, project_id, task_id)
            errors.append({"name": fname, "error": str(exc.detail)})
        except Exception as exc:
            tenant_storage.delete_task_files(auth.user_id, project_id, task_id)
            errors.append({"name": fname, "error": f"图片解析失败: {exc}"})

    if created:
        task_worker.wake()
    if not created and errors:
        raise HTTPException(status_code=400, detail=errors[0]["error"])
    return {"tasks": created, "errors": errors}


@router.get("/tasks/{task_id}")
def get_task(task_id: str, request: Request) -> Dict[str, Any]:
    auth = _current_auth(request)
    task = accounts_repo.get_task(auth.user_id, task_id, include_detail=True)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {"task": task}


@router.patch("/tasks/{task_id}")
def update_task(task_id: str, body: TaskUpdateRequest, request: Request) -> Dict[str, Any]:
    auth = _current_auth(request)
    task = accounts_repo.update_task(
        auth.user_id,
        task_id,
        name=body.name,
        recipe=body.recipe,
        ai_assets=body.aiAssets,
        deep_retouch_applied=body.deepRetouchApplied,
    )
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return {"task": task}


@router.delete("/tasks/{task_id}")
def delete_task(task_id: str, request: Request) -> Dict[str, Any]:
    auth = _current_auth(request)
    deleted = accounts_repo.delete_task(auth.user_id, task_id)
    if deleted is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    project_id, tid = deleted
    tenant_storage.delete_task_files(auth.user_id, project_id, tid)
    return {"ok": True, "deletedTaskId": tid}


@router.post("/tasks/{task_id}/analyze")
def requeue_task(task_id: str, body: TaskAnalyzeRequest, request: Request) -> Dict[str, Any]:
    auth = _current_auth(request)
    task = accounts_repo.requeue_task_analysis(
        auth.user_id,
        task_id,
        deep_retouch=body.deepRetouch,
        deep_strength=body.deepStrength,
    )
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    task_worker.wake()
    return {"task": task}


@router.get("/tasks/{task_id}/files/{kind}")
def get_task_file(task_id: str, kind: str, request: Request) -> FileResponse:
    auth = _current_auth(request)
    if kind not in ("original", "proxy", "thumb"):
        raise HTTPException(status_code=404, detail="未知文件类型")
    row = accounts_repo.get_task_raw(auth.user_id, task_id)
    if row is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    col = f"{kind}_path"
    rel = row.get(col) or ""
    if not rel:
        raise HTTPException(status_code=404, detail="文件不存在")
    try:
        path = tenant_storage.resolve_relative(rel)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not path.is_file():
        raise HTTPException(status_code=404, detail="文件不存在")
    media_type = row.get("mime_type") if kind == "original" else "image/jpeg"
    return FileResponse(
        path,
        media_type=media_type,
        headers={"Cache-Control": "private, max-age=86400"},
    )


@router.get("/tasks/{task_id}/ai/{filename}")
def get_task_ai_artifact(task_id: str, filename: str, request: Request) -> FileResponse:
    auth = _current_auth(request)
    row = accounts_repo.get_task_raw(auth.user_id, task_id)
    if row is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    try:
        path = tenant_storage.resolve_ai_file(auth.user_id, row["project_id"], task_id, filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if path is None:
        raise HTTPException(status_code=404, detail="AI 产物不存在")
    media_type, _ = mimetypes.guess_type(str(path))
    return FileResponse(
        path,
        media_type=media_type or "application/octet-stream",
        headers={"Cache-Control": "private, max-age=86400"},
    )
