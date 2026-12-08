"""Per-user persistent file storage for Ceivi Studio projects, tasks, and AI artifacts.

Directory layout under `DATA_DIR` (mounted from `ceivi-data-pvc` in K3s):
  users/<user_id>/projects/<project_id>/tasks/<task_id>/
    original.<ext>
    proxy.jpg
    thumb.jpg
    ai/<artifact_filename>
"""

from __future__ import annotations

import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image

from app.config import DATA_DIR, TASK_PROXY_MAX_EDGE, TASK_THUMB_MAX_EDGE
from app.image_utils import decode_image_bytes, resize_long_edge

logger = logging.getLogger("ceivi.storage")

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")
_SAFE_FILE_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")


def _check_id(value: str, label: str) -> str:
    if not value or not _SAFE_ID_RE.fullmatch(value):
        raise ValueError(f"Invalid {label}")
    return value


def _check_filename(name: str) -> str:
    if not name or "/" in name or "\\" in name or ".." in name or not _SAFE_FILE_RE.fullmatch(name):
        raise ValueError("Invalid filename")
    return name


def _ext_for_mime(mime_type: str, filename: str = "") -> str:
    m = (mime_type or "").lower().strip()
    if m in ("image/png",):
        return ".png"
    if m in ("image/webp",):
        return ".webp"
    if m in ("image/jpeg", "image/jpg"):
        return ".jpg"
    suffix = Path(filename or "").suffix.lower()
    if suffix in (".jpg", ".jpeg", ".png", ".webp"):
        return ".jpg" if suffix == ".jpeg" else suffix
    return ".jpg"


@dataclass(frozen=True)
class StoredImageResult:
    width: int
    height: int
    proxy_width: int
    proxy_height: int
    mime_type: str
    original_rel: str
    proxy_rel: str
    thumb_rel: str
    total_bytes: int


class TenantFileStorage:
    def __init__(self, root_dir: Path = DATA_DIR) -> None:
        self.root_dir = Path(root_dir)

    def _root(self) -> Path:
        root = self.root_dir.resolve()
        root.mkdir(parents=True, exist_ok=True)
        return root

    def user_dir(self, user_id: str) -> Path:
        uid = _check_id(user_id, "user_id")
        return self._root() / "users" / uid

    def project_dir(self, user_id: str, project_id: str) -> Path:
        pid = _check_id(project_id, "project_id")
        return self.user_dir(user_id) / "projects" / pid

    def task_dir(self, user_id: str, project_id: str, task_id: str) -> Path:
        tid = _check_id(task_id, "task_id")
        return self.project_dir(user_id, project_id) / "tasks" / tid

    def task_ai_dir(self, user_id: str, project_id: str, task_id: str) -> Path:
        return self.task_dir(user_id, project_id, task_id) / "ai"

    def resolve_relative(self, rel_path: str) -> Path:
        root = self._root()
        target = (root / rel_path).resolve()
        if not target.is_relative_to(root):
            raise ValueError("Path traversal rejected")
        return target

    def save_task_upload(
        self,
        user_id: str,
        project_id: str,
        task_id: str,
        raw_bytes: bytes,
        *,
        mime_type: str = "image/jpeg",
        filename: str = "photo.jpg",
    ) -> StoredImageResult:
        """Validate uploaded image bytes and persist original + proxy + thumb under tenant dir."""
        rgb_orig, orig_w, orig_h = decode_image_bytes(raw_bytes)
        tdir = self.task_dir(user_id, project_id, task_id)
        tdir.mkdir(parents=True, exist_ok=True)

        ext = _ext_for_mime(mime_type, filename)
        norm_mime = {
            ".png": "image/png",
            ".webp": "image/webp",
            ".jpg": "image/jpeg",
        }[ext]

        orig_path = tdir / f"original{ext}"
        orig_path.write_bytes(raw_bytes)

        proxy_rgb, _ = resize_long_edge(rgb_orig, TASK_PROXY_MAX_EDGE)
        ph, pw = proxy_rgb.shape[:2]
        proxy_path = tdir / "proxy.jpg"
        Image.fromarray(proxy_rgb, mode="RGB").save(
            proxy_path, format="JPEG", quality=92, optimize=True, subsampling=0
        )

        thumb_rgb, _ = resize_long_edge(rgb_orig, TASK_THUMB_MAX_EDGE)
        thumb_path = tdir / "thumb.jpg"
        Image.fromarray(thumb_rgb, mode="RGB").save(
            thumb_path, format="JPEG", quality=84, optimize=True
        )

        root = self._root()
        total_bytes = sum(p.stat().st_size for p in (orig_path, proxy_path, thumb_path) if p.exists())
        return StoredImageResult(
            width=orig_w,
            height=orig_h,
            proxy_width=pw,
            proxy_height=ph,
            mime_type=norm_mime,
            original_rel=orig_path.relative_to(root).as_posix(),
            proxy_rel=proxy_path.relative_to(root).as_posix(),
            thumb_rel=thumb_path.relative_to(root).as_posix(),
            total_bytes=total_bytes,
        )

    def save_ai_mask_png(self, user_id: str, project_id: str, task_id: str, name: str, mask_u8: np.ndarray) -> str:
        fname = _check_filename(f"{name}.png")
        ai_dir = self.task_ai_dir(user_id, project_id, task_id)
        ai_dir.mkdir(parents=True, exist_ok=True)
        if mask_u8.ndim == 3:
            mask_u8 = mask_u8[:, :, 0]
        arr = np.clip(mask_u8, 0, 255).astype(np.uint8)
        out_path = ai_dir / fname
        cv2.imwrite(str(out_path), arr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        return f"/api/tasks/{task_id}/ai/{fname}"

    def save_ai_rgb_png(self, user_id: str, project_id: str, task_id: str, name: str, rgb_u8: np.ndarray) -> str:
        fname = _check_filename(f"{name}.png")
        ai_dir = self.task_ai_dir(user_id, project_id, task_id)
        ai_dir.mkdir(parents=True, exist_ok=True)
        arr = np.clip(rgb_u8, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        out_path = ai_dir / fname
        cv2.imwrite(str(out_path), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        return f"/api/tasks/{task_id}/ai/{fname}"

    def save_ai_rgb_jpg(
        self, user_id: str, project_id: str, task_id: str, name: str, rgb_u8: np.ndarray, quality: int = 94
    ) -> str:
        fname = _check_filename(f"{name}.jpg")
        ai_dir = self.task_ai_dir(user_id, project_id, task_id)
        ai_dir.mkdir(parents=True, exist_ok=True)
        arr = np.clip(rgb_u8, 0, 255).astype(np.uint8)
        out_path = ai_dir / fname
        Image.fromarray(arr, mode="RGB").save(
            out_path, format="JPEG", quality=quality, optimize=True, subsampling=0
        )
        return f"/api/tasks/{task_id}/ai/{fname}"

    def resolve_ai_file(self, user_id: str, project_id: str, task_id: str, filename: str) -> Optional[Path]:
        fname = _check_filename(filename)
        ai_dir = self.task_ai_dir(user_id, project_id, task_id).resolve()
        candidate = (ai_dir / fname).resolve()
        if not candidate.is_relative_to(ai_dir) or not candidate.is_file():
            return None
        return candidate

    def measure_task_bytes(self, user_id: str, project_id: str, task_id: str) -> int:
        tdir = self.task_dir(user_id, project_id, task_id)
        if not tdir.exists():
            return 0
        return sum(p.stat().st_size for p in tdir.rglob("*") if p.is_file())

    def delete_task_files(self, user_id: str, project_id: str, task_id: str) -> None:
        try:
            shutil.rmtree(self.task_dir(user_id, project_id, task_id), ignore_errors=True)
        except Exception as exc:
            logger.warning("Failed deleting task files for %s: %s", task_id, exc)

    def delete_project_files(self, user_id: str, project_id: str) -> None:
        try:
            shutil.rmtree(self.project_dir(user_id, project_id), ignore_errors=True)
        except Exception as exc:
            logger.warning("Failed deleting project files for %s: %s", project_id, exc)

    def delete_user_files(self, user_id: str) -> None:
        try:
            shutil.rmtree(self.user_dir(user_id), ignore_errors=True)
        except Exception as exc:
            logger.warning("Failed deleting user files for %s: %s", user_id, exc)


tenant_storage = TenantFileStorage()
