"""SHA-256 in-memory + disk LRU cache for L2 AI vision artifacts.

Stores generated masks, delta maps, clean background plates, matting alphas,
and proxy JPEGs under `backend/cache/<namespace>/<filename>` and serves them
via `/api/cache/<namespace>/<filename>` so JSON payloads stay small and browsers
can stream textures in parallel with zero base64 bloat.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from app.config import CACHE_DIR, DISK_CACHE_MAX_DIRS, MEMORY_CACHE_MAX_ITEMS


def sha256_bytes(*parts: bytes) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p)
    return h.hexdigest()[:32]


class CacheStore:
    def __init__(
        self,
        cache_dir: Path = CACHE_DIR,
        max_memory_items: int = MEMORY_CACHE_MAX_ITEMS,
        max_disk_dirs: int = DISK_CACHE_MAX_DIRS,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_memory_items = max_memory_items
        self.max_disk_dirs = max_disk_dirs
        self._lock = threading.Lock()
        self._memory: OrderedDict[str, Dict[str, Any]] = OrderedDict()

    def get_json(self, key: str) -> Optional[Dict[str, Any]]:
        """Retrieve cached response dict from memory LRU or disk JSON."""
        with self._lock:
            if key in self._memory:
                self._memory.move_to_end(key)
                return dict(self._memory[key])

        meta_path = self.cache_dir / key / "_meta.json"
        if meta_path.exists():
            try:
                data = json.loads(meta_path.read_text(encoding="utf-8"))
                # Touch directory mtime for disk LRU
                try:
                    meta_path.touch()
                except Exception:
                    pass
                with self._lock:
                    self._memory[key] = data
                    self._memory.move_to_end(key)
                    while len(self._memory) > self.max_memory_items:
                        self._memory.popitem(last=False)
                return dict(data)
            except Exception:
                return None
        return None

    def set_json(self, key: str, payload: Dict[str, Any]) -> None:
        """Persist response dict into both memory LRU and disk metadata."""
        entry_dir = self.cache_dir / key
        entry_dir.mkdir(parents=True, exist_ok=True)
        meta_path = entry_dir / "_meta.json"
        tmp_path = entry_dir / "_meta.json.tmp"
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(meta_path)

        with self._lock:
            self._memory[key] = dict(payload)
            self._memory.move_to_end(key)
            while len(self._memory) > self.max_memory_items:
                self._memory.popitem(last=False)

        self._prune_disk_if_needed()

    def save_mask_png(self, namespace: str, name: str, mask_u8: np.ndarray) -> str:
        """Save single-channel uint8 grayscale mask PNG and return /api/cache URL."""
        if mask_u8.ndim == 3:
            mask_u8 = mask_u8[:, :, 0]
        arr = np.clip(mask_u8, 0, 255).astype(np.uint8)
        entry_dir = self.cache_dir / namespace
        entry_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{name}.png"
        out_path = entry_dir / filename
        # Fast compression level 3 keeps PNG tiny & encoding < 8ms on CPU
        cv2.imwrite(str(out_path), arr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        return f"/api/cache/{namespace}/{filename}"

    def save_rgb_png(self, namespace: str, name: str, rgb_u8: np.ndarray) -> str:
        """Save RGB uint8 array as PNG and return /api/cache URL."""
        arr = np.clip(rgb_u8, 0, 255).astype(np.uint8)
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        entry_dir = self.cache_dir / namespace
        entry_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{name}.png"
        out_path = entry_dir / filename
        cv2.imwrite(str(out_path), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        return f"/api/cache/{namespace}/{filename}"

    def save_rgb_jpg(
        self, namespace: str, name: str, rgb_u8: np.ndarray, quality: int = 92
    ) -> str:
        """Save RGB uint8 array as high-quality JPEG and return /api/cache URL."""
        arr = np.clip(rgb_u8, 0, 255).astype(np.uint8)
        entry_dir = self.cache_dir / namespace
        entry_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{name}.jpg"
        out_path = entry_dir / filename
        Image.fromarray(arr, mode="RGB").save(
            out_path, format="JPEG", quality=quality, optimize=True, subsampling=0
        )
        return f"/api/cache/{namespace}/{filename}"

    def save_rgba_png(self, namespace: str, name: str, rgba_u8: np.ndarray) -> str:
        """Save RGBA uint8 array as PNG and return /api/cache URL."""
        arr = np.clip(rgba_u8, 0, 255).astype(np.uint8)
        bgra = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
        entry_dir = self.cache_dir / namespace
        entry_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{name}.png"
        out_path = entry_dir / filename
        cv2.imwrite(str(out_path), bgra, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        return f"/api/cache/{namespace}/{filename}"

    def _prune_disk_if_needed(self) -> None:
        try:
            dirs = [p for p in self.cache_dir.iterdir() if p.is_dir()]
            if len(dirs) <= self.max_disk_dirs:
                return
            dirs.sort(key=lambda d: d.stat().st_mtime)
            excess = len(dirs) - self.max_disk_dirs
            for victim in dirs[:excess]:
                shutil.rmtree(victim, ignore_errors=True)
        except Exception:
            pass

    def stats(self) -> Dict[str, int]:
        disk_entries = 0
        disk_bytes = 0
        try:
            for item in self.cache_dir.iterdir():
                if item.is_dir():
                    disk_entries += 1
                    for f in item.rglob("*"):
                        if f.is_file():
                            disk_bytes += f.stat().st_size
        except Exception:
            pass
        with self._lock:
            mem_entries = len(self._memory)
        return {
            "memoryEntries": mem_entries,
            "diskEntries": disk_entries,
            "diskBytes": disk_bytes,
        }


cache_store = CacheStore()
