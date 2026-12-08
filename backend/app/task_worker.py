"""Persistent single-worker GPU-serialized portrait analysis queue backed by PostgreSQL `tasks`."""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Dict, Optional

from app import accounts_repo
from app.admission import admission_controller
from app.storage_fs import tenant_storage
from core.db import db

logger = logging.getLogger("ceivi.task_worker")

# Signature: (task_row, raw_bytes, progress_cb) -> (ai_assets_dict, deep_retouch_applied)
TaskAnalyzerFn = Callable[
    [Dict[str, Any], bytes, Callable[[str, str, int], None]],
    tuple[Dict[str, Any], bool],
]


class PersistentTaskWorker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._analyzer: Optional[TaskAnalyzerFn] = None

    def start(self, analyzer: TaskAnalyzerFn) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                self._analyzer = analyzer
                self._wake.set()
                return
            self._analyzer = analyzer
            self._stop.clear()
            self._wake.clear()
            try:
                recovered = accounts_repo.reset_stale_running_tasks()
                if recovered:
                    logger.info("Recovered %d interrupted running task(s) back to queued", recovered)
            except Exception as exc:
                logger.warning("Could not recover stale running tasks: %s", exc)
            self._thread = threading.Thread(
                target=self._run_loop,
                name="ceivi-task-worker",
                daemon=True,
            )
            self._thread.start()
            self._wake.set()
            logger.info("PersistentTaskWorker started")

    def wake(self) -> None:
        self._wake.set()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._wake.set()
        with self._lock:
            th = self._thread
            self._thread = None
        if th is not None and th.is_alive():
            th.join(timeout=timeout)

    def process_one_now(self) -> bool:
        """Process a single queued task synchronously (also useful for deterministic unit tests)."""
        if not db.is_ready or self._analyzer is None:
            return False
        task = accounts_repo.claim_next_queued_task()
        if task is None:
            return False
        self._execute_task(task)
        return True

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            try:
                if not db.is_ready or self._analyzer is None:
                    self._wake.wait(timeout=1.0)
                    continue
                task = accounts_repo.claim_next_queued_task()
                if task is None:
                    self._wake.wait(timeout=2.0)
                    continue
                self._execute_task(task)
            except Exception as exc:
                logger.exception("Unexpected error in PersistentTaskWorker loop: %s", exc)
                self._wake.wait(timeout=2.0)

    def _execute_task(self, task: Dict[str, Any]) -> None:
        task_id = task["id"]
        user_id = task["user_id"]
        project_id = task["project_id"]
        analyzer = self._analyzer
        assert analyzer is not None

        try:
            rel_path = task.get("proxy_path") or task.get("original_path") or ""
            if not rel_path:
                raise RuntimeError("任务图像文件缺失")
            img_path = tenant_storage.resolve_relative(rel_path)
            if not img_path.is_file():
                raise RuntimeError("任务图像文件不存在")
            raw_bytes = img_path.read_bytes()

            def _progress(stage: str, label: str, pct: int) -> None:
                try:
                    accounts_repo.update_task_progress(task_id, stage, label, pct)
                except Exception:
                    pass

            with admission_controller.heavy_slot(wait=True):
                ai_assets, deep_applied = analyzer(task, raw_bytes, _progress)

            total_bytes = tenant_storage.measure_task_bytes(user_id, project_id, task_id)
            saved = accounts_repo.complete_task_analysis(
                task_id,
                ai_assets=ai_assets,
                deep_retouch_applied=deep_applied,
                file_bytes=total_bytes,
            )
            if not saved:
                # Task was deleted while analyzing; clean up any generated AI files
                tenant_storage.delete_task_files(user_id, project_id, task_id)
        except Exception as exc:
            logger.exception("Task %s analysis failed: %s", task_id, exc)
            try:
                accounts_repo.fail_task_analysis(task_id, str(exc) or "人像分析失败")
            except Exception:
                pass


task_worker = PersistentTaskWorker()
