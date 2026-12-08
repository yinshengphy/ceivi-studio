"""Background job manager with hard admission caps, deduplication, and payload RAM tracking.

Decouples long-running CPU neural inference from synchronous HTTP request lifecycles
so public HTTPS traffic behind Cloudflare Tunnel (100s origin timeout) and Traefik
never hits 524/504 gateway timeouts, while enforcing strict bounds on active + queued
jobs and aggregate in-flight payload memory.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

from app.admission import AdmissionRejected, admission_controller
from core.env import ceivi_env_int

logger = logging.getLogger("ceivi.jobs")

ProgressCallback = Callable[[str, str, int], None]


@dataclass
class JobRecord:
    job_id: str
    kind: str
    dedupe_key: str
    status: str = "queued"  # queued | running | completed | failed
    stage: str = "queued"
    stage_label: str = "排队等待 AI 推理…"
    progress: int = 0
    created_at: float = field(default_factory=time.perf_counter)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    wall_created: float = field(default_factory=time.time)
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    retryable: bool = True
    owner_user_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        end_ref = self.finished_at if self.finished_at is not None else time.perf_counter()
        elapsed_ms = round(max(0.0, (end_ref - self.created_at) * 1000.0), 1)
        return {
            "jobId": self.job_id,
            "kind": self.kind,
            "status": self.status,
            "stage": self.stage,
            "stageLabel": self.stage_label,
            "progress": self.progress,
            "elapsedMs": elapsed_ms,
            "result": self.result,
            "error": self.error,
            "retryable": self.retryable,
        }


class JobManager:
    def __init__(self, max_workers: Optional[int] = None, max_jobs: int = 64, ttl_sec: float = 600.0) -> None:
        # Single worker by default on CPU pods prevents concurrent ONNX RAM spikes / OOM
        self._workers = max(1, max_workers or ceivi_env_int("JOB_WORKERS", 1))
        self._executor: Optional[ThreadPoolExecutor] = ThreadPoolExecutor(
            max_workers=self._workers, thread_name_prefix="ceivi-job"
        )
        self._lock = threading.Lock()
        self._jobs: Dict[str, JobRecord] = {}
        self._active_by_key: Dict[str, str] = {}
        self._max_jobs = max_jobs
        self._ttl_sec = ttl_sec

    def _get_executor(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._executor is None or getattr(self._executor, "_shutdown", False):
                self._executor = ThreadPoolExecutor(
                    max_workers=self._workers, thread_name_prefix="ceivi-job"
                )
            return self._executor

    def active_count(self) -> int:
        with self._lock:
            return sum(1 for j in self._jobs.values() if j.status in ("queued", "running"))

    def get(self, job_id: str, *, owner_user_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        self._prune()
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return None
            if owner_user_id is not None and rec.owner_user_id != owner_user_id:
                return None
            return rec.to_dict()

    def get_active_by_key(self, dedupe_key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            existing_id = self._active_by_key.get(dedupe_key)
            if existing_id and existing_id in self._jobs:
                existing = self._jobs[existing_id]
                if existing.status in ("queued", "running"):
                    return existing.to_dict()
        return None

    def submit_completed(
        self,
        kind: str,
        dedupe_key: str,
        result: Dict[str, Any],
        *,
        owner_user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return an immediately completed job record for instant cache hits."""
        now = time.perf_counter()
        rec = JobRecord(
            job_id=f"job_{uuid.uuid4().hex[:12]}",
            kind=kind,
            dedupe_key=dedupe_key,
            status="completed",
            stage="completed",
            stage_label="命中缓存 · 秒级就绪",
            progress=100,
            created_at=now,
            started_at=now,
            finished_at=now,
            result=result,
            error=None,
            retryable=True,
            owner_user_id=owner_user_id,
        )
        with self._lock:
            self._jobs[rec.job_id] = rec
        self._prune()
        return rec.to_dict()

    def submit(
        self,
        kind: str,
        dedupe_key: str,
        fn: Callable[[ProgressCallback], Dict[str, Any]],
        *,
        reserved_bytes: int = 0,
        owner_user_id: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], bool]:
        """Submit a background job with atomic deduplication & hard active+queued admission cap.

        Returns `(job_dict, is_new)`:
        - If an active/queued job with the same `dedupe_key` already exists, returns `(existing, False)`
          WITHOUT counting against the queue cap (and caller/runner releases any duplicate bytes).
        - If active + queued jobs >= `admission_controller.max_queued_jobs`, raises
          `AdmissionRejected(429, code="job_queue_saturated")` so caller frees its byte reservation.
        - On new admission, takes ownership of `reserved_bytes` and releases them deterministically
          when the job completes or fails.
        """
        self._prune()
        with self._lock:
            existing_id = self._active_by_key.get(dedupe_key)
            if existing_id and existing_id in self._jobs:
                existing = self._jobs[existing_id]
                if existing.status in ("queued", "running"):
                    return existing.to_dict(), False

            active_queued = sum(1 for j in self._jobs.values() if j.status in ("queued", "running"))
            max_queued = admission_controller.max_queued_jobs
            if active_queued >= max_queued:
                raise AdmissionRejected(
                    status_code=429,
                    code="job_queue_saturated",
                    detail=(
                        f"AI job queue saturated ({active_queued}/{max_queued} active/queued jobs); "
                        "please retry shortly."
                    ),
                    retry_after_sec=5,
                )

            job_id = f"job_{uuid.uuid4().hex[:12]}"
            rec = JobRecord(
                job_id=job_id,
                kind=kind,
                dedupe_key=dedupe_key,
                owner_user_id=owner_user_id,
            )
            self._jobs[job_id] = rec
            self._active_by_key[dedupe_key] = job_id

        def _update_progress(stage: str, stage_label: str, progress: int) -> None:
            with self._lock:
                r = self._jobs.get(job_id)
                if r is not None and r.status in ("queued", "running"):
                    r.status = "running"
                    r.stage = stage
                    r.stage_label = stage_label
                    r.progress = max(0, min(99, int(progress)))

        def _runner() -> None:
            try:
                with admission_controller.heavy_slot(wait=True):
                    with self._lock:
                        r = self._jobs.get(job_id)
                        if r is None:
                            return
                        r.status = "running"
                        r.started_at = time.perf_counter()
                        r.stage = "starting"
                        r.stage_label = "启动 AI 神经视觉引擎…"
                        r.progress = 8
                    res = fn(_update_progress)
                with self._lock:
                    r = self._jobs.get(job_id)
                    if r is not None:
                        r.status = "completed"
                        r.stage = "completed"
                        r.stage_label = "AI 分析完成"
                        r.progress = 100
                        r.result = res
                        r.error = None
                        r.finished_at = time.perf_counter()
                    if self._active_by_key.get(dedupe_key) == job_id:
                        self._active_by_key.pop(dedupe_key, None)
            except Exception as exc:
                logger.exception("Background job %s (%s) failed: %s", job_id, kind, exc)
                with self._lock:
                    r = self._jobs.get(job_id)
                    if r is not None:
                        r.status = "failed"
                        r.stage = "failed"
                        r.stage_label = "AI 分析失败，可重试"
                        r.error = str(exc) or "Internal inference error"
                        r.retryable = True
                        r.finished_at = time.perf_counter()
                    if self._active_by_key.get(dedupe_key) == job_id:
                        self._active_by_key.pop(dedupe_key, None)
            finally:
                if reserved_bytes > 0:
                    admission_controller.release_bytes(reserved_bytes)

        try:
            self._get_executor().submit(_runner)
        except Exception:
            with self._lock:
                self._jobs.pop(job_id, None)
                if self._active_by_key.get(dedupe_key) == job_id:
                    self._active_by_key.pop(dedupe_key, None)
            raise
        return rec.to_dict(), True

    def _prune(self) -> None:
        now_wall = time.time()
        with self._lock:
            expired = [
                jid
                for jid, rec in self._jobs.items()
                if rec.status in ("completed", "failed") and (now_wall - rec.wall_created) > self._ttl_sec
            ]
            for jid in expired:
                self._jobs.pop(jid, None)
            if len(self._jobs) > self._max_jobs:
                done_ids = sorted(
                    (rec.wall_created, jid)
                    for jid, rec in self._jobs.items()
                    if rec.status in ("completed", "failed")
                )
                for _, jid in done_ids[: max(0, len(self._jobs) - self._max_jobs)]:
                    self._jobs.pop(jid, None)

    def shutdown(self) -> None:
        with self._lock:
            ex = self._executor
            self._executor = None
        if ex is not None:
            ex.shutdown(wait=False, cancel_futures=True)


job_manager = JobManager()
