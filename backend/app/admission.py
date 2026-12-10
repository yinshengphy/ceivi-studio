"""Hard admission control for active/queued jobs, heavy sync concurrency, and aggregate upload RAM.

Protects CPU-only K3s pods (4 GiB memory limit) against concurrent burst exhaustion across
both async job submissions and legacy synchronous heavy endpoints, returning explicit
recoverable 429/503/413 JSON responses with `Retry-After` while leaving `/api/health`
and `/api/jobs/{id}` completely unblocked.
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from typing import Dict, Iterator, Optional

from fastapi import HTTPException, UploadFile

_READ_CHUNK_BYTES = 256 * 1024  # 256 KiB incremental chunks


class AdmissionRejected(HTTPException):
    def __init__(
        self,
        status_code: int,
        code: str,
        detail: str,
        retry_after_sec: int = 5,
    ) -> None:
        self.code = code
        self.message = detail
        self.retryable = status_code in (429, 503)
        self.retry_after_sec = retry_after_sec if self.retryable else 0
        headers = {"Retry-After": str(self.retry_after_sec)} if self.retryable else None
        super().__init__(
            status_code=status_code,
            detail=detail,
            headers=headers,
        )


class ByteReservation:
    """RAII-style reservation of aggregate in-flight upload/payload memory."""

    def __init__(self, controller: "AdmissionController") -> None:
        self._controller = controller
        self._reserved = 0
        self._released = False

    @property
    def reserved_bytes(self) -> int:
        return self._reserved

    def add(self, n: int) -> None:
        if n <= 0:
            return
        self._controller._reserve_bytes(n)
        self._reserved += n

    def transfer_out(self) -> int:
        """Transfer ownership of reserved bytes (e.g. from HTTP handler to background job)."""
        amt = self._reserved
        self._reserved = 0
        self._released = True
        return amt

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        if self._reserved > 0:
            self._controller.release_bytes(self._reserved)
            self._reserved = 0

    def __enter__(self) -> "ByteReservation":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.release()


class AdmissionController:
    def __init__(self) -> None:
        from core.env import ceivi_env_int

        self._lock = threading.Lock()
        self._slots = threading.Condition(self._lock)
        self.max_concurrent_heavy = ceivi_env_int("MAX_CONCURRENT_HEAVY", 2)
        self.max_queued_jobs = ceivi_env_int("MAX_QUEUED_JOBS", 4)
        self.max_upload_bytes = ceivi_env_int("MAX_UPLOAD_BYTES", 32 * 1024 * 1024)
        self.max_inflight_upload_bytes = ceivi_env_int("MAX_INFLIGHT_UPLOAD_BYTES", 64 * 1024 * 1024)
        self._active_heavy = 0
        self._inflight_upload_bytes = 0

    def configure(
        self,
        *,
        max_concurrent_heavy: Optional[int] = None,
        max_queued_jobs: Optional[int] = None,
        max_upload_bytes: Optional[int] = None,
        max_inflight_upload_bytes: Optional[int] = None,
    ) -> None:
        with self._lock:
            if max_concurrent_heavy is not None:
                self.max_concurrent_heavy = max(1, int(max_concurrent_heavy))
                self._slots.notify_all()
            if max_queued_jobs is not None:
                self.max_queued_jobs = max(1, int(max_queued_jobs))
            if max_upload_bytes is not None:
                self.max_upload_bytes = max(1024, int(max_upload_bytes))
            if max_inflight_upload_bytes is not None:
                self.max_inflight_upload_bytes = max(1024, int(max_inflight_upload_bytes))

    def _reserve_bytes(self, n: int) -> None:
        with self._lock:
            if self._inflight_upload_bytes + n > self.max_inflight_upload_bytes:
                raise AdmissionRejected(
                    status_code=429,
                    code="upload_memory_saturated",
                    detail=(
                        f"Upload memory budget saturated ({self._inflight_upload_bytes}/{self.max_inflight_upload_bytes} bytes in flight); "
                        "please retry shortly."
                    ),
                    retry_after_sec=5,
                )
            self._inflight_upload_bytes += n

    def release_bytes(self, n: int) -> None:
        if n <= 0:
            return
        with self._lock:
            self._inflight_upload_bytes = max(0, self._inflight_upload_bytes - n)

    def acquire_heavy_slot(self, *, wait: bool = False, timeout: Optional[float] = None) -> None:
        with self._slots:
            if wait:
                ok = self._slots.wait_for(
                    lambda: self._active_heavy < self.max_concurrent_heavy,
                    timeout=timeout,
                )
                if not ok:
                    raise AdmissionRejected(
                        status_code=503,
                        code="heavy_concurrency_saturated",
                        detail=(
                            f"Server busy ({self._active_heavy}/{self.max_concurrent_heavy} heavy tasks running); "
                            "please retry shortly."
                        ),
                        retry_after_sec=5,
                    )
            elif self._active_heavy >= self.max_concurrent_heavy:
                raise AdmissionRejected(
                    status_code=503,
                    code="heavy_concurrency_saturated",
                    detail=(
                        f"Server busy ({self._active_heavy}/{self.max_concurrent_heavy} heavy tasks running); "
                        "please retry shortly."
                    ),
                    retry_after_sec=5,
                )
            self._active_heavy += 1

    def release_heavy_slot(self) -> None:
        with self._slots:
            self._active_heavy = max(0, self._active_heavy - 1)
            self._slots.notify()

    @contextmanager
    def heavy_slot(self, *, wait: bool = False, timeout: Optional[float] = None) -> Iterator[None]:
        self.acquire_heavy_slot(wait=wait, timeout=timeout)
        try:
            yield
        finally:
            self.release_heavy_slot()

    def byte_reservation(self) -> ByteReservation:
        return ByteReservation(self)

    def read_bounded_upload(
        self,
        upload: UploadFile,
        reservation: ByteReservation,
        *,
        max_single_bytes: Optional[int] = None,
    ) -> bytes:
        """Stream-read an UploadFile while enforcing per-file & aggregate in-flight RAM caps."""
        limit = max_single_bytes if max_single_bytes is not None else self.max_upload_bytes
        chunks = []
        total = 0
        fh = upload.file
        while True:
            chunk = fh.read(_READ_CHUNK_BYTES)
            if not chunk:
                break
            n = len(chunk)
            total += n
            if total > limit:
                raise AdmissionRejected(
                    status_code=413,
                    code="upload_too_large",
                    detail=f"Uploaded file exceeds maximum allowed size ({limit} bytes).",
                    retry_after_sec=0,
                )
            reservation.add(n)
            chunks.append(chunk)
        return b"".join(chunks)

    def stats(self, active_queued_jobs: int = 0) -> Dict[str, int]:
        with self._lock:
            return {
                "activeHeavy": self._active_heavy,
                "maxConcurrentHeavy": self.max_concurrent_heavy,
                "activeQueuedJobs": active_queued_jobs,
                "maxQueuedJobs": self.max_queued_jobs,
                "inflightUploadBytes": self._inflight_upload_bytes,
                "maxInflightUploadBytes": self.max_inflight_upload_bytes,
                "maxUploadBytes": self.max_upload_bytes,
            }


admission_controller = AdmissionController()
