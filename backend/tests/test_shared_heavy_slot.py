import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import job_queue
from app.admission import AdmissionController, AdmissionRejected


def test_async_job_waits_for_the_synchronous_inference_slot(monkeypatch):
    controller = AdmissionController()
    controller.configure(max_concurrent_heavy=1)
    monkeypatch.setattr(job_queue, "admission_controller", controller)
    worker = job_queue.JobManager(max_workers=1)
    started = threading.Event()
    finish = threading.Event()

    def infer(_progress):
        started.set()
        assert finish.wait(3)
        return {}

    try:
        with controller.heavy_slot():
            job_id = worker.submit("portrait", "image", infer)[0]["jobId"]
            assert not started.wait(0.2)
            assert worker.get(job_id)["status"] == "queued"
        assert started.wait(3)
        with pytest.raises(AdmissionRejected) as rejected:
            with controller.heavy_slot():
                pytest.fail("sync inference overlapped the async job")
        assert rejected.value.status_code == 503
        finish.set()
        deadline = time.monotonic() + 3
        while worker.get(job_id)["status"] != "completed":
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert controller.stats()["activeHeavy"] == 0
    finally:
        finish.set()
        worker.shutdown()
