"""Multi-account auth, admin RBAC, strict tenant isolation, and persistent task queue tests."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import accounts_repo  # noqa: E402
from app import main as main_mod  # noqa: E402
from app.auth import login_rate_limiter  # noqa: E402
from app.cache_store import cache_store  # noqa: E402
from app.storage_fs import tenant_storage  # noqa: E402
from app.task_worker import task_worker  # noqa: E402
from core.db import db  # noqa: E402


def _make_jpeg_bytes(w: int = 120, h: int = 100, color: tuple[int, int, int] = (180, 140, 120)) -> bytes:
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:, :] = color
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@pytest.fixture()
def account_env(monkeypatch, tmp_path):
    """Configure isolated SQLite DB + temp data/cache dirs + account auth mode."""
    db_file = tmp_path / "ceivi_test.sqlite3"
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("CEIVI_AUTH_MODE", "account")
    monkeypatch.setenv("CEIVI_DATABASE_URL", f"sqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("CEIVI_SESSION_SECRET", "unit-test-session-secret-0123456789abcdef")
    monkeypatch.setenv("CEIVI_ADMIN_INIT_PASSWORD", "AdminPass123!")

    monkeypatch.setattr(tenant_storage, "root_dir", data_dir)
    monkeypatch.setattr(cache_store, "cache_dir", cache_dir)
    cache_store._memory.clear()
    login_rate_limiter._failures.clear()

    db.configure(f"sqlite:///{db_file.as_posix()}")
    accounts_repo.ensure_bootstrap_admin()

    # Stub heavy ML pipeline stages for deterministic fast task worker execution
    from app.algorithms.retouchnet_pro import RetouchNetProResult

    def fake_pm_full(rgb):
        h, w = rgb.shape[:2]
        z = np.zeros((h, w), np.float32)
        ones = np.ones((h, w), np.float32)
        return {
            "hair": z,
            "person": ones,
            "alpha": ones,
            "bg": z,
            "clothes": z,
            "faceSkin": ones,
            "faceSkinRaw": ones,
            "bodySkin": z,
            "neck": z,
            "eyes": z,
            "eyebrows": z,
            "lips": z,
            "teeth": z,
            "glasses": z,
            "glassesFrame": z,
            "glassesLens": z,
            "ears": z,
            "zones": np.stack([ones, z, z], axis=0),
        }

    def fake_masks(rgb, faces, pm_seg):
        h, w = rgb.shape[:2]
        ones = np.ones((h, w), np.float32)
        zeros = np.zeros((h, w), np.float32)
        return {
            "person": ones,
            "skin": ones,
            "faceSkin": ones,
            "bodySkin": zeros,
            "hair": zeros,
            "clothes": zeros,
            "background": zeros,
            "eyes": zeros,
            "eyebrows": zeros,
            "lips": zeros,
            "teeth": zeros,
            "undereye": zeros,
            "nasolabial": zeros,
            "forehead": zeros,
            "neck": zeros,
        }

    monkeypatch.setattr(main_mod, "run_parsematte_full", fake_pm_full)
    monkeypatch.setattr(main_mod, "refine_parsematte_small_faces", lambda rgb, seg, faces: seg)
    monkeypatch.setattr(main_mod, "detect_faces", lambda rgb, hair_mask=None, **kwargs: [])
    monkeypatch.setattr(main_mod, "build_semantic_masks_parsematte", fake_masks)
    monkeypatch.setattr(
        main_mod,
        "run_retouchnet_pro",
        lambda rgb, masks, faces, **kwargs: RetouchNetProResult(
            neutral_gray_u8=np.full_like(rgb, 128),
            blemish_rgb_u8=rgb.copy(),
            wrinkle_rgb_u8=rgb.copy(),
            imperfection_mask=np.zeros(rgb.shape[:2], dtype=np.float32),
            faces_processed=0,
        ),
    )

    task_worker._analyzer = main_mod._analyze_persisted_task

    try:
        yield {"data_dir": data_dir, "cache_dir": cache_dir}
    finally:
        task_worker.stop()
        db.close()
        login_rate_limiter._failures.clear()


def _login(client: TestClient, username: str, password: str) -> dict:
    resp = client.post("/api/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200, resp.text
    return resp.json()


def test_account_auth_health_and_admin_rbac(account_env):
    anon = TestClient(main_mod.app)

    # Unauthenticated health exposes safe probe fields only (no cacheStats/open_source_models)
    h = anon.get("/api/health")
    assert h.status_code == 200
    hdata = h.json()
    assert hdata["authMode"] == "account"
    assert hdata["authConfigured"] is True
    assert hdata["dbReady"] is True
    assert "cacheStats" not in hdata
    assert "open_source_models" not in hdata

    # Protected APIs reject unauthenticated callers
    assert anon.get("/api/auth/me").status_code == 401
    assert anon.get("/api/projects").status_code == 401
    assert anon.get("/api/admin/users").status_code == 401

    # Admin logs in
    admin_client = TestClient(main_mod.app)
    login_data = _login(admin_client, "admin", "AdminPass123!")
    assert login_data["user"]["username"] == "admin"
    assert login_data["user"]["role"] == "admin"

    me = admin_client.get("/api/auth/me")
    assert me.status_code == 200
    assert me.json()["user"]["username"] == "admin"

    # Admin creates alice and bob
    r_alice = admin_client.post(
        "/api/admin/users",
        json={"username": "alice", "password": "AlicePassword1", "displayName": "Alice", "role": "user"},
    )
    assert r_alice.status_code == 201, r_alice.text
    alice_id = r_alice.json()["user"]["id"]

    # Case-insensitive duplicate rejected
    dup = admin_client.post(
        "/api/admin/users",
        json={"username": "Alice", "password": "AlicePassword2", "displayName": "Dup"},
    )
    assert dup.status_code == 409

    # Admin cannot delete self or disable self
    admin_id = login_data["user"]["id"]
    assert admin_client.delete(f"/api/admin/users/{admin_id}").status_code == 400
    assert admin_client.patch(f"/api/admin/users/{admin_id}", json={"isActive": False}).status_code == 400

    # Normal user alice cannot access /api/admin/*
    alice_client = TestClient(main_mod.app)
    _login(alice_client, "alice", "AlicePassword1")
    assert alice_client.get("/api/admin/users").status_code == 403
    assert alice_client.post(
        "/api/admin/users",
        json={"username": "hacker", "password": "Password123"},
    ).status_code == 403
    assert alice_client.delete(f"/api/admin/users/{admin_id}").status_code == 403

    # Admin resets alice password -> alice's existing session immediately invalidated!
    reset = admin_client.put(
        f"/api/admin/users/{alice_id}/password",
        json={"newPassword": "NewAlicePass99"},
    )
    assert reset.status_code == 200
    assert alice_client.get("/api/auth/me").status_code == 401
    assert alice_client.post("/api/auth/login", json={"username": "alice", "password": "AlicePassword1"}).status_code == 401
    _login(alice_client, "alice", "NewAlicePass99")
    assert alice_client.get("/api/auth/me").status_code == 200

    # Alice changes own password -> keeps current session, revokes second device session
    alice_device2 = TestClient(main_mod.app)
    _login(alice_device2, "alice", "NewAlicePass99")
    ch = alice_client.put(
        "/api/auth/password",
        json={"currentPassword": "NewAlicePass99", "newPassword": "SelfChanged88!"},
    )
    assert ch.status_code == 200
    assert alice_client.get("/api/auth/me").status_code == 200
    assert alice_device2.get("/api/auth/me").status_code == 401


def test_strict_tenant_isolation_multi_task_queue_and_cascade_delete(account_env):
    admin_client = TestClient(main_mod.app)
    _login(admin_client, "admin", "AdminPass123!")

    alice_id = admin_client.post(
        "/api/admin/users",
        json={"username": "alice", "password": "AlicePassword1", "displayName": "Alice"},
    ).json()["user"]["id"]
    admin_client.post(
        "/api/admin/users",
        json={"username": "bob", "password": "BobPassword1", "displayName": "Bob"},
    )

    alice = TestClient(main_mod.app)
    bob = TestClient(main_mod.app)
    _login(alice, "alice", "AlicePassword1")
    _login(bob, "bob", "BobPassword1")

    # Alice creates a project and batch-uploads 2 photos -> both immediately queued
    proj_resp = alice.post("/api/projects", json={"name": "婚纱精修", "description": "外景两张"})
    assert proj_resp.status_code == 201
    proj_id = proj_resp.json()["project"]["id"]

    img1 = _make_jpeg_bytes(140, 100, (200, 150, 130))
    img2 = _make_jpeg_bytes(100, 140, (130, 170, 210))
    upload_resp = alice.post(
        f"/api/projects/{proj_id}/tasks",
        files=[
            ("images", ("p1.jpg", img1, "image/jpeg")),
            ("images", ("p2.jpg", img2, "image/jpeg")),
        ],
    )
    assert upload_resp.status_code == 201, upload_resp.text
    tasks = upload_resp.json()["tasks"]
    assert len(tasks) == 2
    assert all(t["status"] == "queued" for t in tasks)
    t1_id, t2_id = tasks[0]["id"], tasks[1]["id"]

    # Process both queued tasks deterministically via the persistent worker
    assert task_worker.process_one_now() is True
    assert task_worker.process_one_now() is True
    assert task_worker.process_one_now() is False

    # Verify completed task details + persisted AI assets + files
    t1_detail = alice.get(f"/api/tasks/{t1_id}").json()["task"]
    assert t1_detail["status"] == "completed"
    assert t1_detail["progress"] == 100
    assert t1_detail["aiAssets"]["blemishDelta"].startswith(f"/api/tasks/{t1_id}/ai/")
    assert alice.get(t1_detail["thumbUrl"]).status_code == 200
    assert alice.get(t1_detail["proxyUrl"]).status_code == 200
    assert alice.get(t1_detail["originalUrl"]).status_code == 200
    assert alice.get(t1_detail["aiAssets"]["blemishDelta"]).status_code == 200

    # Alice saves edit recipe -> persists cleanly
    patch_resp = alice.patch(
        f"/api/tasks/{t1_id}",
        json={"name": "主婚纱精修.jpg", "recipe": {"color": {"exposure": 0.45}}},
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["task"]["recipe"]["color"]["exposure"] == 0.45

    # STRICT ISOLATION: Bob cannot see or touch ANY of Alice's projects, tasks, files, AI artifacts, or cache
    assert bob.get("/api/projects").json()["projects"] == []
    assert bob.get(f"/api/projects/{proj_id}").status_code == 404
    assert bob.patch(f"/api/projects/{proj_id}", json={"name": "hacked"}).status_code == 404
    assert bob.delete(f"/api/projects/{proj_id}").status_code == 404
    assert bob.get(f"/api/projects/{proj_id}/tasks").status_code == 404
    assert bob.get(f"/api/tasks/{t1_id}").status_code == 404
    assert bob.patch(f"/api/tasks/{t1_id}", json={"name": "hacked"}).status_code == 404
    assert bob.delete(f"/api/tasks/{t1_id}").status_code == 404
    assert bob.get(f"/api/tasks/{t1_id}/files/original").status_code == 404
    assert bob.get(t1_detail["aiAssets"]["blemishDelta"]).status_code == 404

    # Cache namespace isolation
    alice_ns = f"u_{alice_id}_testns"
    cache_store.save_rgb_jpg(alice_ns, "probe", np.full((16, 16, 3), 120, dtype=np.uint8))
    assert alice.get(f"/api/cache/{alice_ns}/probe.jpg").status_code == 200
    assert bob.get(f"/api/cache/{alice_ns}/probe.jpg").status_code == 403

    # Verify disk directory exists for Alice before delete
    alice_dir = account_env["data_dir"] / "users" / alice_id
    assert alice_dir.exists()
    assert (alice_dir / "projects" / proj_id / "tasks" / t1_id / "proxy.jpg").is_file()

    # Delete single task removes its disk folder
    assert alice.delete(f"/api/tasks/{t2_id}").status_code == 200
    assert not (alice_dir / "projects" / proj_id / "tasks" / t2_id).exists()

    # Admin deletes Alice -> cascades DB + deletes all disk files + revokes session
    del_resp = admin_client.delete(f"/api/admin/users/{alice_id}")
    assert del_resp.status_code == 200
    assert not alice_dir.exists()
    assert alice.get("/api/auth/me").status_code == 401
    assert accounts_repo.list_projects(alice_id) == []


def test_login_rate_limiting(account_env):
    client = TestClient(main_mod.app)
    for _ in range(10):
        r = client.post("/api/auth/login", json={"username": "admin", "password": "wrong-password"})
        assert r.status_code == 401
    limited = client.post("/api/auth/login", json={"username": "admin", "password": "AdminPass123!"})
    assert limited.status_code == 429
