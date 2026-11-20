"""Tests for /api/download endpoint."""
import os
os.environ.setdefault("DEV_MOCK", "1")
import time

import pytest
from fastapi.testclient import TestClient

from app.main import app, _DOWNLOAD_TIMEOUT_S
from app import storage

client = TestClient(app)


def test_download_unknown_id_returns_404():
    """Downloading an unknown job_id should return 404."""
    resp = client.get("/api/download/00000000-0000-0000-0000-000000000000")
    assert resp.status_code == 404


def test_download_does_not_hang_on_slow_storage(monkeypatch):
    """Download should timeout quickly even if storage is slow."""
    monkeypatch.setattr("app.main._DOWNLOAD_TIMEOUT_S", 0.2)

    def slow_get(*args, **kwargs):
        time.sleep(5)
        return None

    monkeypatch.setattr(storage, "get", slow_get)

    start = time.perf_counter()
    resp = client.get("/api/download/00000000-0000-0000-0000-000000000000")
    elapsed = time.perf_counter() - start

    assert elapsed < 1.0
    assert resp.status_code == 504
    assert resp.json()["detail"] == "storage read timed out"


def test_build_and_download_roundtrip():
    """After building NaCl, downloading the job should return the POSCAR."""
    intent = {"source": {"kind": "formula", "value": "NaCl"}, "cell": "conventional", "confidence": 1.0}
    r = client.post("/api/build", json={"intent": intent})
    assert r.status_code == 200
    data = r.json()
    job_id = data["job_id"]
    poscar = data["poscar"]
    formula = data["formula"]
    dl = client.get(f"/api/download/{job_id}")
    assert dl.status_code == 200
    assert dl.text == poscar
    cd = dl.headers.get("content-disposition", "")
    assert job_id in cd
    assert formula in cd
    assert cd.startswith('attachment; filename="') and cd.endswith('"')


def test_download_storage_exception_returns_404(monkeypatch):
    """Storage.get raising RuntimeError should lead to 404."""
    def failing_get(*args, **kwargs):
        raise RuntimeError("Simulated storage error")

    monkeypatch.setattr(storage, "get", failing_get)

    resp = client.get("/api/download/00000000-0000-0000-0000-000000000000")
    assert resp.status_code == 404


def test_storage_get_times_out_raises_storage_timeout(monkeypatch):
    """Storage.get should raise StorageTimeout when S3 get_object sleeps too long."""
    monkeypatch.setattr(storage, "_STORAGE_TIMEOUT_S", 0.2)

    original_s3 = storage._s3

    class FakeS3:
        def get_object(self, *args, **kwargs):
            time.sleep(5)
            return {"Body": type("obj", (object,), {"read": lambda: b"fake"})()}

    try:
        storage._s3 = FakeS3()

        start = time.perf_counter()
        with pytest.raises(storage.StorageTimeout):
            storage.get("poscars/x/POSCAR")
        elapsed = time.perf_counter() - start

        assert elapsed < 1.0
    finally:
        storage._s3 = original_s3


def test_download_storage_timeout_returns_504(monkeypatch):
    """Storage.get raising StorageTimeout should lead to 504."""
    def failing_get(*args, **kwargs):
        raise storage.StorageTimeout("simulated timeout")

    monkeypatch.setattr(storage, "get", failing_get)

    resp = client.get("/api/download/00000000-0000-0000-0000-000000000000")
    assert resp.status_code == 504
    assert resp.json()["detail"] == "storage read timed out"


def test_download_missing_key_returns_404(monkeypatch):
    """Storage.get returning None should lead to 404."""
    def missing_get(*args, **kwargs):
        return None

    monkeypatch.setattr(storage, "get", missing_get)

    resp = client.get("/api/download/00000000-0000-0000-0000-000000000000")
    assert resp.status_code == 404


def test_put_failure_surfaced_in_warnings(monkeypatch):
    """Storage.put returning False should add warning to build result."""
    def failing_put(*args, **kwargs):
        return False

    monkeypatch.setattr(storage, "put", failing_put)

    intent = {"source": {"kind": "formula", "value": "NaCl"}, "cell": "conventional", "confidence": 1.0}
    r = client.post("/api/build", json={"intent": intent})
    assert r.status_code == 200
    data = r.json()
    warnings = data.get("warnings", [])
    assert any("Failed to persist" in w for w in warnings)


def test_download_invalid_job_id_rejected():
    """Short job_id should be rejected with 422 (path validation)."""
    resp = client.get("/api/download/short")
    assert resp.status_code == 422
