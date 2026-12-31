"""Tests for /api/download endpoint."""

import os

os.environ.setdefault("DEV_MOCK", "1")
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app import storage
from app.main import app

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

    monkeypatch.setattr(storage, "get", slow_get)

    start = time.perf_counter()
    resp = client.get("/api/download/00000000-0000-0000-0000-000000000000")
    elapsed = time.perf_counter() - start

    assert elapsed < 1.0
    assert resp.status_code == 504
    assert resp.json()["detail"] == "storage read timed out"


def test_build_and_download_roundtrip():
    """After building NaCl, downloading the job should return the POSCAR."""
    intent = {
        "source": {"kind": "formula", "value": "NaCl"},
        "cell": "conventional",
        "confidence": 1.0,
    }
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

    intent = {
        "source": {"kind": "formula", "value": "NaCl"},
        "cell": "conventional",
        "confidence": 1.0,
    }
    r = client.post("/api/build", json={"intent": intent})
    assert r.status_code == 200
    data = r.json()
    warnings = data.get("warnings", [])
    assert any("Failed to persist" in w for w in warnings)


def test_download_invalid_job_id_rejected():
    """Short job_id should be rejected with 422 (path validation)."""
    resp = client.get("/api/download/short")
    assert resp.status_code == 422


@pytest.fixture()
def disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "private"
    monkeypatch.setenv("POSCAR_DIR", str(directory))
    monkeypatch.setattr(storage, "DEV_MOCK", False)
    monkeypatch.setattr(storage, "_s3", None)
    monkeypatch.setattr(storage, "_memory", {})
    return directory


def test_private_copy_survives_another_worker(
    disk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    body = {"intent": {"source": {"kind": "formula", "value": "NaCl"}}}
    response = client.post("/api/build", json=body)
    assert response.is_success, response.text
    data = response.json()
    job = data["job_id"]
    assert any(
        "S3 backup unavailable" in w and "temporary" in w for w in data["warnings"]
    )
    for folder in (disk, disk / job):
        assert folder.stat().st_mode & 0o777 == 0o700
    assert {p.name for p in (disk / job).iterdir()} == {"POSCAR", "meta.json"}
    for path in (disk / job).iterdir():
        assert path.stat().st_mode & 0o777 == 0o600
    # A new worker has an empty in-process cache. Neither file should need S3.
    storage._memory.clear()
    service = Mock()
    monkeypatch.setattr(storage, "_s3", service)
    result = client.get(f"/api/download/{job}")
    assert result.status_code == 200 and result.text == data["poscar"]
    assert data["formula"] in result.headers["content-disposition"]
    service.get_object.assert_not_called()


def test_hanging_backup_cannot_block_local_reads(
    disk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = uuid.uuid4().hex
    started, release = threading.Event(), threading.Event()

    def stalled(**kwargs: object) -> None:
        started.set()
        release.wait(3)

    service = Mock()
    service.put_object.side_effect = stalled
    monkeypatch.setattr(storage, "_s3", service)
    monkeypatch.setattr(storage, "_BACKUP_BUDGET_S", 0.2)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(
            storage.put_build, job, b"structure", b'{"formula":"Si"}'
        )
        try:
            assert started.wait(1)
            assert (disk / job / "POSCAR").read_bytes() == b"structure"
            assert storage.get(f"poscars/{job}/meta.json") == b'{"formula":"Si"}'
            assert client.get(f"/api/download/{job}").content == b"structure"
            warning = pending.result(timeout=1)
            assert warning and "not confirmed" in warning and "temporary" in warning
        finally:
            release.set()
    service.put_object.assert_called_once()
    service.get_object.assert_not_called()


def test_successful_remote_backup_and_local_delete(
    disk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = uuid.uuid4().hex
    service = Mock()
    monkeypatch.setattr(storage, "_s3", service)
    monkeypatch.setenv("S3_PREFIX", "test")
    assert storage.put_build(job, b"content", b"{}") is None
    assert [
        (c.kwargs["Key"], c.kwargs["Body"]) for c in service.put_object.call_args_list
    ] == [
        (f"test/poscars/{job}/POSCAR", b"content"),
        (f"test/poscars/{job}/meta.json", b"{}"),
    ]
    key = f"poscars/{job}/POSCAR"
    storage.delete(key)
    assert not (disk / job / "POSCAR").exists()
    assert storage.get_local(key) is None


def test_only_optional_remote_metadata_fails(
    disk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = uuid.uuid4().hex
    service = Mock()
    service.put_object.side_effect = [{}, OSError("hidden diagnostic")]
    monkeypatch.setattr(storage, "_s3", service)
    notice = storage.put_build(job, b"content", b"{}")
    assert (
        notice and "S3 saved the POSCAR" in notice and "hidden diagnostic" not in notice
    )
    assert (disk / job / "meta.json").read_bytes() == b"{}"


def test_remote_hit_never_fetches_optional_metadata(
    disk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = uuid.uuid4().hex
    service = Mock()
    service.get_object.side_effect = [{"Body": BytesIO(b"content")}, TimeoutError()]
    monkeypatch.setattr(storage, "_s3", service)
    response = client.get(f"/api/download/{job}")
    assert response.status_code == 200 and response.content == b"content"
    assert "POSCAR_structure_" in response.headers["content-disposition"]
    service.get_object.assert_called_once()
    assert client.get(f"/api/download/{uuid.uuid4().hex}").status_code == 504


def test_untrusted_tmp_directory_uses_memory_before_remote(
    disk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    outside = disk.parent / "outside"
    outside.mkdir(mode=0o700)
    disk.symlink_to(outside, target_is_directory=True)
    service = Mock()
    service.put_object.side_effect = OSError()
    monkeypatch.setattr(storage, "_s3", service)
    job = uuid.uuid4().hex
    notice = storage.put_build(job, b"local", b"{}")
    assert notice and "worker's memory" in notice
    assert not list(outside.iterdir())
    assert storage.get(f"poscars/{job}/POSCAR") == b"local"
    assert client.get(f"/api/download/{job}").content == b"local"
    service.get_object.assert_not_called()


def test_invalid_keys_and_mock_do_not_touch_disk(
    disk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for bad in ("../escape", "not-an-id", "a/b", "x" * 32):
        with pytest.raises(ValueError):
            storage.put_build(bad, b"secret", b"{}")
    storage.put("cache/mp/foo.json", b"{}")
    storage.put(f"poscars/{uuid.uuid4().hex}/other", b"cache")
    assert not disk.exists()
    monkeypatch.setattr(storage, "DEV_MOCK", True)
    assert storage.put_build(uuid.uuid4().hex, b"mock", b"{}") is None
    assert not disk.exists()


def test_interrupted_disk_write_leaves_no_partial_file(
    disk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = uuid.uuid4().hex
    monkeypatch.setattr(storage.os, "replace", Mock(side_effect=OSError()))
    warning = storage.put_build(job, b"local", b"{}")
    assert warning and "memory" in warning
    assert list((disk / job).iterdir()) == []
    assert storage.get_local(f"poscars/{job}/POSCAR") == b"local"


@pytest.mark.parametrize("with_backup", [True, False])
def test_stalled_volume_reads_try_s3_once(
    disk: Path, monkeypatch: pytest.MonkeyPatch, with_backup: bool
) -> None:
    job = uuid.uuid4().hex
    key = f"poscars/{job}/POSCAR"
    release = threading.Event()

    def stalled(_: str) -> None:
        release.wait(3)

    read = Mock(side_effect=stalled)
    monkeypatch.setattr(storage, "_read_disk", read)
    monkeypatch.setattr(storage, "_LOCAL_BUDGET_S", 0.05)
    service = Mock()
    if with_backup:
        service.get_object.return_value = {"Body": BytesIO(b"backup")}
        monkeypatch.setattr(storage, "_s3", service)
    try:
        started = time.monotonic()
        result = client.get(f"/api/download/{job}")
        assert time.monotonic() - started < 1
        read.assert_called_once_with(key)
        if with_backup:
            assert result.status_code == 200 and result.content == b"backup"
            assert "POSCAR_structure_" in result.headers["content-disposition"]
            service.get_object.assert_called_once()
        else:
            assert result.status_code == 504
            assert result.json()["detail"] == "storage read timed out"
    finally:
        release.set()


def test_volume_timeout_on_optional_metadata_preserves_local_download(
    disk: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = uuid.uuid4().hex
    service = Mock()
    monkeypatch.setattr(storage, "_s3", service)
    read = Mock(side_effect=[b"structure", TimeoutError()])
    monkeypatch.setattr(storage, "_read_disk", read)
    result = client.get(f"/api/download/{job}")
    assert result.status_code == 200 and result.content == b"structure"
    assert "POSCAR_structure_" in result.headers["content-disposition"]
    service.get_object.assert_not_called()


@pytest.mark.parametrize("with_backup", [True, False])
def test_stalled_volume_writes_keep_memory_copy_and_attempt_backup(
    disk: Path, monkeypatch: pytest.MonkeyPatch, with_backup: bool
) -> None:
    job = uuid.uuid4().hex
    release = threading.Event()
    entered = threading.Event()

    def stalled(_: int) -> None:
        entered.set()
        release.wait(3)

    monkeypatch.setattr(storage.os, "fsync", stalled)
    monkeypatch.setattr(storage, "_LOCAL_BUDGET_S", 0.05)
    service = Mock()
    if with_backup:
        monkeypatch.setattr(storage, "_s3", service)
    try:
        started = time.monotonic()
        warning = storage.put_build(job, b"structure", b'{"formula":"Si"}')
        assert entered.is_set()
        assert warning and "disk" in warning.lower()
        if with_backup:
            assert "S3 saved the POSCAR" in warning
            assert [c.kwargs["Body"] for c in service.put_object.call_args_list] == [
                b"structure",
                b'{"formula":"Si"}',
            ]
        else:
            assert "S3 backup unavailable" in warning and "memory" in warning
        read = Mock()
        monkeypatch.setattr(storage, "_read_disk", read)
        result = client.get(f"/api/download/{job}")
        assert time.monotonic() - started < 1
        assert result.status_code == 200 and result.content == b"structure"
        assert "POSCAR_Si_" in result.headers["content-disposition"]
        read.assert_not_called()
        service.get_object.assert_not_called()
    finally:
        release.set()
