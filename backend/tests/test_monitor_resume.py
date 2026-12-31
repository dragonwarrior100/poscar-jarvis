"""A persisted, accepted run can be watched again, never submitted twice."""

import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest
from filelock import FileLock

from app import gaudi, workflows

from .test_workflows import OPTIONS, RAW, UPLOAD, studio_zip

JOB = "01abcdef23456789"


class WorkerExit(BaseException):
    """Simulate process loss without running normal Exception handlers."""


@pytest.fixture
def accepted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(workflows, "ROOT", tmp_path)
    monkeypatch.setenv("DEV_MOCK", "1")
    monkeypatch.setattr(gaudi, "service", lambda: "http://studio.test")

    def accept(
        cases: dict, options: dict, notify: gaudi.Notify, stop: gaudi.Stop
    ) -> bytes:
        notify("Gaudi · starting", JOB)
        raise WorkerExit

    monkeypatch.setattr(gaudi, "run", accept)
    request = workflows.Request(**UPLOAD, **OPTIONS, seed=42, research=False)
    uid = workflows.start(request)["id"]
    # The single campaign executor has exited the first worker and released its lock.
    workflows.RUNS.submit(lambda: None).result(timeout=10)
    folder = tmp_path / uid
    assert workflows._load(folder / "status.json")["gaudi_id"] == JOB

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("Recovery must never plan, build, research or submit another run")

    monkeypatch.setattr(gaudi, "run", forbidden)
    monkeypatch.setattr(workflows.Campaign, "process", forbidden)
    monkeypatch.setattr(workflows.literature, "research", forbidden)
    return folder


def test_resume_once_across_concurrent_polls(
    accepted: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = threading.Event()
    finish = threading.Event()
    uid = accepted.name
    slots = threading.BoundedSemaphore(2)
    monkeypatch.setattr(workflows, "SLOTS", slots)

    def reconnect(
        job: str, notify: gaudi.Notify, stop: gaudi.Stop, *, total: int, target: float
    ) -> bytes:
        assert job == JOB and total == 1 and target == OPTIONS["fmax"]
        notify("Gaudi · reconnecting to Studio", None)
        started.set()
        assert finish.wait(timeout=10)
        return studio_zip()

    monitor = Mock(side_effect=reconnect)
    monkeypatch.setattr(gaudi, "resume", monitor)
    try:
        assert slots.acquire(blocking=False)
        assert slots.acquire(blocking=False)
        assert workflows.status(uid)["status"] == "running"
        monitor.assert_not_called()
        slots.release()
        slots.release()
        with ThreadPoolExecutor(max_workers=6) as pool:
            states = list(pool.map(workflows.status, [uid] * 12))
        assert all(state["status"] == "running" for state in states)
        assert started.wait(timeout=5)
        assert slots.acquire(blocking=False)
        assert not slots.acquire(blocking=False)
        slots.release()
        assert workflows.status(uid)["gaudi_id"] == JOB
    finally:
        finish.set()
        workflows.RUNS.submit(lambda: None).result(timeout=10)
    monitor.assert_called_once()
    assert slots.acquire(blocking=False)
    assert slots.acquire(blocking=False)
    slots.release()
    slots.release()
    with FileLock(accepted / "worker.lock", timeout=0):
        state = workflows.status(uid)
    assert state["status"] == "complete" and state["staged"] == 1
    assert state["seed"] == 42 and state["gaudi_id"] == JOB
    assert state["cases"][0]["profile"] == "small"
    with zipfile.ZipFile(accepted / "bundle.zip") as bundle:
        assert bundle.read("VASP/c0001/POSCAR").decode() == RAW


def test_reconnect_rejects_mismatched_zip_and_preserves_original(
    accepted: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = workflows._load(accepted / "request.json")
    workflows._save(accepted / "request.json", {**request, "research": True})
    monitor = Mock(return_value=studio_zip(original=RAW + "\n"))
    monkeypatch.setattr(gaudi, "resume", monitor)
    workflows.status(accepted.name)
    workflows.RUNS.submit(lambda: None).result(timeout=10)
    state = workflows.status(accepted.name)
    assert state["status"] == "partial" and state["staged"] == 0
    assert state["gaudi_id"] == JOB
    assert any("hashes" in note for note in state["notes"])
    assert any("Literature review interrupted" in note for note in state["notes"])
    with zipfile.ZipFile(accepted / "bundle.zip") as bundle:
        assert bundle.read("studio/c0001/POSCAR").decode() == RAW
        assert not any(name.startswith("VASP/") for name in bundle.namelist())
    monitor.assert_called_once()


@pytest.mark.parametrize(
    "change",
    ["cancel", "import.zip", "restage", "terminal", "unaccepted", "processed"],
)
def test_ineligible_restart_never_polls_or_dispatches(
    accepted: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    monitor = Mock()
    monkeypatch.setattr(gaudi, "resume", monitor)
    path = accepted / "status.json"
    state = workflows._load(path)
    if change == "cancel":
        workflows.cancel(accepted.name)
    elif change == "import.zip":
        (accepted / change).touch()
    elif change == "restage":
        state["restage"] = True
    elif change == "terminal":
        state["status"] = "failed"
    elif change == "unaccepted":
        state["gaudi_id"] = None
    else:
        state["studio"] = {"options": OPTIONS}
    workflows._save(path, state)
    result = workflows.status(accepted.name)
    assert result["status"] == "failed"
    assert result["gaudi_id"] == state["gaudi_id"]
    monitor.assert_not_called()


def test_damaged_saved_input_never_reaches_studio(
    accepted: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monitor = Mock()
    monkeypatch.setattr(gaudi, "resume", monitor)
    path = accepted / "c0001.json"
    case = workflows._load(path)
    case["original"] = case["poscar"] = RAW + "\n"
    workflows._save(path, case)
    workflows.status(accepted.name)
    workflows.RUNS.submit(lambda: None).result(timeout=10)
    state = workflows.status(accepted.name)
    assert state["status"] == "failed" and state["gaudi_id"] == JOB
    assert not (accepted / "bundle.zip").exists()
    monitor.assert_not_called()


def test_cancel_during_recovery(
    accepted: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reconnect(
        job: str, notify: gaudi.Notify, stop: gaudi.Stop, *, total: int, target: float
    ) -> bytes:
        workflows.cancel(accepted.name)
        stop()
        pytest.fail("Lost local cancellation")

    monitor = Mock(side_effect=reconnect)
    monkeypatch.setattr(gaudi, "resume", monitor)
    workflows.status(accepted.name)
    workflows.RUNS.submit(lambda: None).result(timeout=10)
    state = workflows.status(accepted.name)
    assert state["status"] == "cancelled" and state["gaudi_id"] == JOB
    assert not (accepted / "bundle.zip").exists()
    monitor.assert_called_once()
