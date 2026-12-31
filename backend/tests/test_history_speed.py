"""Final-run preview pages remain positionally stable and script-free."""

from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from filelock import FileLock

from app import workflows
from app.main import app

from .test_workflows import API, RAW, SCRIPT

UID = "abcdef01" * 4
URL = f"{API}/{UID}/history"
client = TestClient(app)


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(workflows, "ROOT", tmp_path)
    path = tmp_path / UID
    path.mkdir()
    rows = []
    for i in range(1, 68):
        cid = f"c{i:04}"
        if i in {3, 9, 63, 66}:
            rows.append({"id": cid, "status": "duplicate"})
            continue
        rows.append({"id": cid, "formula": "Si", "status": "ready"})
        workflows._save(
            path / f"{cid}.json",
            {
                "original": RAW,
                "poscar": RAW,
                "formula": "Si",
                "seed": i,
                "mp_id": None,
                "assumptions": [],
                "warnings": [],
                "checks": [],
                "vasp": {"script": SCRIPT, "profile": "small"},
            },
        )
    workflows._save(path / "status.json", {"status": "complete", "cases": rows})
    return path


def test_large_history_page_keeps_offsets_and_case_details(folder: Path) -> None:
    with patch.object(workflows, "status", wraps=workflows.status) as read:
        first = client.get(URL + "?limit=64")
        assert first.status_code == 200
        previews = first.json()
        assert len(previews) == 61 and "c0064" in previews
        assert "script" not in first.text and "srun" not in first.text
        assert previews["c0064"] == client.get(f"{API}/{UID}/cases/c0064").json()
        assert previews["c0064"]["build"]["cif"]
        assert previews["c0064"]["build"]["spacegroup"]
        assert previews["c0064"]["original"] == RAW
        assert set(client.get(URL + "?offset=64&limit=64").json()) == {"c0065", "c0067"}
        assert client.get(URL + "?offset=67&limit=64").json() == {}
        assert list(client.get(URL).json()) == list(previews)[:7]
        assert read.call_count == 1
    for limit in (0, -1, 65):
        assert client.get(URL + f"?limit={limit}").status_code == 422


def test_history_index_tracks_replacement_and_deletion(folder: Path) -> None:
    path = folder / "status.json"
    assert set(workflows.history(UID, 64)) == {"c0065", "c0067"}
    workflows._save(
        path, {"status": "complete", "cases": [{"id": "c0002", "formula": "Si"}]}
    )
    assert list(workflows.history(UID)) == ["c0002"]
    with FileLock(folder / "worker.lock"):
        workflows._save(path, {"status": "running", "cases": []})
        assert client.get(URL).status_code == 409
    path.unlink()
    assert client.get(URL).status_code == 404
