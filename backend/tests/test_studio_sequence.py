"""Exercise real per-part ZIP validation, disk staging and GET-only recovery."""

import io
import json
import zipfile
from collections.abc import Mapping
from pathlib import Path

import httpx
import pytest

from app import gaudi, workflows

from .test_monitor_resume import WorkerExit

PROMPT = "1x1x1 Ni FCC with all compositions of FeNi, 2 arrangements each"


def _zip(cases: Mapping[str, dict], options: dict, problem: str = "") -> bytes:
    """Use job-local group and case IDs, just as independent runs can do."""
    buf = io.BytesIO()
    keys = ("mode", "cell", "model", "batch", "fmax", "keep")
    opts = {key: options[key] for key in keys}
    plan = {
        "options": opts,
        "model": opts["model"],
        "digest": "different" if problem == "model" else "consistent",
    }
    rows = []
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("plan.json", json.dumps(plan))
        for i, (cid, case) in enumerate(cases.items()):
            uid = f"item-{i}"
            original = case["poscar"]
            final = "relaxed " + original
            selection = "relaxed" if opts["mode"] == "relax" else "low energy"
            z.writestr(f"all/{uid}/POSCAR.original", original)
            z.writestr(f"all/{uid}/POSCAR", final)
            z.writestr(f"for-vasp/{uid}/POSCAR", final)
            rows.append(
                {
                    "id": uid,
                    "case": cid,
                    "source_sha256": "bad" if problem == "hash" else case["sha"],
                    "cell": opts["cell"],
                    "status": "READY",
                    "selection": selection,
                    "converged": True,
                    "changed_pairs": [],
                    "final_force_eV_A": 0.01,
                    "energy_eV": -8.0 + i,
                    "steps": 4,
                    "group": "groupA",
                }
            )
        summary = {"inputs": len(rows), "staged": len(rows), "mode": opts["mode"]}
        z.writestr("results.json", json.dumps({"summary": summary, "results": rows}))
    return buf.getvalue()


class _Studio:
    def __init__(self) -> None:
        self.parts: list[list[str]] = []
        self.jobs: dict[str, bytes] = {}
        self.problem = ""
        self.stop_at = 2

    def run(
        self,
        cases: Mapping[str, dict],
        options: dict,
        notify: gaudi.Notify,
        stop: gaudi.Stop,
    ) -> bytes:
        self.parts.append(list(cases))
        n = len(self.parts)
        problem = self.problem if n == self.stop_at else ""
        if problem == "ambiguous":
            raise httpx.ReadTimeout("connection dropped after POST")
        job = f"{n:016x}"
        self.jobs[job] = _zip(cases, options, problem)
        notify("Gaudi · starting", job)
        notify("Gaudi · reconnecting", None)
        if problem == "crash":
            raise WorkerExit
        return self.jobs[job]


@pytest.fixture
def studio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Studio:
    instance = _Studio()
    monkeypatch.setattr(workflows, "ROOT", tmp_path)
    monkeypatch.setattr(workflows, "DISK_CASES", 1)
    monkeypatch.setenv("DEV_MOCK", "1")
    monkeypatch.setattr(gaudi, "service", lambda: "http://studio.test")
    monkeypatch.setattr(gaudi, "run", instance.run)
    # Under this byte target exactly two of our four-site FCC inputs fit.
    monkeypatch.setattr(gaudi, "_TARGET_BYTES", 1_500)
    return instance


def _start(**options: object) -> dict:
    req = workflows.Request(text=PROMPT, seed=42, research=False, **options)
    uid = workflows.start(req)["id"]
    workflows.RUNS.submit(lambda: None).result(timeout=20)
    # Reading a running record through the endpoint would trigger recovery.
    return workflows._load(workflows.ROOT / uid / "status.json")


def _verify_export(state: dict, expected: set[str]) -> None:
    assert state["staged"] == len(expected)
    with zipfile.ZipFile(workflows.ROOT / state["id"] / "bundle.zip") as z:
        staged = {
            path.split("/")[1] for path in z.namelist() if path.startswith("VASP/")
        }
        assert staged == expected
        for row in state["cases"]:
            cid = row["id"]
            if row["status"] == "duplicate":
                continue
            original = z.read(f"studio/{cid}/POSCAR")
            assert z.read(f"all/{cid}/POSCAR.original") == original
            if cid in expected:
                assert z.read(f"VASP/{cid}/POSCAR") == b"relaxed " + original
                assert row["status"] == "ready"
            else:
                assert z.read(f"all/{cid}/POSCAR") == original
                assert row["status"] == "review"
                assert row["selection"] == "awaiting Studio"


def test_single_submission_preserves_original_path(
    studio: _Studio, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gaudi, "_TARGET_BYTES", 20 * 1024**2)
    state = _start(mode="relax")
    assert state["status"] == "complete"
    assert len(studio.parts) == 1 and len(studio.parts[0]) == 8
    assert state["gaudi_id"] == next(iter(studio.jobs))
    assert not (workflows.ROOT / state["id"] / "studio-parts.json").exists()
    _verify_export(state, set(studio.parts[0]))


def test_screen_shortlists_and_restage_keep_separate_job_ids(studio: _Studio) -> None:
    state = _start(mode="screen")
    assert state["status"] == "complete"
    assert [len(ids) for ids in studio.parts] == [1, 2, 2, 2, 1]
    assert state["studio"]["jobs"] == list(studio.jobs)
    assert state["gaudi_id"] == list(studio.jobs)[-1]
    rows = {row["id"]: row for row in state["cases"]}
    groups = set()
    for job, ids in zip(studio.jobs, studio.parts, strict=True):
        assert [rows[cid]["delta_eV"] for cid in ids] == list(range(len(ids)))
        assert len({rows[cid]["group"] for cid in ids}) == 1
        groups.add(rows[ids[0]]["group"])
        for cid in ids:
            record = workflows._load(workflows.ROOT / state["id"] / f"{cid}.json")
            assert record["mlip"]["studio_job"] == job
    assert len(groups) == len(studio.parts)
    expected = {cid for ids in studio.parts for cid in ids}
    _verify_export(state, expected)
    child = _start(parent_id=state["id"], restage=True, settings={"encut": 611})
    assert len(studio.parts) == 5 and child["status"] == "complete"
    _verify_export(child, expected)
    with zipfile.ZipFile(workflows.ROOT / child["id"] / "bundle.zip") as z:
        assert b"ENCUT = 611" in z.read("VASP/c0001/INCAR")


@pytest.mark.parametrize("failure", ["hash", "model", "ambiguous"])
def test_failed_second_submission_only_stages_verified_results(
    studio: _Studio, failure: str
) -> None:
    studio.problem = failure
    state = _start(mode="relax")
    assert len(studio.parts) == 2
    assert state["status"] == "partial"
    assert any("batch 2" in note for note in state["notes"])
    _verify_export(state, set(studio.parts[0]))
    child = _start(parent_id=state["id"], restage=True)
    assert len(studio.parts) == 2 and child["status"] == "partial"
    _verify_export(child, set(studio.parts[0]))


@pytest.mark.parametrize("interrupted_at", [2, 4])
def test_resume_reopens_previous_zips_and_gets_only_accepted_job(
    studio: _Studio, monkeypatch: pytest.MonkeyPatch, interrupted_at: int
) -> None:
    studio.problem = "crash"
    studio.stop_at = interrupted_at
    state = _start(mode="relax")
    uid = state["id"]
    job = list(studio.jobs)[-1]
    assert state["status"] == "running" and state["gaudi_id"] == job
    assert state["studio_part"] == interrupted_at
    assert state["studio_jobs"] == list(studio.jobs)
    assert len(studio.parts) == interrupted_at
    seen = []

    def get(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.url.path.endswith("/download"):
            return httpx.Response(200, content=studio.jobs[job])
        return httpx.Response(200, json={"state": "complete"})

    monkeypatch.setattr(
        gaudi,
        "_client",
        lambda: httpx.Client(
            base_url="http://studio.test/", transport=httpx.MockTransport(get)
        ),
    )
    workflows.status(uid)
    workflows.RUNS.submit(lambda: None).result(timeout=20)
    recovered = workflows.status(uid)
    assert len(studio.parts) == interrupted_at
    assert seen == [("GET", f"/runs/{job}"), ("GET", f"/runs/{job}/download")]
    assert recovered["status"] == ("partial" if interrupted_at == 2 else "complete")
    _verify_export(recovered, {cid for ids in studio.parts for cid in ids})


def test_resume_rechecks_saved_parts_before_monitoring_new_job(
    studio: _Studio, monkeypatch: pytest.MonkeyPatch
) -> None:
    studio.problem = "crash"
    state = _start(mode="relax")
    uid = state["id"]
    assert state["studio_part"] == 2
    # Replace the saved ZIP with a valid one for other inputs. The cached
    # first-part JSON still exists, but it can no longer be trusted.
    stored = workflows.ROOT / uid / "studio-results" / "part-1.zip"
    stored.write_bytes(studio.jobs[state["gaudi_id"]])
    monkeypatch.setattr(gaudi, "_client", lambda: pytest.fail("Contacted Studio"))
    workflows.status(uid)
    workflows.RUNS.submit(lambda: None).result(timeout=20)
    recovered = workflows.status(uid)
    assert len(studio.parts) == 2
    assert recovered["status"] == "partial"
    assert any("hashes" in note for note in recovered["notes"])
    _verify_export(recovered, set())
