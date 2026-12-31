"""Workflow orchestration from agent previews through the exported activity log."""

import json
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import campaign_structures as structures
from app import workflow_ai, workflows
from app.workflow_ai import CompositionGrid, Plan, Series, Surface


@pytest.fixture(autouse=True)
def offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(workflows, "ROOT", tmp_path)
    monkeypatch.setenv("DEV_MOCK", "1")


def _wait(uid: str, *, running_tool: str | None = None) -> dict:
    end = time.monotonic() + 20
    while time.monotonic() < end:
        state = workflows.status(uid)
        if state["status"] not in workflows.ACTIVE:
            assert running_tool is None, state["notes"]
            return state
        if running_tool and any(
            e["tool"] == running_tool and e["status"] == "running"
            for e in state.get("tool_activity", [])
        ):
            return state
        time.sleep(0.03)
    pytest.fail("No workflow update")


def test_planner_preview_reused_and_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    release = threading.Event()
    plan = Plan(
        series=[
            Series(
                label="surface",
                surface=Surface(metal="Ni", facet="fcc100", size=(2, 2, 2)),
                host="Ni",
                top_layers=1,
                grid=CompositionGrid(elements=("Ni", "Cu"), sites=4),
                replicas=3,
            )
        ]
    )
    assert workflows._queries({}, plan)[0] == "Cu Ni alloy catalyst DFT"
    calls = []
    original = structures._surface

    def count_surface(spec: Surface) -> object:
        calls.append(spec)
        return original(spec)

    def preview(*args: object, abandoned: workflows.PlanningEvent) -> Plan:
        session = abandoned.material_session
        session.report("Preview", "Checking surface", "running")
        assert release.wait(10)
        session.report("Preview", "Trying the corrected cell", "retry")
        session.report("Preview", "Resolving surface", "running")
        factory = structures.Factory(plan, [])
        factory.source(plan.series[0], next(structures.expand(plan, 37)))
        session.cache.update(factory.cache)
        session.report("Preview", "8 sites", "ok")
        return plan

    monkeypatch.setattr(structures, "_surface", count_surface)
    monkeypatch.setattr(workflow_ai, "plan", preview)
    uid = workflows.start(workflows.Request(text="test surface", seed=37))["id"]
    try:
        live = _wait(uid, running_tool="Preview")
        assert live["total"] == 0
    finally:
        release.set()

    state = _wait(uid)
    assert state["status"] == "complete", state["notes"]
    assert len(calls) == 1
    assert state["done"] == state["total"] == len(state["cases"]) == 15
    assert state["staged"] == 11
    activity = state["tool_activity"]
    assert [item["status"] for item in activity[:2]] == ["retry", "ok"]
    assert [item["tool"] for item in activity[2:]] == [
        "Build structures",
        "Literature review",
        "Prepare VASP",
        "Export ZIP",
    ]
    assert all(item["status"] == "ok" for item in activity[2:])
    with zipfile.ZipFile(tmp_path / uid / "bundle.zip") as z:
        assert json.loads(z.read("workflow.json"))["tool_activity"] == activity


def test_late_report_cannot_reopen_cancelled_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sent = threading.Event()

    def pause(*args: object, abandoned: workflows.PlanningEvent) -> Plan:
        session = abandoned.material_session
        session.report("Preview", "Waiting", "running")
        assert abandoned.wait(10)
        session.report("Preview", "Late response", "ok")
        sent.set()
        return Plan(question="Discard this response")

    monkeypatch.setattr(workflow_ai, "plan", pause)
    uid = workflows.start(workflows.Request(text="inspect"))["id"]
    _wait(uid, running_tool="Preview")
    workflows.cancel(uid)
    assert sent.wait(5)
    state = _wait(uid)
    assert state["status"] == "cancelled"
    assert state["tool_activity"][-1]["status"] == "error"
    assert "Late response" not in json.dumps(state)
    assert not state["question"] and not state["gaudi_id"]


def test_local_grid_and_export_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_export(*args: object) -> None:
        raise OSError("private diagnostics")

    monkeypatch.setattr(workflows, "_bundle", fail_export)
    monkeypatch.setattr(
        workflow_ai, "plan", lambda *a, **kw: pytest.fail("Unexpected model call")
    )
    req = workflows.Request(
        text="build a 1x1x1 Ni FCC base structure then replace with NiCu for all compositions and do 2 arrangements per composition",
        research=False,
    )
    state = _wait(workflows.start(req)["id"])
    assert state["status"] == "failed"
    assert state["total"] == 10
    first, *_, last = state["tool_activity"]
    assert first["tool"] == "Enumerate compositions" and first["status"] == "ok"
    assert last["tool"] == "Export ZIP" and last["status"] == "error"
    assert "private diagnostics" not in json.dumps(state)


def test_progress_paces_large_status_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    worker = workflows.Campaign(
        tmp_path, workflows.Request(text="bulk"), {"total": 19635}
    )
    published = []
    monkeypatch.setattr(worker, "checkpoint", lambda done: published.append(done))
    now = 0.0
    monkeypatch.setattr(workflows, "time", SimpleNamespace(monotonic=lambda: now))
    for i in range(1, 19636):
        if i == 500:
            now += 2
        worker.progress(i)
    assert published == [1, 500, 19635]


def test_full_sweep_streams_first_case_before_expanding_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    paused = threading.Event()
    source = structures.expand

    def stream(plan: Plan, seed: int):
        candidates = source(plan, seed)
        yield next(candidates)
        paused.set()
        assert release.wait(10)
        yield from candidates

    monkeypatch.setattr(
        workflow_ai, "plan", lambda *a, **kw: pytest.fail("Unexpected planner call")
    )
    monkeypatch.setattr(structures, "expand", stream)
    req = workflows.Request(
        text="build a 2x2x2 Ni FCC base structure then replace with FeNiZnCr for all compositions and do 3 arrangements per composition",
        research=False,
        seed=72749466,
    )
    uid = workflows.start(req)["id"]
    try:
        assert paused.wait(10)
        state = workflows.status(uid)
        assert state["total"] == 19_635
        assert state["done"] == len(state["cases"]) == 1
        assert state["cases"][0]["nsites"] == 32
        assert not state["plan"]["series"][0]["compositions"]
        assert state["plan"]["series"][0]["grid"]["sites"] == 32
        assert len(json.dumps(state)) < 8192
    finally:
        workflows.cancel(uid)
        release.set()
    final = _wait(uid)
    assert final["status"] == "cancelled"
    assert final["tool_activity"][-1]["status"] == "error"


def test_api_measured_surface_to_adsorbate_pairs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run the complete agent via the API, replacing only Voyager transport."""
    from fastapi.testclient import TestClient

    from app.main import app

    turns = []

    def select_tools(_guide: str, payload: dict, **kwargs: object) -> dict:
        turns.append(payload.get("measured"))
        if len(turns) == 1:
            return {
                "calls": [
                    {
                        "tool": "build_surface",
                        "surface": {
                            "metal": "Ni",
                            "facet": "fcc100",
                            "size": [2, 2, 2],
                        },
                    },
                    {"tool": "inspect_structure"},
                ]
            }
        assert payload["measured"][0]["parent_atoms"] == 8
        return {
            "calls": [
                {
                    "tool": "enumerate_compositions",
                    "host": "Ni",
                    "elements": ["Ni", "Cu"],
                    "top_layers": 1,
                },
                {
                    "tool": "place_adsorbates",
                    "adsorbates": [
                        None,
                        {
                            "species": "CO",
                            "anchor": "C",
                            "site": "ontop",
                            "height": 1.9,
                        },
                    ],
                },
            ]
        }

    monkeypatch.setattr(workflows, "_mock", lambda: False)
    monkeypatch.setattr(workflow_ai, "ask_json", select_tools)
    client = TestClient(app)
    route = "/api/workflows"
    response = client.post(
        route,
        json={
            "text": "Compare a 2x2x2 Ni(100) slab with all Ni/Cu top-layer compositions, clean and with CO on top at 1.9 Å",
            "research": False,
            "mode": "off",
            "seed": 7,
        },
    )
    assert response.status_code == 202
    uid = response.json()["id"]
    _wait(uid)
    state = client.get(f"{route}/{uid}").json()
    assert state["status"] == "complete", state["notes"]
    assert len(turns) == 2
    assert state["plan"]["series"][0]["grid"]["sites"] == 4
    assert state["total"] == state["staged"] == 10
    assert all(event["status"] == "ok" for event in state["tool_activity"])
    assert not state["gaudi_id"]
    for n in [1, 2]:
        case = client.get(f"{route}/{uid}/cases/c{n:04}").json()
        s = structures.parse_poscar(case["build"]["poscar"])
        assert len(s) == 8 + 2 * (n - 1)
        assert len(s.indices_from_symbol("Ni")) == 4
        assert len(s.indices_from_symbol("Cu")) == 4
        if n == 2:
            assert s.composition["C"] == s.composition["O"] == 1
