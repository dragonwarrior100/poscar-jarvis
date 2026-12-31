"""Offline campaign contracts, scientific controls, and real ASU Studio ZIP layout."""

import hashlib
import io
import json
import threading
import time
import zipfile
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app import campaign_structures as cs
from app import gaudi, workflow_ai, workflows
from app.main import app
from app.workflow_ai import Plan, Series

client = TestClient(app)
API = "/api/workflows"
RAW = """Si diamond
1.0
0 2.715 2.715
2.715 0 2.715
2.715 2.715 0
Si
2
Selective dynamics
Direct
0 0 0 F F F
0.25 0.25 0.25 T T T
"""
SCRIPT = "#!/bin/bash\n#SBATCH -N 1\nsrun vasp_std\n"
PROFILE = {"name": "small", "script": SCRIPT, "max_atoms": 10}
UPLOAD = {
    "text": "use uploads",
    "inputs": [{"name": "silicon", "poscar": RAW}],
    "profiles": [PROFILE],
}
OPTIONS = {
    "mode": "screen",
    "cell": "fixed",
    "model": "matpes",
    "fmax": 0.03,
    "batch": 3,
    "keep": 5,
}
SHEET = {"source": {"kind": "registry", "value": "MoS2", "phase": "1H"}}


@pytest.fixture(autouse=True)
def private_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(workflows, "ROOT", tmp_path)
    monkeypatch.setenv("DEV_MOCK", "1")


def launch(body: dict) -> str:
    resp = client.post(API, json=body)
    assert resp.status_code == 202, resp.text
    return API + "/" + resp.json()["id"]


def wait(path: str) -> dict:
    end = time.monotonic() + 40
    while time.monotonic() < end:
        state = client.get(path).json()
        if state["status"] not in workflows.ACTIVE:
            return state
        time.sleep(0.03)
    raise AssertionError("campaign timed out")


def get_zip(path: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BytesIO(client.get(path + "/bundle").content))


def studio_zip(
    original: str = RAW, final: str = RAW, options: dict = OPTIONS, **changes: object
) -> bytes:
    buffer = io.BytesIO()
    row = {
        "id": "case1",
        "case": "c0001",
        "status": "READY",
        "source_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "cell": options["cell"],
        "selection": "low energy",
        "converged": True,
        "changed_pairs": [],
        "final_force_eV_A": 0.02,
        "energy_eV": -8.3,
        "steps": 24,
        "group": "Si",
    }
    row.update(changes)
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("plan.json", json.dumps({"options": options, "model": "matpes"}))
        selected = int(row["selection"] in gaudi.SELECTED)
        if selected:
            z.writestr("for-vasp/case1/POSCAR", final)
        z.writestr(
            "results.json",
            json.dumps(
                {
                    "summary": {
                        "inputs": 1,
                        "staged": selected,
                        "mode": options["mode"],
                    },
                    "results": [row],
                }
            ),
        )
        z.writestr("all/case1/POSCAR.original", original)
        z.writestr("all/case1/POSCAR", final)
    return buffer.getvalue()


def studio_import(path: str, data: bytes) -> str:
    resp = client.post(
        path + "/import", files={"file": ("result.zip", data, "application/zip")}
    )
    assert resp.status_code == 202
    return API + "/" + resp.json()["id"]


def test_sweep_refine_reproduce_and_reuse_parent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    original = cs._surface

    def counted(spec: workflow_ai.Surface) -> object:
        calls.append(1)
        return original(spec)

    monkeypatch.setattr(cs, "_surface", counted)
    first = launch({"text": "Ni Cu catalyst sweep", "seed": 37})
    s = wait(first)
    assert s["status"] == "complete" and s["total"] == 10 and s["staged"] == 8
    assert len(calls) == 1 and sum(r["status"] == "duplicate" for r in s["cases"]) == 2
    second = launch({"text": "use 3 orderings", "parent_id": s["id"]})
    revised = wait(second)
    assert revised["seed"] == 37 and revised["total"] == 15 and revised["staged"] == 11
    assert client.get(first).json() == s
    assert client.get(API + "/status", params={"uid": s["id"]}).json() == s
    assert (
        workflow_ai.plan(
            "repeat plan", None, Plan.model_validate(s["plan"]), [], None, False
        )
        .series[0]
        .replicas
        == 2
    )
    assert client.get(first + "/cases/c0003").json()["build"]["nsites"] == 48


def test_upload_bundle_reopen_and_import() -> None:
    path = launch(UPLOAD)
    s = wait(path)
    assert s["staged"] == 1 and SCRIPT not in json.dumps(s)
    with get_zip(path) as z:
        assert z.read("studio/c0001/POSCAR") == RAW.encode()
        assert z.read("VASP/c0001/submit.sh") == SCRIPT.encode()
        assert z.read("VASP/c0001/POTCAR.spec") == b"Si\n"
        assert "jarvis_stage.py" in z.namelist()
        assert not any(p.endswith("/POTCAR") for p in z.namelist())
    final = RAW.replace("0.25 0.25", "0.251 0.25")
    child = studio_import(path, studio_zip(final=final))
    result = wait(child)
    assert result["staged"] == 1 and result["cases"][0]["delta_eV"] == 0
    assert result["mode"] == "screen" and result["fmax"] == 0.03
    assert result["parent_id"] == s["id"]
    detail = client.get(child + "/cases/c0001").json()
    assert detail["original"] == RAW and detail["build"]["poscar"] == final
    assert "script" not in detail["vasp"]
    with get_zip(child) as z:
        assert z.read("VASP/c0001/POSCAR") == final.encode()
        assert z.read("all/c0001/POSCAR.original") == RAW.encode()
        assert z.read("VASP/c0001/submit.sh") == SCRIPT.encode()


@pytest.mark.parametrize(
    "mutation",
    [
        {"final": RAW.replace("0 0 0 F", "0 0 .02 F")},
        {"final": RAW.replace("F F F", "T F F")},
        {"final": RAW.replace("Si\n2", "Ge\n2")},
        {"final": RAW.replace("2.715", "2.75")},
        {"source_sha256": "bad"},
        {"original": "bad"},
        {"options": {**OPTIONS, "cell": "bulk"}},
        {"converged": False},
        {"changed_pairs": ["Si-Si"]},
        {"final_force_eV_A": 0.08},
        {"status": "ERROR"},
        {"selection": "unknown"},
        {"energy_eV": float("nan")},
    ],
)
def test_mutated_studio_output_never_staged(mutation: dict) -> None:
    path = launch(UPLOAD)
    wait(path)
    child = studio_import(path, studio_zip(**mutation))
    result = wait(child)
    assert result["staged"] == 0 and result["status"] == "partial"
    with get_zip(child) as z:
        assert not any(p.startswith("VASP/") for p in z.namelist())
        assert z.read("studio/c0001/POSCAR") == RAW.encode()


def test_partial_and_validation() -> None:
    path = launch(
        {**UPLOAD, "inputs": [*UPLOAD["inputs"], {"name": "broken", "poscar": "no"}]}
    )
    result = wait(path)
    assert result["status"] == "partial" and result["staged"] == 1
    assert result["cases"][1]["status"] == "error"
    assert (
        client.post(path + "/import", files={"file": ("bad.zip", b"bad")}).status_code
        == 422
    )
    assert client.post(API, json={**UPLOAD, "mode": "relax"}).status_code == 409
    assert (
        client.post(API, json={**UPLOAD, "parent_id": result["id"]}).status_code == 422
    )
    assert client.get(API + "/not-an-id").status_code == 422
    assert client.get(path + "/cases/c9999").status_code == 404


def test_clarify_and_cancel(monkeypatch: pytest.MonkeyPatch) -> None:
    event = threading.Event()

    def pause(*args: object, **kwargs: object) -> Plan:
        event.wait(5)
        return Plan(question="Which phase?")

    monkeypatch.setattr(workflow_ai, "plan", pause)
    path = launch(UPLOAD)
    try:
        assert client.get(path + "/bundle").status_code == 409
        assert client.post(path + "/cancel").status_code == 200
    finally:
        event.set()
    assert wait(path)["status"] == "cancelled"
    assert wait(launch(UPLOAD))["question"] == "Which phase?"


def test_live_plan_repairs_schema_without_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replies = iter(
        [
            {"series": [{"label": "bad", "upload": 12}]},
            {"series": [{"label": "ok", "upload": 0}]},
        ]
    )
    monkeypatch.setattr(workflow_ai, "ask_json", lambda *args: next(replies))
    plan = workflow_ai.plan("use all", None, None, ["x"], None, False)
    assert plan.series[0].label == "ok"


def test_site_selection_controls_and_adsorbate() -> None:
    plan = Plan.model_validate(
        {
            "series": [
                {
                    "surface": {
                        "metal": "Ni",
                        "facet": "fcc111",
                        "size": [2, 2, 3],
                        "fixed_bottom_layers": 1,
                    },
                    "label": "NiCuZn",
                    "host": "Ni",
                    "site_ids": [8, 9, 10, 11],
                    "compositions": [{"Ni": 0.25, "Cu": 0.5, "Zn": 0.25}],
                    "adsorbates": [None, {"species": "H", "height": 1.6}],
                }
            ]
        }
    )
    factory = cs.Factory(plan, [])
    clean, ads = [
        cs.parse_poscar(factory.build(item)["poscar"]) for item in cs.expand(plan, 18)
    ]
    assert clean.composition.as_dict() == {"Ni": 9, "Cu": 2, "Zn": 1}
    assert ads.composition.as_dict() == {"Ni": 9, "Cu": 2, "Zn": 1, "H": 1}
    assert sum(~cs.flags(ads)[:, 0]) == 4
    for elem in ("Ni", "Cu", "Zn"):
        assert [s.coords.tolist() for s in clean if s.specie.symbol == elem] == [
            s.coords.tolist() for s in ads if s.specie.symbol == elem
        ]
    plan.series[0].site_ids = [1, 2, 3]
    with pytest.raises(ValueError, match="exactly"):
        factory.build(next(cs.expand(plan, 18)))


def test_registry_stack() -> None:
    plan = Plan.model_validate(
        {
            "series": [
                {"label": "bilayer", "layers": {"sheets": [SHEET, SHEET], "gap": 3.2}}
            ]
        }
    )
    out = cs.Factory(plan, []).build(next(cs.expand(plan, 123)))
    assert out["nsites"] == 6 and out["formula"] == "MoS2"


def test_limits() -> None:
    with pytest.raises(ValidationError):
        Plan(
            series=[
                Series(label="x", upload=0, replicas=256),
                Series(label="y", upload=1),
            ]
        )
    with pytest.raises(ValidationError):
        Series(label="x", upload=0, host="Ni", compositions=[{"Cu": 0.65, "Ni": 0.25}])
    with pytest.raises(ValidationError):
        Plan(series=[Series(label="x", upload=0)], confidence=0.3)
    with pytest.raises(ValueError):
        cs.parse_poscar(RAW.replace("Si\n2", "Si\n5000"))


def test_studio_http_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    job = "0123456789abcdef"
    posts = []
    updates = []
    polls = iter(
        [
            {
                "state": "running",
                "progress": {"stage": "Relaxing", "step": 0, "max_force": 0.21},
            },
            {"state": "complete"},
        ]
    )
    monkeypatch.setattr(gaudi.time, "sleep", lambda _: None)

    def service(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/":
            return httpx.Response(200, text='const session = "session_token_1234567";')
        if req.url.path == "/runs":
            assert req.headers["X-Studio-Session"] == "session_token_1234567"
            body = json.loads(req.content)
            assert body["files"]["c0001/POSCAR"] == RAW and body["chips"] == 1
            posts.append(body)
            return httpx.Response(202, json={"id": job})
        if req.url.path == "/runs/" + job:
            return httpx.Response(200, json=next(polls))
        assert req.url.path == "/runs/" + job + "/download"
        return httpx.Response(200, content=b"ZIP")

    real = httpx.Client
    monkeypatch.setattr(gaudi, "service", lambda: "http://studio.test")
    monkeypatch.setattr(
        gaudi.httpx,
        "Client",
        lambda **kw: real(transport=httpx.MockTransport(service), **kw),
    )
    assert (
        gaudi.run(
            {"c0001": {"poscar": RAW, "family": "a"}},
            OPTIONS,
            lambda stage, _: updates.append(stage),
            lambda: None,
        )
        == b"ZIP"
    )
    assert len(posts) == 1
    assert any("FIRE 0/1000" in stage and "0.21 eV/Å" in stage for stage in updates)
    assert "downloading results" in updates[-1]


def test_top_layer_anchor_and_frozen_atoms() -> None:
    plan = Plan.model_validate(
        {
            "series": [
                {
                    "label": "CO",
                    "surface": {
                        "metal": "Ni",
                        "facet": "fcc111",
                        "size": [2, 2, 3],
                        "fixed_bottom_layers": 1,
                    },
                    "host": "Ni",
                    "top_layers": 1,
                    "mobile_only": True,
                    "compositions": [{"Ni": 0.5, "Cu": 0.5}],
                    "adsorbates": [{"species": "CO", "height": 1.9}],
                }
            ]
        }
    )
    out = cs.Factory(plan, []).build(next(cs.expand(plan, 42)))
    structure = cs.parse_poscar(out["poscar"])
    assert structure.composition["Cu"] == 2
    assert min(a.z for a in structure if a.specie.symbol == "Cu") == pytest.approx(
        max(a.z for a in structure if a.specie.symbol == "Ni")
    )
    assert next(a.z for a in structure if a.specie.symbol == "O") > next(
        a.z for a in structure if a.specie.symbol == "C"
    )
    assert "binds via C" in out["assumptions"][-1]


@pytest.mark.parametrize(
    "incorrect", [RAW.replace("T T T", "t t t"), RAW.replace("Direct", "unknown")]
)
def test_ambiguous_flags_rejected(incorrect: str) -> None:
    with pytest.raises(ValueError):
        cs.parse_poscar(incorrect)


def test_clarification_keeps_parent_and_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    before = wait(launch(UPLOAD))

    def planner(
        text: str,
        base: object,
        previous: Plan,
        names: list[str],
        history: str,
        mock: bool,
        **kwargs: object,
    ) -> Plan:
        assert mock and names == ["silicon"] and previous.series[0].upload == 0
        if text == "how many":
            return Plan(question="How many?")
        assert "How many?" in history
        return previous

    monkeypatch.setattr(workflow_ai, "plan", planner)
    question = wait(launch({"text": "how many", "parent_id": before["id"]}))
    assert question["status"] == "clarify"
    assert wait(launch({"text": "one", "parent_id": question["id"]}))["staged"] == 1


def test_orphan_is_never_automatically_redispatched(tmp_path: Path) -> None:
    uid = "a" * 32
    folder = tmp_path / uid
    folder.mkdir()
    workflows._save(
        folder / "status.json", {"status": "running", "notes": [], "gaudi_id": "1234"}
    )
    state = client.get(API + "/" + uid).json()
    assert state["status"] == "failed" and state["gaudi_id"] == "1234"


def test_per_model_json_and_effort_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from app import llm

    monkeypatch.setattr(llm, "_unsupported_json", set())
    monkeypatch.setattr(llm, "_unsupported_effort", set())
    monkeypatch.setenv("ASU_API_KEY", "dummy")
    calls = []

    def respond(req: httpx.Request) -> httpx.Response:
        payload = json.loads(req.content)
        calls.append(payload)
        if payload["model"] == "a":
            for key in ("response_format", "reasoning_effort"):
                if key in payload:
                    return httpx.Response(400, text=key)
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    actual = httpx.Client
    monkeypatch.setattr(
        llm.httpx,
        "Client",
        lambda **kwargs: actual(transport=httpx.MockTransport(respond), **kwargs),
    )
    for model in ["a", "b", "a"]:
        llm._chat_completion(
            [],
            model=model,
            temperature=0.0,
            max_tokens=25,
            want_json=True,
            reasoning_effort="low",
        )
    assert [p["model"] for p in calls] == ["a", "a", "a", "b", "a"]
    assert ("response_format" in calls[-2]) and ("reasoning_effort" in calls[-2])
    assert "response_format" not in calls[-1] and "reasoning_effort" not in calls[-1]


def test_restage_updates_decks_without_touching_studio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = launch(UPLOAD)
    wait(path)
    child = studio_import(
        path, studio_zip(final=RAW.replace("0.25 0.25", "0.251 0.25"))
    )
    parent = wait(child)

    def unavailable(*args: object) -> None:
        raise AssertionError("Resubmitted")

    monkeypatch.setattr(gaudi, "run", unavailable)
    monkeypatch.setattr(workflow_ai, "plan", unavailable)
    updated = launch(
        {
            "text": "Restage VASP",
            "parent_id": parent["id"],
            "restage": True,
            "settings": {"encut": 612},
            "profiles": [PROFILE],
        }
    )
    status = wait(updated)
    assert status["staged"] == 1 and status["mode"] == "screen"
    with get_zip(child) as z, get_zip(updated) as current:
        assert z.read("VASP/c0001/POSCAR") == current.read("VASP/c0001/POSCAR")
        assert b"ENCUT = 612" in current.read("VASP/c0001/INCAR")
        assert current.read("VASP/c0001/submit.sh") == SCRIPT.encode()
    assert (
        client.post(API, json={"text": "invalid", "restage": True}).status_code == 409
    )


FCC = (
    "build a 2x2x2 nickel fcc alloy with all combinations of FeNiZnCr combinations "
    "meaning all compositions and then 3 arrangements per composition"
)


def test_alloy_full_grid_disjoint_pages_and_exact_counts() -> None:
    from app import alloy_sweep

    plan, context = alloy_sweep.resolve(FCC, {})
    assert plan.question and "19,635" in plan.question and "77" in plan.question
    assert "25% steps" in context["choices"]
    seen = set()
    for page in range(1, 78):
        plan, context = alloy_sweep.resolve(f"Full batch {page}", context)
        spec = plan.series[0]
        assert spec.count() == 255
        for mix in spec.compositions:
            row = tuple(mix.get(el, 0) * 32 for el in ("Fe", "Ni", "Zn", "Cr"))
            assert sum(row) == 32 and all(n == int(n) for n in row)
            assert row not in seen
            seen.add(row)
    assert len(seen) == 6545 and not context["choices"]
    for entry in ("Full batch 78", "Full batch 0", "20% steps", "0% steps"):
        assert alloy_sweep.resolve(entry, context)[0].question
    assert alloy_sweep.resolve(FCC + " but use only surface sites", {}) is None
    assert alloy_sweep.resolve("25% steps", {}) is None


def test_alloy_choice_and_history_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_model(*args: object, **kwargs: object) -> None:
        raise AssertionError("unexpected call")

    monkeypatch.setattr(workflow_ai, "plan", no_model)
    monkeypatch.setattr(gaudi, "run", no_model)
    parent = wait(launch({"text": FCC, "seed": 1099271310, "research": False}))
    assert parent["status"] == "clarify" and parent["total"] == 0
    path = launch({"text": "25% steps", "parent_id": parent["id"], "research": False})
    final = wait(path)
    assert final["status"] == "complete"
    assert final["seed"] == parent["seed"]
    assert final["cache_bundle"] and final["total"] == 105 and final["staged"] == 97
    assert all(c["nsites"] == 32 for c in final["cases"] if c["status"] == "ready")
    assert client.get(path + "/history?offset=256").status_code == 422
    assert client.get(path + "/history?offset=-1").status_code == 422
    first = client.get(path + "/history").json()
    assert set(first) == {"c0001", "c0004", "c0005", "c0006", "c0007", "c0008"}
    assert first["c0001"]["build"]["formula"] == "Cr"
    assert not any("Ni" in warning for warning in first["c0001"]["build"]["warnings"])
    assert first["c0001"] == client.get(path + "/cases/c0001").json()
    assert "c0009" in client.get(path + "/history?offset=8").json()


def test_history_no_submit_scripts() -> None:
    resp = client.post(API, json=UPLOAD).json()
    assert not resp["initial"]["cache_bundle"]
    assert "profiles" not in resp["initial"] and "inputs" not in resp["initial"]
    path = API + "/" + resp["id"]
    assert wait(path)["status"] == "complete"
    item = client.get(path + "/history").json()["c0001"]
    assert item["vasp"]["profile"] == "small"
    assert "script" not in item["vasp"] and "srun" not in json.dumps(item)


def test_planning_wall_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    released = threading.Event()

    def slow(*args: object, abandoned: threading.Event) -> Plan:
        if abandoned.wait(4):
            released.set()
        return Plan(question="Late reply")

    monkeypatch.setattr(workflow_ai, "plan", slow)
    monkeypatch.setattr(workflows, "PLAN_TIMEOUT", 0.15)
    path = launch({"text": "arbitrary request"})
    result = wait(path)
    assert result["status"] == "failed" and not result["gaudi_id"]
    assert "did not return" in result["notes"][-1]
    assert released.wait(1)
