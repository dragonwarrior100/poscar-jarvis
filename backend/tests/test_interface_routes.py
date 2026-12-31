"""Local and Voyager paths for matched stacks, plus planner failure regression tests."""

import io
import json
import threading
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pymatgen.io.vasp import Poscar

from app import campaign_structures, interface_requests, llm, workflow_ai, workflows
from app.intent import Intent, IntentV2
from app.main import app

EXAMPLE = (
    "Build a monolayer of WS2 on alpha-quartz SiO2 (001) with shared strain matching, "
    "max strain 3%, max 400 atoms, 20 Å vacuum"
)


def test_interactive_quartz_stack(monkeypatch: pytest.MonkeyPatch) -> None:
    def offline(*args, **kwargs):
        pytest.fail("simple stack or fixture tried to call Voyager")

    monkeypatch.setattr(llm, "DEV_MOCK", False)
    monkeypatch.setattr(llm, "_chat_completion", offline)
    bulk = llm.interpret("make a 2x2x2 bulk alpha quartz silica")
    assert isinstance(bulk, Intent)
    intent, changes = llm.refine("put a WS₂ monolayer on it", bulk)
    assert changes and isinstance(intent, IntentV2)
    assert intent.components[0].repeat == [2, 2] and intent.components[0].n_layers == 2
    assert intent.stack.match.strain_on == ["film"]
    assert intent.components[1].source.value == "WS2"
    plan = workflow_ai.plan(EXAMPLE, None, None, [], None, False)
    first = plan.series[0].intent
    assert first.stack.match.strain_on == ["sub", "film"]
    assert first.stack.match.max_strain_pct == 3
    assert first.stack.match.max_atoms == 400
    update = workflow_ai.plan(
        "increase the vacuum to 24 Å", None, plan, [], EXAMPLE, False
    )
    assert update.series[0].intent.stack.vacuum_A == 24
    assert first.stack.vacuum_A == 20
    assert update.series[0].intent.components == first.components
    for request in ("WS2 on MoS2", "WS₂ on α‑quartz SiO₂ (001)", "WS2 on mp-123 (111)"):
        assert isinstance(llm.interpret(request), IntentV2)
    for request in (
        "WS2 on amorphous silica",
        "WS2 on silica",
        "WS2 on quartz (001) with hydrogen passivation",
    ):
        assert interface_requests.local_intent(request) is None


def test_local_builder_and_campaign(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(workflows, "ROOT", tmp_path)
    monkeypatch.setenv("DEV_MOCK", "1")
    client = TestClient(app)
    body = {"text": EXAMPLE, "seed": 48}
    res = client.post("/api/generate/stream", json=body)
    events = [
        json.loads(line[6:])
        for line in res.text.splitlines()
        if line.startswith("data: ")
    ]
    assert events[-1]["stage"] == "done", events[-1]
    assert "matching" in [e["stage"] for e in events]
    result = events[-1]["result"]
    assert result["nsites"] == 99
    assert "Measured principal strains" in str(result["assumptions"])
    s = Poscar.from_str(result["poscar"]).structure
    assert s.composition.as_dict() == {"O": 48, "Si": 24, "S": 18, "W": 9}
    assert s.lattice.c - (
        max(s.cart_coords[:, 2]) - min(s.cart_coords[:, 2])
    ) == pytest.approx(20)
    response = client.post(
        "/api/workflows", json={**body, "research": False, "mode": "off"}
    )
    assert response.status_code == 202, response.text
    uid = response.json()["id"]
    end = time.monotonic() + 45
    while time.monotonic() < end:
        state = client.get("/api/workflows/status", params={"uid": uid}).json()
        if state["status"] not in workflows.ACTIVE:
            break
        time.sleep(0.1)
    assert state["status"] == "complete", state.get("notes")
    assert state["cases"][0]["nsites"] == 99
    with zipfile.ZipFile(
        io.BytesIO(client.get(f"/api/workflows/{uid}/bundle").content)
    ) as z:
        vasp = Poscar.from_str(z.read("VASP/c0001/POSCAR").decode()).structure
        assert s == vasp
        assert z.read("VASP/c0001/KPOINTS").decode().splitlines()[3].split()[2] == "1"


@pytest.mark.parametrize(
    ("failure", "retry", "message"),
    [
        ("voyager HTTP 403: SECRET", False, "403"),
        ("ASU_API_KEY is not set", False, "ASU_API_KEY"),
        ("voyager returned an empty message", True, "empty"),
        ("voyager timed out after 2 s", True, "timed out"),
        (
            "voyager unreachable after 1 attempts (last status: 503): SECRET",
            True,
            "503",
        ),
        ("voyager HTTP 429: SECRET", True, "429"),
    ],
)
def test_planner_recovery(
    failure: str, retry: bool, message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def chat(messages, *, model, **kwargs):
        calls.append(model)
        assert not kwargs["allow_transport_retries"]
        if model == "primary":
            raise llm.LLMError(failure)
        return '{"question":"Which face?"}'

    monkeypatch.delenv("DEV_MOCK", raising=False)
    monkeypatch.setattr(llm, "_chat_completion", chat)
    monkeypatch.setattr(workflow_ai, "PLANNER", "primary")
    monkeypatch.setattr(llm, "VOYAGER_MODEL", "backup")
    if retry:
        assert workflow_ai.ask_json("test", {}) == {"question": "Which face?"}
        assert calls == ["primary", "backup"]
    else:
        with pytest.raises(llm.LLMError):
            workflow_ai.ask_json("test", {})
        assert calls == ["primary"]
    safe = workflows._message(llm.LLMError(failure))
    assert message in safe and "SECRET" not in safe


def test_planner_accepts_more_than_256_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    def large(*args):
        return {
            "series": [
                {
                    "label": "large",
                    "intent": {"source": {"kind": "formula", "value": "Fe"}},
                    "replicas": 257,
                }
            ]
        }

    monkeypatch.setattr(workflow_ai, "ask_json", large)
    result = workflow_ai.plan("big grid", None, None, [], None, False)
    assert result.series[0].count() == 257
    assert "256" not in workflows._message(llm.LLMError("voyager HTTP 403: forbidden"))


def test_no_lost_components_or_duplicated_vacuum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for request in (
        "WS2 on SiO2 (001)",
        "WS2 on bulk MoS2",
        "WS2 on MoS2 slab",
        "WS2 on amorphous silica",
    ):
        assert interface_requests.wants_stack(request)
        assert interface_requests.local_intent(request) is None
    intent = interface_requests.local_intent(
        "WS2 supported on alpha-quartz (001) with a 3.3 Å gap"
    )
    assert intent.stack.interfaces[0].gap_A == 3.3
    tight = interface_requests.local_intent("WS2 on α-quartz (001) with ≤3% strain")
    assert tight.stack.match.max_strain_pct == 3
    with pytest.raises(ValueError, match="repeat the vacuum"):
        workflow_ai.Series(
            label="bad repeat",
            intent=intent,
            operations=[{"op": "supercell", "scaling": [1, 1, 2]}],
        )
    with pytest.raises(ValueError, match="ordered stack"):
        workflow_ai.Series(label="empty", intent={})

    def clarify(rules, payload):
        assert "WS2 on silica" in payload["prior_request"]
        return {"question": "Which face of alpha-quartz?"}

    monkeypatch.setattr(workflow_ai, "ask_json", clarify)
    question = workflow_ai.plan(
        "alpha-quartz", None, None, [], "WS2 on silica. Which phase?", False
    )
    assert question.question and not question.series
    offline = workflow_ai.plan(
        "alpha-quartz", None, None, [], "WS2 on silica. Which phase?", True
    )
    assert offline.question and not offline.series
    assert (
        workflow_ai.plan("use current structure", intent, None, [], None, False)
        .series[0]
        .intent
        == intent
    )


def test_campaign_rechecks_mixed_stack() -> None:
    source = interface_requests.local_intent("WS2 on alpha-quartz (001)")
    spec = workflow_ai.Series(
        label="film", intent=source, host="W", compositions=[{"W": 1.0}]
    )
    plan = workflow_ai.Plan(series=[spec])
    case = campaign_structures.Factory(plan, []).build(
        next(campaign_structures.expand(plan, 123))
    )
    assert {"W101", "W106"} <= {c["code"] for c in case["checks"]}
    assert "Parent before mixing" in case["assumptions"][0]


def test_abandoned_planner_never_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    cancelled = threading.Event()

    def chat(*args, **kwargs):
        assert not cancelled.is_set()
        cancelled.set()
        raise llm.LLMError("voyager timed out after 5 seconds")

    monkeypatch.delenv("DEV_MOCK", raising=False)
    monkeypatch.setattr(llm, "_chat_completion", chat)
    with pytest.raises(TimeoutError, match="cancelled"):
        workflow_ai.plan("test", None, None, [], None, False, abandoned=cancelled)
