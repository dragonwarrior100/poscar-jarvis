"""Offline tests for the SSE streaming endpoints (Task 7).

Everything runs under ``DEV_MOCK=1`` (set in conftest.py): no network, no LLM.
Both streaming endpoints are read to completion with the TestClient's
streaming support; the assertions check the exact stage sequence, the
elapsed_ms contract, the final BuildResult and the error paths.
"""

import json
import os

os.environ.setdefault("DEV_MOCK", "1")

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

#: Full happy-path stage order for both streaming endpoints (Task 7).
EXPECTED_STAGES = [
    "interpreting",
    "querying_materials_project",
    "building_lattice",
    "applying_operations",
    "validating",
    "writing_poscar",
    "done",
]


def _read_events(response) -> list[dict]:
    """Collect every ``data: {json}`` SSE event from a streamed response."""
    events = []
    for line in response.iter_lines():
        if line.startswith("data: "):
            events.append(json.loads(line[len("data: "):]))
    return events


def _tio2_intent() -> dict:
    """The canonical anatase TiO2 intent used as refine's previous_intent."""
    return {
        "source": {
            "kind": "formula",
            "value": "TiO2",
            "polymorph_hint": "anatase",
            "selection": "lowest_ehull_matching_hint",
        },
        "cell": "conventional",
        "operations": [
            {"op": "supercell", "scaling": [3, 3, 1]},
            {"op": "vacancy", "element": "O", "count": 1},
        ],
        "output": {},
        "assumptions": ["Interpreted 'anatase TiO2' as the I4_1/amd polymorph"],
        "confidence": 0.95,
    }


# --------------------------------------------------------------------------------------
# POST /api/generate/stream
# --------------------------------------------------------------------------------------


class TestGenerateStream:
    def test_stage_sequence_and_done_result(self):
        with client.stream(
            "POST",
            "/api/generate/stream",
            json={
                "text": "3x3x1 supercell of anatase TiO2 with one oxygen vacancy"
            },
        ) as r:
            assert r.status_code == 200
            assert r.headers["content-type"].startswith("text/event-stream")
            events = _read_events(r)
        assert [e["stage"] for e in events] == EXPECTED_STAGES
        done = events[-1]
        assert done["result"]["formula"] == "Ti36O71"
        assert done["result"]["nsites"] == 107
        assert done["result"]["poscar"]
        assert done["result"]["seed"] >= 0
        assert done["result"]["narration"]
        assert done["intent"]["source"]["value"]
        assert done["changes"] == []

    def test_first_event_has_zero_elapsed_and_every_event_carries_elapsed(self):
        with client.stream(
            "POST", "/api/generate/stream", json={"text": "a rocksalt crystal"}
        ) as r:
            events = _read_events(r)
        assert [e["stage"] for e in events] == EXPECTED_STAGES
        assert events[0]["elapsed_ms"] == 0
        for event in events[1:]:
            assert isinstance(event["elapsed_ms"], (int, float))
            assert event["elapsed_ms"] >= 0

    def test_seed_is_echoed_in_done_result(self):
        with client.stream(
            "POST",
            "/api/generate/stream",
            json={"text": "a rocksalt crystal", "seed": 12345},
        ) as r:
            events = _read_events(r)
        assert events[-1]["stage"] == "done"
        assert events[-1]["result"]["seed"] == 12345
        assert events[-1]["result"]["formula"] == "NaCl"

    def test_clarifying_question_is_an_error_event(self):
        # "carbon" is ambiguous: the stream must ask, never build.
        with client.stream(
            "POST", "/api/generate/stream", json={"text": "carbon"}
        ) as r:
            assert r.status_code == 200  # the stream itself started fine
            events = _read_events(r)
        assert [e["stage"] for e in events] == ["interpreting", "error"]
        assert "clarifying_question" in events[-1]["error"]

    def test_llm_error_is_an_error_event_and_stream_closes(self):
        with client.stream(
            "POST", "/api/generate/stream", json={"text": "asdfghjkl nonsense"}
        ) as r:
            events = _read_events(r)
        assert [e["stage"] for e in events] == ["interpreting", "error"]
        assert events[-1]["error"]

    def test_build_failure_is_an_error_event(self):
        # A valid interpretation whose build fails (no such material anywhere)
        # must surface as an error event, not a hang.
        with client.stream(
            "POST",
            "/api/generate/stream",
            json={"text": "mp-test-404"},
        ) as r:
            events = _read_events(r)
        assert events[0]["stage"] == "interpreting"
        assert events[-1]["stage"] == "error"
        assert "querying_materials_project" in [e["stage"] for e in events]


# --------------------------------------------------------------------------------------
# POST /api/refine/stream
# --------------------------------------------------------------------------------------


class TestRefineStream:
    def test_stage_sequence_and_done_result(self):
        with client.stream(
            "POST",
            "/api/refine/stream",
            json={
                "text": "make it 4x4x1",
                "previous_intent": _tio2_intent(),
                "seed": 42,
            },
        ) as r:
            assert r.status_code == 200
            assert r.headers["content-type"].startswith("text/event-stream")
            events = _read_events(r)
        assert [e["stage"] for e in events] == EXPECTED_STAGES
        done = events[-1]
        # 4x4x1 anatase conventional cell: 4*4*1 * 12 sites, minus one vacancy
        assert done["result"]["nsites"] == 191
        assert done["result"]["formula"] == "Ti64O127"
        assert done["result"]["seed"] == 42
        assert done["intent"]["operations"][0]["scaling"] == [4, 4, 1]
        assert done["changes"]

    def test_clarifying_refinement_is_an_error_event(self):
        # A different material is a "start a new chat" answer: never built.
        with client.stream(
            "POST",
            "/api/refine/stream",
            json={"text": "switch to NaCl", "previous_intent": _tio2_intent()},
        ) as r:
            events = _read_events(r)
        assert [e["stage"] for e in events] == ["interpreting", "error"]
        assert "clarifying_question" in events[-1]["error"]
        assert "new chat" in events[-1]["error"]

    def test_seed_defaults_to_fresh_when_omitted(self):
        with client.stream(
            "POST",
            "/api/refine/stream",
            json={"text": "make it 4x4x1", "previous_intent": _tio2_intent()},
        ) as r:
            events = _read_events(r)
        assert events[-1]["stage"] == "done"
        assert events[-1]["result"]["seed"] >= 0

    def test_rejects_unknown_fields_like_the_non_streaming_endpoint(self):
        r = client.post(
            "/api/refine/stream",
            json={
                "text": "make it 4x4x1",
                "previous_intent": _tio2_intent(),
                "bogus": 1,
            },
        )
        assert r.status_code == 422


# --------------------------------------------------------------------------------------
# Non-streaming endpoints unchanged (guard against regressions from the wiring)
# --------------------------------------------------------------------------------------


def test_non_streaming_generate_still_works():
    r = client.post(
        "/api/generate",
        json={"text": "3x3x1 supercell of anatase TiO2 with one oxygen vacancy"},
    )
    assert r.status_code == 200
    assert r.json()["nsites"] == 107


def test_builder_progress_callback_reports_stages_in_order():
    from app import builder
    from app.intent import Intent

    intent = Intent.model_validate(_tio2_intent())
    stages: list[str] = []
    out = builder.build(intent, seed=7, progress=stages.append)
    assert stages == [
        "querying_materials_project",
        "building_lattice",
        "applying_operations",
        "validating",
    ]
    assert out.seed == 7


def test_builder_progress_none_keeps_behavior():
    from app import builder
    from app.intent import Intent

    intent = Intent.model_validate(_tio2_intent())
    out = builder.build(intent, seed=7)
    assert out.structure.num_sites == 107
