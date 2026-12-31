"""Model tool errors must not consume the next turn's time or drop scientific constraints."""

import json
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from app import llm, material_tools, workflows

from .test_material_tools import DOUBLE, MIX, NICKEL, run


@pytest.mark.parametrize(
    "wrong",
    [
        {"elements": ["Ni", "Ti", "V"]},
        {"step_percent": 25},
        {"replicas": 1},
    ],
)
def test_retries_on_lossy_grid(monkeypatch: pytest.MonkeyPatch, wrong: dict) -> None:
    good = {**MIX, "elements": ["Ni", "Ti", "V", "Zr", "Nb", "Mo"], "replicas": 4}
    result, _, history, _ = run(
        monkeypatch,
        {"calls": [NICKEL, DOUBLE, {**good, **wrong}]},
        {"calls": [NICKEL, DOUBLE, good]},
        text="Ni FCC 2x2x2 with NiTiVZrNbMo, every possible composition and 4 arrangements per composition",
    )
    assert history[1]["validation_error"]
    series = result.series[0]
    assert list(series.grid.elements) == good["elements"]
    assert series.grid.units() == 32 and series.replicas == 4


def test_offers_fields_for_unknown_arguments_without_echo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad = {**NICKEL, "unused": "private test data"}
    corrected = {"tool": "build_crystal", "arguments": {"intent": NICKEL["intent"]}}
    result, _, history, _ = run(monkeypatch, {"calls": [bad]}, {"calls": [corrected]})
    assert result.series[0].intent.source.value == "fcc"
    hint = history[1]["allowed_fields"]
    assert "intent" in hint["build_crystal"]
    assert "output" in hint["intent"] and "coords" in hint["intent.output"]
    assert "private test data" not in json.dumps(history[1])


@pytest.mark.parametrize(
    "call",
    [
        {**NICKEL, "arguments": {"intent": NICKEL["intent"]}},
        {"tool": "use_current", "arguments": {"tool": "submit_job"}},
        {
            "tool": "build_crystal",
            "arguments": {"intent": NICKEL["intent"], "untrusted": "x"},
        },
    ],
)
def test_ambiguous_or_unknown_arguments_stay_invalid(call: dict) -> None:
    with pytest.raises(ValidationError):
        material_tools.Turn.model_validate({"calls": [call]})


def test_each_planning_turn_can_finish_after_old_global_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Simulate model time without sleeping. Ensure we see the intermediate
    # checkpoints before the second reply completes.
    clock = Mock()
    clock.monotonic.return_value = 0.0
    clock.time = time.time
    monkeypatch.setattr(workflows, "time", clock)
    monkeypatch.setenv("DEV_MOCK", "0")
    first_seen = threading.Event()
    second_seen = threading.Event()
    observed = []

    def save(path: Path, state: dict) -> None:
        observed.append(state["stage"])
        if any(row["status"] == "retry" for row in state.get("tool_activity", [])):
            second_seen.set()
        else:
            first_seen.set()

    monkeypatch.setattr(workflows, "_save", save)

    def model(messages: list, **kwargs: object) -> str:
        if "validation_error" in json.loads(messages[-1]["content"]):
            assert second_seen.wait(4)
            clock.monotonic.return_value = 100
            return json.dumps({"calls": [NICKEL]})
        assert first_seen.wait(4)
        clock.monotonic.return_value = 70
        return json.dumps({"calls": [{**NICKEL, "bad_key": 2}]})

    monkeypatch.setattr(llm, "_chat_completion", model)
    req = workflows.Request(text="build FCC Ni")
    campaign = workflows.Campaign(tmp_path, req, {"seed": 4, "mock": False})
    plan = campaign.make_plan({}, None, None)
    assert plan.series[0].intent.source.value == "fcc"
    assert len(observed) >= 2


@pytest.mark.parametrize(
    "wrong",
    [
        [NICKEL, {**MIX, "elements": ["Ni", "Cu", "Pd", "Pt", "Au"]}],
        [
            NICKEL,
            {
                "tool": "apply_operation",
                "operation": {"op": "supercell", "scaling": [1, 2, 4]},
            },
            {**MIX, "elements": ["Ni", "Cu", "Pd", "Pt", "Au"]},
        ],
        [NICKEL, DOUBLE, {**MIX, "elements": ["Ni", "Cu", "Pd", "Pt", "Au", "Ag"]}],
        [NICKEL, DOUBLE, {**MIX, "elements": ["Ni", "Fe", "Mo", "Nb", "Ti"]}],
    ],
)
def test_checks_measurements_after_model_reply(
    monkeypatch: pytest.MonkeyPatch, wrong: list
) -> None:
    correct = {**MIX, "elements": ["Ni", "Cu", "Pd", "Pt", "Au"]}
    plan, _, history, _ = run(
        monkeypatch,
        {"calls": wrong},
        {"calls": [NICKEL, DOUBLE, correct]},
        text="Make a 2x2x2 Ni FCC parent with NiCuPdPtAu for all compositions and 3 arrangements each",
    )
    assert "32 eligible sites" in history[1]["validation_error"]
    assert plan.series[0].grid.sites == 32
