"""Task 13 item 3: v2 refinement by component/interface id (NEW tests).

Run with DEV_MOCK=1. Exercises the public refine() entry point and the
deterministic _mock_refine_v2 helper without touching existing tests.
"""
import os

os.environ.setdefault("DEV_MOCK", "1")

import copy

from app.intent import IntentV2
from app import llm


def _prev_intent():
    return IntentV2.model_validate(
        {
            "schema_version": 2,
            "components": [
                {"id": "g", "kind": "layer", "source": {"kind": "registry", "value": "graphene"}, "n_layers": 1},
                {"id": "m", "kind": "layer", "source": {"kind": "registry", "value": "MoS2", "phase": "1H"}, "n_layers": 1},
            ],
            "stack": {
                "order": ["g", "m"],
                "interfaces": [
                    {"between": ["g", "m"], "gap_A": "auto", "shift_frac": "search", "twist_deg": 0},
                ],
                "match": {"max_strain_pct": 3, "max_atoms": 400},
                "vacuum_A": 20,
            },
            "operations": [],
            "assumptions": ["base assumption"],
            "clarifying_question": None,
            "confidence": 0.9,
        }
    )


def test_refine_v2_public_dispatch_returns_intentv2():
    prev = _prev_intent()
    updated, changes = llm.refine("increase the gap between g and m to 3.5 A", prev)
    assert isinstance(updated, IntentV2)
    assert isinstance(changes, list)
    assert updated.stack.interfaces[0].gap_A == 3.5


def test_gap_edit_changes_only_the_addressed_interface():
    prev = _prev_intent()
    original = copy.deepcopy(prev)
    updated, changes = llm._mock_refine_v2("increase the gap between g and m to 3.5 A", prev)

    assert updated.stack.interfaces[0].gap_A == 3.5
    assert updated.components == original.components
    assert updated.stack.order == original.stack.order
    assert updated.stack.interfaces[0].shift_frac == original.stack.interfaces[0].shift_frac
    assert updated.stack.interfaces[0].twist_deg == original.stack.interfaces[0].twist_deg
    assert updated.stack.vacuum_A == original.stack.vacuum_A
    assert updated.assumptions == original.assumptions
    assert updated.confidence == 0.9
    assert updated.clarifying_question is None
    assert changes == ["gap between g and m set to 3.5 A"]

    assert prev.stack.interfaces[0].gap_A == "auto"
    assert prev.model_dump() == original.model_dump()


def test_component_replacement_changes_only_the_addressed_component():
    prev = _prev_intent()
    original = copy.deepcopy(prev)
    updated, changes = llm._mock_refine_v2("replace m with WSe2", prev)

    replaced = next(c for c in updated.components if c.id == "m")
    assert replaced.source.value == "WSe2"
    untouched = next(c for c in updated.components if c.id == "g")
    assert untouched == next(c for c in original.components if c.id == "g")
    assert updated.stack == original.stack
    assert updated.operations == original.operations
    assert updated.assumptions == original.assumptions
    assert changes == ["component m replaced with WSe2"]

    assert prev.components[1].source.value == "MoS2"


def test_new_material_phrase_returns_clarifying_new_chat():
    prev = _prev_intent()
    updated, changes = llm._mock_refine_v2("switch to a different material", prev)
    assert updated.clarifying_question is not None
    assert "new chat" in updated.clarifying_question.lower()
    assert changes == []
    assert updated.confidence == 0.3
    assert updated.stack.interfaces[0].gap_A == "auto"


def test_new_material_name_returns_clarifying_new_chat():
    prev = _prev_intent()
    updated, changes = llm._mock_refine_v2("use silicon instead", prev)
    assert updated.clarifying_question is not None
    assert "new chat" in updated.clarifying_question.lower()
    assert changes == []


def test_unparseable_refinement_returns_clarifying():
    prev = _prev_intent()
    updated, changes = llm._mock_refine_v2("make it prettier", prev)
    assert updated.clarifying_question == "I couldn't tell what to change — could you rephrase?"
    assert changes == []
    assert updated.confidence == 0.4
