"""Refinement tests for IntentV2 changes (SPEC_STRUCTURES_V2.md §4).

Run with DEV_MOCK=1. Tests the refine function with v2 intents.
"""
import os
os.environ.setdefault("DEV_MOCK", "1")

import copy
from app.intent import IntentV2
from app import llm


def _make_prev_intent():
    """Build a prev IntentV2 with components g (graphene) and m (MoS2)."""
    prev = IntentV2.model_validate({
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
        "assumptions": [],
        "clarifying_question": None,
        "confidence": 0.9,
    })
    return prev


def test_gap_changes_only_addressed_component():
    """Refine 'increase the gap between g and m to 3.5 A' should only change gap_A."""
    prev = _make_prev_intent()
    original_gap = prev.stack.interfaces[0].gap_A

    # Use the v2 refine mock directly
    updated, changes = llm._mock_refine_v2("increase the gap between g and m to 3.5 A", prev)

    # Check that gap_A was updated
    assert updated.stack.interfaces[0].gap_A == 3.5
    assert updated.stack.interfaces[0].gap_A != original_gap

    # Component ids and sources should be unchanged
    assert updated.components[0].id == "g"
    assert updated.components[1].id == "m"
    assert updated.components[0].source.value == "graphene"
    assert updated.components[1].source.value == "MoS2"

    # Changes should be non-empty
    assert len(changes) > 0

    # Previous intent should be unchanged (deep copy was modified)
    assert prev.stack.interfaces[0].gap_A == original_gap


def test_replace_changes_only_addressed_component():
    """Refine 'replace m with WSe2' should only change m's source."""
    prev = _make_prev_intent()
    original_m_source = prev.components[1].source.value

    # Use the v2 refine mock directly
    updated, changes = llm._mock_refine_v2("replace m with WSe2", prev)

    # Check that m's source was updated
    # Find m in updated components
    m_component = next(c for c in updated.components if c.id == "m")
    assert m_component.source.value == "WSe2"

    # g should be unchanged
    g_component = next(c for c in updated.components if c.id == "g")
    assert g_component.source.value == "graphene"

    # Changes should be non-empty
    assert len(changes) > 0

    # Previous should be unchanged
    assert prev.components[1].source.value == original_m_source
