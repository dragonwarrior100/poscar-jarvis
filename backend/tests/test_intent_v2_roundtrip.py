"""Round-trip and reference validation for IntentV2 (SPEC_STRUCTURES_V2.md §4).

Run with DEV_MOCK=1. No live network calls.
"""
import copy
import json

import pytest

# DEV_MOCK must be set before importing intent
import os
os.environ.setdefault("DEV_MOCK", "1")

from app.intent import IntentV2


# GOOD dict from tasks/task13.verify.py
GOOD = {
    "schema_version": 2,
    "components": [
        {"id": "sub", "kind": "slab", "source": {"kind": "formula", "value": "Au"},
         "miller": [1, 1, 1], "n_layers": 4, "termination": "auto", "passivation": None,
         "fixed_bottom_layers": 2, "periodic": [True, True, False]},
        {"id": "g", "kind": "layer", "source": {"kind": "registry", "value": "graphene"}, "n_layers": 1},
        {"id": "m", "kind": "layer", "source": {"kind": "registry", "value": "MoS2", "phase": "1H"}, "n_layers": 1},
        {"id": "o2", "kind": "molecule", "source": {"kind": "molecule", "value": "O2"},
         "orientation": "search", "site": "search"},
    ],
    "stack": {
        "order": ["sub", "g", "m"],
        "interfaces": [
            {"between": ["sub", "g"], "gap_A": 3.3, "shift_frac": [0, 0], "twist_deg": 0},
            {"between": ["g", "m"], "gap_A": "auto", "shift_frac": "search", "twist_deg": 0},
        ],
        "match": {"max_strain_pct": 3, "max_atoms": 400, "strain_on": ["g"]},
        "vacuum_A": 20,
    },
    "placements": [{"component": "o2", "into": {"interface": ["g", "m"]},
                    "coverage": {"per_cell": 1}, "candidates": 5}],
    "alloys": [{"component": "m", "sublattice": {"element": "Mo"},
                "species": {"Mo": 0.5, "W": 0.5}, "mode": "sqs",
                "n_structures": 10, "seed_base": 100, "shells": 3}],
    "operations": [], "checks": {"min_image_distance_A": 10}, "output": {},
    "assumptions": [], "clarifying_question": None, "confidence": 0.0,
}


def test_round_trip():
    """IntentV2 round-trips through JSON without loss."""
    first = IntentV2.model_validate(GOOD)
    # Round-trip via model_dump
    dumped = first.model_dump(mode="json")
    second = IntentV2.model_validate(dumped)
    assert second == first
    # Round-trip via JSON string
    json_str = first.model_dump_json()
    third = IntentV2.model_validate_json(json_str)
    assert third == first


def test_unknown_component_id_rejected():
    """References to unknown component ids raise ValidationError mentioning the id."""
    d = copy.deepcopy(GOOD)
    d["stack"]["order"].append("zzz")

    with pytest.raises(Exception) as exc_info:
        IntentV2.model_validate(d)

    assert "zzz" in str(exc_info.value)


def test_duplicate_component_id_rejected():
    """Duplicate component ids raise ValidationError mentioning the id."""
    d = copy.deepcopy(GOOD)
    d["components"].append(copy.deepcopy(d["components"][1]))

    with pytest.raises(Exception) as exc_info:
        IntentV2.model_validate(d)

    # The error should mention the duplicate id 'g'
    assert "g" in str(exc_info.value)
