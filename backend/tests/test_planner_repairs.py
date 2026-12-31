"""Recover misplaced tool arguments only when the intent stays unambiguous."""

from copy import deepcopy
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from app import campaign_structures as cs
from app import material_tools as tools

NICKEL = {
    "source": {
        "kind": "prototype",
        "value": "fcc",
        "elements_for_prototype": {"A": "Ni"},
    },
    "cell": "conventional",
}
OUTPUT = {
    "coords": "cartesian",
    "selective_dynamics": "fix_bottom_fraction",
    "fix_fraction": 0.25,
}


def test_exhaustive_planner_reply_needs_one_call_and_preserves_output() -> None:
    note = (
        "Enumerate all integer compositions on the nickel parent, including pure "
        "endpoints. Only one ordering exists for each of the pure endpoints."
    )
    reply = {
        "calls": [
            {"tool": "build_crystal", "intent": NICKEL, "output": OUTPUT},
            {
                "tool": "apply_operation",
                "operation": {"op": "supercell", "scaling": [2, 2, 2]},
            },
            {
                "tool": "enumerate_compositions",
                "host": "Ni",
                "elements": ["Fe", "Ni", "Zn", "Cr", "Co"],
                "replicas": 2,
            },
        ],
        "assumptions": ["Conventional cell", note],
    }
    original = deepcopy(reply)
    with patch.object(tools.ai, "ask_json", return_value=reply) as ask:
        result = tools.plan("every possible composition", None, None, [], None, None)
        ask.assert_called_once()
    assert reply == original
    assert result.assumptions == original["assumptions"]
    spec = result.series[0]
    assert spec.count() == 117810
    assert spec.grid.sites == 32
    assert spec.intent.output.coords == "cartesian"
    case = cs.Factory(result, []).build(next(cs.expand(result, 42)))
    assert case["poscar"].splitlines()[8].lower().startswith("c")
    assert (~cs.flags(cs.parse_poscar(case["poscar"]))[:, 0]).sum() == 8


def test_identical_outputs_are_accepted_but_conflicts_fail() -> None:
    call = {
        "tool": "build_crystal",
        "intent": {**NICKEL, "output": {"coords": "direct"}},
        "output": {},
    }
    assert tools.Crystal.model_validate(call).intent.output.coords == "direct"
    with pytest.raises(ValidationError, match="Conflicting output"):
        tools.Crystal.model_validate({**call, "output": OUTPUT})


@pytest.mark.parametrize(
    "extra",
    [
        {"output": {"coords": "invalid"}},
        {"output": {"selective_dynamics": "fix_bottom_fraction"}},
        {"output": {"unexpected": "field"}},
        {"output": None},
        {"output": {}, "coordinates": []},
        {"output": {}, "label": "x" * 121},
    ],
)
def test_repair_does_not_relax_other_fields(extra: dict) -> None:
    with pytest.raises(ValidationError):
        tools.Turn.model_validate(
            {"calls": [{"tool": "build_crystal", "intent": NICKEL, **extra}]}
        )


@pytest.mark.parametrize("notes", [[" "], [123], ["x"] * 21])
def test_assumptions_still_require_meaningful_strings_and_a_bounded_list(
    notes: list,
) -> None:
    with pytest.raises(ValidationError):
        tools.Turn.model_validate({"calls": [], "assumptions": notes})


def test_output_nesting_is_limited_to_typed_intents() -> None:
    model = tools.Match.model_validate(
        {"tool": "match_lattices", "intent": {"schema_version": 2}, "output": OUTPUT}
    )
    assert model.intent.output.fix_fraction == 0.25
    with pytest.raises(ValidationError):
        tools.Turn.model_validate(
            {"calls": [{"tool": "use_current", "output": OUTPUT}]}
        )
