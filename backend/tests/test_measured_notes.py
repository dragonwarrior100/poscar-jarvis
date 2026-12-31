"""Grid notes must describe the measured parent, even on a saved-plan replay."""

from unittest.mock import patch

from app import material_tools as tools
from app import workflow_ai as ai
from app.workflows import PlanningEvent


def _plan(calls: list[dict], notes: list[str]) -> ai.Plan:
    session = tools.Session([], 3010292357, lambda *args: None)
    with patch.object(
        ai, "ask_json", return_value={"calls": calls, "assumptions": notes}
    ) as model:
        plan = tools.plan(
            "Build an alloy sweep", None, None, [], None, PlanningEvent(session)
        )
        model.assert_called_once()
    assert not plan.question
    return ai.Plan.model_validate_json(plan.model_dump_json())


def test_correct_wrong_site_counts_without_another_planner_turn() -> None:
    notes = [
        "Conventional FCC cell of Ni used as the base before the 2x2x1 supercell (8 Ni sites total).",
        "Elements Fe, Ni, Zn, Cr, Co enumerated over all integer compositions on the 8 sites, including pure endpoints.",
        "Two arrangements (replicas) sampled per composition.",
        "Check the phase stability after relaxation.",
    ]
    plan = _plan(
        [
            {
                "tool": "build_crystal",
                "intent": {
                    "source": {
                        "kind": "prototype",
                        "value": "fcc",
                        "elements_for_prototype": {"A": "Ni"},
                    },
                    "cell": "conventional",
                },
            },
            {
                "tool": "apply_operation",
                "operation": {"op": "supercell", "scaling": [2, 2, 1]},
            },
            {
                "tool": "enumerate_compositions",
                "host": "Ni",
                "elements": ["Fe", "Ni", "Zn", "Cr", "Co"],
                "replicas": 2,
            },
        ],
        notes,
    )
    text = " ".join(plan.assumptions)
    assert "8 Ni sites" not in text and "8 sites" not in text
    assert "Conventional FCC" in text and notes[-1] in text
    assert "16 parent atoms" in text and "16 eligible Ni sites" in text
    assert "4,845 compositions" in text and "9,690 cases" in text
    assert plan.series[0].count() == 9690

    # Re-run a stored recipe from an older app without rebuilding its parent.
    plan.assumptions = notes
    tools.record_grid_notes(plan)
    corrected = list(plan.assumptions)
    assert "16 eligible Ni sites" in corrected[-1]
    assert "8 sites" not in " ".join(corrected)
    tools.record_grid_notes(plan)
    assert plan.assumptions == corrected


def test_surface_selection_and_multiple_series_with_full_note_budget() -> None:
    calls = []
    for metal in ("Cu", "Ag"):
        calls.extend(
            [
                {
                    "tool": "build_surface",
                    "surface": {"metal": metal, "facet": "fcc100", "size": [2, 2, 3]},
                },
                {
                    "tool": "enumerate_compositions",
                    "host": metal,
                    "elements": ["Cu", "Ag"],
                    "top_layers": 1,
                    "replicas": 3,
                },
            ]
        )
    notes = [f"Retain surface assumption {i}." for i in range(20)]
    plan = _plan(calls, notes)
    text = " ".join(plan.assumptions)
    assert all(note in text for note in notes)
    assert text.count("12 parent atoms") == 2
    assert "4 eligible Cu sites" in text and "4 eligible Ag sites" in text
    assert text.count("5 compositions") == text.count("15 cases") == 2
    assert len(plan.assumptions) <= 20


def test_non_grid_notes_are_unchanged() -> None:
    notes = ["A 1x1x2 base has 2 layers. Fixed bottom atoms."]
    plan = _plan(
        [
            {
                "tool": "build_surface",
                "surface": {"metal": "Cu", "facet": "fcc100", "size": [1, 1, 2]},
            }
        ],
        notes,
    )
    assert plan.assumptions == notes
