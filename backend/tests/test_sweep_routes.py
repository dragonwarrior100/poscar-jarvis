"""Offline bulk planning, deterministic enumeration and fail-closed routing."""

from itertools import islice

import pytest

from app import alloy_sweep, campaign_structures, workflow_ai

SCREENSHOT = (
    "build a 2x2x2 Ni FCC base structure then replace with FeNiZnCr for all "
    "compositions and do 3 arrangements per composition"
)


@pytest.mark.parametrize("compact", [True, False])
def test_base_then_replace(monkeypatch: pytest.MonkeyPatch, compact: bool) -> None:
    def no_model(*args: object, **kwargs: object) -> None:
        pytest.fail("Bulk substitution must not reach the planner")

    monkeypatch.setattr(workflow_ai, "ask_json", no_model)
    plan, context = alloy_sweep.resolve(SCREENSHOT, {}, compact=compact)
    sweep = plan.series[0]
    assert context["choices"] == []
    assert sweep.intent.cell == "conventional"
    assert sweep.intent.source.elements_for_prototype == {"A": "Ni"}
    assert sweep.intent.operations[0].scaling == [2, 2, 2]
    assert sweep.replicas == 3
    assert sweep.count() == 19635
    if compact:
        assert not sweep.compositions and sweep.grid.sites == 32
        assert sweep.grid.count() == 6545
    else:
        assert len(sweep.compositions) == 6545
        assert sweep.compositions[0] == {"Cr": 1}
        assert sweep.compositions[-1] == {"Fe": 1}
    assert sum(1 for _ in campaign_structures.expand(plan, seed=72749466)) == 19635
    cases = campaign_structures.expand(plan, seed=72749466)
    mixed = list(islice(cases, 3, 6))
    assert all(case.fractions == {"Zn": 1 / 32, "Cr": 31 / 32} for case in mixed)
    assert len({case.seed for case in mixed}) == 3
    out = campaign_structures.Factory(plan, []).build(mixed[0])
    built = campaign_structures.parse_poscar(out["poscar"])
    assert built.composition.as_dict() == {"Zn": 1, "Cr": 31}


@pytest.mark.parametrize(
    "text",
    [
        "Build a 2×2×1 Ni FCC alloy with all compositions of FeNiZnCr, 3 orderings each.",
        "Make a 2x2x1 FCC nickel host and use FeNiZnCr for every composition with three random arrangements each.",
        "3 random replicas for each composition, all combos of Fe Ni Zn Cr on FCC Nickel 2 x 2 x 1",
        "Create a bulk FCC nickel 2x2x1 supercell then replace Ni with Fe/Ni/Zn/Cr for every possible composition and do 3 arrangements each",
        "Generate all combinations of Fe, Ni, Zn and Cr using a 2x2x1 Nickel face-centered cubic cell, 3 replicas",
        "make a 2x2x1 alloy based on nickel fcc with Fe-Ni-Zn-Cr as the elements do a batch of every possible combo and then 3 arrangements",
        "Please build a 2X2X1 conventional Ni FCC structure with all possible compositions of iron, nickel, zinc and chromium and do 3 configurations per composition",
    ],
)
def test_word_order_and_symbols(text: str) -> None:
    sweep = alloy_sweep.resolve(text, {})[0].series[0]
    assert sweep.host == "Ni"
    assert sweep.replicas == 3
    assert sweep.count() == 2907
    assert sweep.compositions[1] == {"Zn": 1 / 16, "Cr": 15 / 16}


@pytest.mark.parametrize(
    "text",
    [
        SCREENSHOT + " on the surface",
        SCREENSHOT + " except pure endpoints",
        SCREENSHOT + " with at least 50% nickel",
        SCREENSHOT + " and 4 orderings",
        SCREENSHOT + " with lattice constant 3.52",
        SCREENSHOT + " with a vacancy",
        SCREENSHOT.replace("Ni FCC", "Ni FCC (111)"),
        SCREENSHOT.replace("Ni FCC", "primitive Ni FCC"),
        SCREENSHOT.replace("replace with", "replace Cu with"),
        SCREENSHOT.replace("FeNiZnCr", "FeNi on Cu"),
        SCREENSHOT.replace("FeNiZnCr", "NiNiCr"),
        SCREENSHOT.replace("FeNiZnCr", "FeNiQq"),
        SCREENSHOT.replace("all compositions", "some compositions"),
        SCREENSHOT.replace("2x2x2", "0x1x2"),
        SCREENSHOT.replace("3 arrangements", "-3 arrangements"),
    ],
)
def test_constrained_requests_remain_for_agent(text: str) -> None:
    assert alloy_sweep.resolve(text, {}) is None


def test_iterative_step_and_replica_edits() -> None:
    plan, quarter = alloy_sweep.resolve(SCREENSHOT + " in 25% steps", {}, compact=True)
    assert plan.series[0].count() == 105
    plan, revised = alloy_sweep.resolve("make it four replicas", quarter)
    assert plan.series[0].count() == 140
    assert alloy_sweep.resolve("full grid", revised)[0].series[0].count() == 6545 * 4
    assert alloy_sweep.resolve("20% steps", revised)[0].question
    assert alloy_sweep.resolve("use 0 replicas", revised)[0].question
    assert alloy_sweep.resolve("4 replicas", {}) is None
    page, choice = alloy_sweep.resolve("full batch 1", revised, compact=True)
    assert choice["choices"] == ["Full batch 2"]
    assert page.series[0].count() == 256
    page2, _ = alloy_sweep.resolve(choice["choices"][0], choice)
    assert page2.series[0].count() == 256
    assert page.series[0].compositions[-1] != page2.series[0].compositions[0]


def test_lazy_grid() -> None:
    grid = alloy_sweep.composition_rows(("Ni", "Cu", "Zn", "Fe", "Cr"), 512)
    assert iter(grid) is grid
    assert next(grid) == {"Cr": 1}
    assert next(grid) == {"Fe": 1 / 512, "Cr": 511 / 512}
    for bad_elements in [("Ni",), ("Ni", "Qq"), ("Ni", "Ni")]:
        with pytest.raises(ValueError):
            alloy_sweep.composition_rows(bad_elements, 3)
    with pytest.raises(ValueError):
        alloy_sweep.composition_rows(("Ni", "Cu"), 0)


def test_host_and_element_names_are_independent() -> None:
    plan, _ = alloy_sweep.resolve(
        "Create a 2x1x1 copper FCC supercell then substitute Cu with Cu/Ag for all compositions",
        {},
        compact=True,
    )
    series = plan.series[0]
    assert series.host == "Cu"
    assert series.grid.elements == ("Cu", "Ag")
    assert series.count() == 9
