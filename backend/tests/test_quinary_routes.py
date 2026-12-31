"""Exercise free-text substitution sweeps with arbitrary supported elements."""

from itertools import islice
from math import comb
from pathlib import Path
from unittest.mock import patch

import pytest

from app import alloy_sweep, campaign_structures, workflows

TEXT = (
    "make a 2x2x2 Ni FCC base that then is substituted with FeNiZnCrCo to every "
    "possible compositions and 2 arrangements per compositions"
)


@pytest.mark.parametrize("compact", [True, False])
def test_mock_quinary_request_uses_lazy_grid_without_model(
    tmp_path: Path, compact: bool
) -> None:
    with patch.object(alloy_sweep, "composition_rows", side_effect=AssertionError):
        # Planning never materializes the full list, even outside the worker.
        plan, context = alloy_sweep.resolve(TEXT, {}, compact=compact)
        assert context["choices"] == []
        assert plan.series[0].count() == 117_810
        assert plan.series[0].grid.elements == ("Fe", "Ni", "Zn", "Cr", "Co")
        assert plan.series[0].grid.sites == 32
        assert not plan.series[0].compositions
        assert len(plan.model_dump_json()) < 2000
        worker = workflows.Campaign(
            tmp_path, workflows.Request(text=TEXT), {"mock": True}
        )
        with patch.object(workflows.PLANNING, "submit", side_effect=AssertionError):
            assert worker.make_plan({}, None, None) == plan
    first, second = list(islice(campaign_structures.expand(plan, 3793362799), 2, 4))
    assert first.fractions == second.fractions == {"Cr": 1 / 32, "Co": 31 / 32}
    factory = campaign_structures.Factory(plan, [])
    a, b = (factory.build(item) for item in (first, second))
    assert a["nsites"] == b["nsites"] == 32
    assert campaign_structures.parse_poscar(a["poscar"]).composition.as_dict() == {
        "Cr": 1,
        "Co": 31,
    }
    assert a["poscar"].splitlines()[1:] != b["poscar"].splitlines()[1:]


@pytest.mark.parametrize(
    "phrase",
    [
        "make a 1x1x1 copper FCC supercell which is then replaced by Cu-Ag-Au-Pt-Pd over all compositions, two replicas each",
        "build a conventional FCC Cu 1x1x1 cell and substitute it with copper, silver, gold, platinum and palladium for every possible composition and do two configurations per composition",
        "create a 1×1×1 Cu FCC alloy by replacing the Cu sites with CuAgAuPtPd across every composition with two orderings per alloy",
    ],
)
def test_other_hosts_and_alternative_phrasing(phrase: str) -> None:
    plan, context = alloy_sweep.resolve(phrase, {}, compact=True)
    assert plan.series[0].grid.elements == ("Cu", "Ag", "Au", "Pt", "Pd")
    assert plan.series[0].count() == 140
    revised, context = alloy_sweep.resolve("50% steps", context, compact=True)
    assert revised.series[0].count() == 30
    changed, _ = alloy_sweep.resolve(
        "3 arrangements per compositions", context, compact=True
    )
    assert changed.series[0].count() == 45


@pytest.mark.parametrize(
    "text",
    [
        TEXT + " except cobalt-rich mixtures",
        TEXT + " only top-layer atoms",
        TEXT + " or an SQS",
        TEXT + " restricted to binary alloys",
        TEXT + " with 0.2% strain",
        TEXT.replace("substituted", "partially substituted"),
        TEXT.replace("that then is", "Cu is"),
        TEXT.replace("FeNiZnCrCo", "FeNiZn and replace with CrCo"),
        TEXT.replace("substituted", "substituted only on odd sites"),
        TEXT.replace("FeNiZnCrCo", "FeNiZnCrCo on Si"),
        TEXT.replace("FeNiZnCrCo", "FeNiZnCrCuNi"),
        TEXT.replace("FeNiZnCrCo", "FeNiZnCrQq"),
        TEXT.replace("2x2x2", "51x1x1"),
        TEXT.replace("2x2x2", "10x10x6"),
    ],
)
def test_extra_instructions_still_require_a_tool_plan(text: str) -> None:
    assert alloy_sweep.resolve(text, {}, compact=True) is None


def test_legacy_batch_can_skip_directly_and_keep_same_lexicographic_order() -> None:
    elems = ("Fe", "Ni", "Cr", "Zn", "Cu")
    rows = list(alloy_sweep.composition_rows(elems, 4))
    for n in range(len(rows) + 2):
        assert list(alloy_sweep.composition_rows(elems, 4, offset=n)) == rows[n:]
    _, parent = alloy_sweep.resolve(TEXT, {}, compact=True)
    last, _ = alloy_sweep.resolve("full batch 461", parent, compact=True)
    assert last.series[0].count() == 50
    assert last.series[0].compositions[-1] == {"Fe": 1}


def test_wider_grids_respect_parent_limits_and_exact_counts() -> None:
    wider = TEXT.replace("2x2x2", "10x10x5").replace("FeNiZnCrCo", "FeNiZnCrCoAl")
    series = alloy_sweep.resolve(wider, {})[0].series[0]
    assert series.grid.sites == 2000
    assert series.count() == 2 * comb(2005, 5)
    too_many = wider.replace("CoAl", "CoAlPtPdAu")
    response, ctx = alloy_sweep.resolve(too_many, {})
    assert response.question and "exact integer range" in response.question
    page, _ = alloy_sweep.resolve(ctx["choices"][0], ctx)
    assert page.series[0].count() == 256
