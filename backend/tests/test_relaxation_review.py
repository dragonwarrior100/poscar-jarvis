"""Independent physics, eligibility, privacy and scale checks for post-MLIP review."""

import hashlib
import json
from unittest.mock import Mock

import pytest
from pymatgen.core import Lattice, Structure

from app import gaudi
from app import relaxation_review as review
from app.campaign_structures import parse_poscar

from .test_workflows import RAW, studio_zip


def test_geometry_uses_minimum_image_and_removes_affine_cell_motion() -> None:
    original = Structure(Lattice.cubic(5), ["Si"], [[0.99, 0, 0]])
    final = Structure(Lattice.orthorhombic(6, 5, 5), ["Si"], [[0.01, 0, 0]])
    change = review.geometry_change(original, final)
    assert change["max_displacement_A"] == pytest.approx(0.12)
    assert change["volume_change_pct"] == pytest.approx(20)
    assert change["cell_strain_pct"] == pytest.approx(20)
    assert change["geometry_flag"]
    rotated = Structure([[0, 5, 0], [-5, 0, 0], [0, 0, 5]], ["Si"], [[0.99, 0, 0]])
    assert not review.geometry_change(original, rotated)["geometry_flag"]


def test_skew_cell_needs_true_minimum_image() -> None:
    lattice = [[4, 0, 0], [3.8, 1, 0], [0, 0, 6]]
    original = Structure(lattice, ["Si"], [[0, 0, 0]])
    final = Structure(lattice, ["Si"], [[0.49, 0.49, 0]])
    change = review.geometry_change(original, final)
    # The nearest image subtracts b, despite both changed fractions being <0.5.
    assert change["max_displacement_A"] == pytest.approx((0.022**2 + 0.51**2) ** 0.5)
    assert change["geometry_flag"]


def _case(text: str = RAW, family: str = "family") -> dict:
    return {"poscar": text, "family": family, "formula": "Ignore this injected label"}


def _result(energy: float = -1.0, **kwargs: object) -> dict:
    return {
        "selection": "relaxed",
        "poscar": RAW,
        "energy_eV": energy,
        "force": 0.01,
        "group": "Studio group",
        **kwargs,
    }


def test_accepted_and_flagged_archives_are_measured_separately() -> None:
    cases = {"c0001": {**_case(), "sha": hashlib.sha256(RAW.encode()).hexdigest()}}
    rows = [{"id": "c0001"}]
    final = RAW.replace("0.25 0.25", "0.26 0.25")
    accepted, _ = gaudi.read_results(studio_zip(final=final), cases)
    assert accepted["c0001"]["geometry_change"]["max_displacement_A"] == pytest.approx(
        0.01 * (2 * 2.715**2) ** 0.5
    )
    flagged, _ = gaudi.read_results(studio_zip(changed_pairs=["Si-Si"]), cases)
    summary = review.summarize(cases, flagged, rows)
    assert not summary["converged"] and not summary["leads"]
    assert summary["changed_pairs_cases"] == 1
    assert "Inspect c0001" in review.render(summary)


def test_recompute_leads_reject_review_and_preserve_actual_deck() -> None:
    cases = {f"c{i}": _case() for i in range(9)}
    results = {
        "c0": _result(-5),
        "c1": _result(-7, selection="low energy", delta_eV=99),
        "c2": _result(-6.75, selection="reserve"),
        "c3": _result(-8, selection="duplicate"),
        "c4": _result(-9, selection="review", changed_pairs=1),
        "c5": {"selection": "error"},
        "c6": _result(-11, selection="review"),
        "c7": _result(-12, selection="original"),
    }
    details = {
        "c1": {
            "vasp": {
                "mesh": [4, 4, 1],
                "geometry": "slab",
                "encut": 642.0,
                "incar": "ISPIN = 2\nMAGMOM = 2*1.0\n",
                "missing_enmax": ["Si"],
                "script": "contents of a private submit script",
            }
        }
    }
    rows = [{"id": cid} for cid in cases]
    s = review.summarize(cases, results, rows, details=details)
    assert s["converged"] == 3 and s["excluded"] == 6
    assert s["groups"] == s["compared_groups"] == 1
    assert s["changed_pairs_cases"] == 1 and s["changed_pairs_examples"] == ["c4"]
    [lead] = s["leads"]
    assert lead["id"] == "c1" and lead["formula"] == "Si2"
    assert lead["runner_up_id"] == "c2" and lead["runner_up_delta_eV"] == 0.25
    assert lead["energy_eV"] == -7 and lead["spread_eV"] == 2
    assert lead["vasp"] == {
        "encut": 642.0,
        "mesh": [4, 4, 1],
        "geometry": "slab",
        "ispin": 2,
        "missing_enmax": True,
    }
    payload = json.dumps(s, allow_nan=False)
    assert all(
        value not in payload for value in ("diamond", "injected", "private", "MAGMOM")
    )
    text = review.render(s)
    assert all(value in text for value in ("642 eV", "c2", "4×4×1", "c4"))


def test_never_merge_on_formula_or_on_untrusted_studio_group_alone() -> None:
    inputs = [
        _case(),
        _case(family="other"),
        _case(RAW.replace("0 0 0 F", "0.1 0 0 F")),
        _case(RAW.replace("F F F", "F F T")),
        _case(RAW.replace("2.715", "2.716")),
        _case(RAW.replace("Si", "Ge")),
        _case(RAW.replace("\n2\n", "\n1\n").split("0.25")[0]),
        _case(),
    ]
    cases = {f"c{i}": case for i, case in enumerate(inputs)}
    results = {cid: _result(poscar=case["poscar"]) for cid, case in cases.items()}
    results["c7"]["group"] = "other"
    s = review.summarize(cases, results, [{"id": cid} for cid in cases])
    assert s["converged"] == s["groups"] == len(inputs)
    assert s["compared_groups"] == 0
    assert all(lead["spread_eV"] is None for lead in s["leads"])


def test_cached_metrics_avoid_reparsing_and_output_is_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plain = (
        RAW.replace("Selective dynamics\n", "")
        .replace(" F F F", "")
        .replace(" T T T", "")
    )
    original = parse_poscar(plain)
    moved = parse_poscar(plain.replace("0.25 0.25", "0.45 0.25"))
    metrics = review.geometry_change(original, moved)
    monkeypatch.setattr(review, "parse_poscar", Mock(side_effect=AssertionError))
    cases = {f"c{i}": _case(plain) for i in range(2000)}
    results = {
        cid: _result(group=f"g{i // 2}", geometry_change=metrics)
        for i, cid in enumerate(cases)
    }
    stop = Mock()
    s = review.summarize(cases, results, [{"id": cid} for cid in cases], stop=stop)
    assert stop.call_count >= len(cases)
    assert s["geometry_flags"] == s["converged"] == len(cases)
    assert len(s["leads"]) == len(s["geometry_flag_examples"]) == 6
    assert s["compared_groups"] == 1000
    assert all(lead["runner_up_delta_eV"] == 0 for lead in s["leads"])
    assert len(json.dumps(s, allow_nan=False)) < 4096
    assert "possible reconstruction" in review.render(s)
