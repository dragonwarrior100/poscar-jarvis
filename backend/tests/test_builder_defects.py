"""Tests for the defect operations in app.builder (AGENTS.md §5.5, Phase 2 task c).

substitute / vacancy / interstitial on anatase TiO2 (the mock mp-149
conventional cell: Ti4 O8, 12 sites). No network: Materials Project lookups
run under ``DEV_MOCK=1`` (set by ``conftest.py`` before ``app`` is imported).

Covered per the task spec:
* substitute count changes composition; fraction variants (incl. min-1 clamp);
* vacancy reduces the atom count; fraction variants (incl. the "< count_el"
  clamp and the one-site-element rejection);
* interstitial increases the atom count (count, fraction, min-1 clamp);
* seed reproducibility (same seed -> identical, different seeds -> different
  site choices) and purity (input structure never mutated).
"""

from __future__ import annotations

import random

import numpy as np
import pytest
from pymatgen.core import Element, Structure

from app import builder, mp_client
from app.intent import (
    Intent,
    InterstitialOp,
    Source,
    SubstituteOp,
    SupercellOp,
    VacancyOp,
)

# Guard the no-network promise of this test module.
assert mp_client.DEV_MOCK, "DEV_MOCK must be 1 (conftest.py) so no MP call is made"


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def tio2(**overrides) -> Intent:
    """Anatase TiO2 by formula, defaulting to the conventional cell (12 sites)."""
    source = overrides.pop("source", None) or Source(kind="formula", value="TiO2")
    return Intent(source=source, **overrides)


@pytest.fixture(scope="module")
def base() -> Structure:
    """The 12-site conventional anatase cell: Ti4 O8."""
    structure = builder.build(tio2()).structure
    assert structure.num_sites == 12
    assert structure.composition.get_el_amt_dict() == {"Ti": 4, "O": 8}
    return structure


def counts(structure: Structure) -> dict[str, float]:
    """Element -> amount, e.g. ``{"Ti": 3, "Nb": 1, "O": 8}``."""
    return structure.composition.get_el_amt_dict()


def fingerprint(structure: Structure) -> tuple:
    """Order-sensitive (symbol, frac_coords) tuple for exact comparisons."""
    return tuple(
        (site.specie.symbol, tuple(float(c) for c in site.frac_coords))
        for site in structure
    )


def assert_untouched(structure: Structure, before: Structure) -> None:
    """The input structure is byte-for-byte what it was before an op ran."""
    assert structure.num_sites == before.num_sites
    assert np.array_equal(structure.frac_coords, before.frac_coords)
    assert np.array_equal(structure.lattice.matrix, before.lattice.matrix)
    assert fingerprint(structure) == fingerprint(before)


# --------------------------------------------------------------------------------------
# substitute (AGENTS.md §5.5)
# --------------------------------------------------------------------------------------


def test_substitute_count_changes_composition(base: Structure):
    result = builder.apply_operation(
        base,
        SubstituteOp(op="substitute", from_el="Ti", to_el="Nb", count=1),
        random.Random(1),
    )
    assert counts(result) == {"Ti": 3, "Nb": 1, "O": 8}
    assert result.num_sites == 12
    two = builder.apply_operation(
        base,
        SubstituteOp(op="substitute", from_el="Ti", to_el="Nb", count=2),
        random.Random(1),
    )
    assert counts(two) == {"Ti": 2, "Nb": 2, "O": 8}


@pytest.mark.parametrize(
    "fraction, expected_nb",
    [(0.25, 1), (0.5, 2), (0.1, 1)],  # 0.1*4 = 0.4 -> rounds to 0 -> clamped to 1
    ids=["quarter", "half", "clamped-to-one"],
)
def test_substitute_fraction_variants(base: Structure, fraction, expected_nb):
    result = builder.apply_operation(
        base,
        SubstituteOp(op="substitute", from_el="Ti", to_el="Nb", fraction=fraction),
        random.Random(1),
    )
    assert counts(result) == {"Ti": 4 - expected_nb, "Nb": expected_nb, "O": 8}


def test_substitute_does_not_move_atoms(base: Structure):
    result = builder.apply_operation(
        base,
        SubstituteOp(op="substitute", from_el="Ti", to_el="Nb", count=2),
        random.Random(1),
    )
    # Replacing a species keeps every coordinate exactly where it was.
    assert np.array_equal(result.frac_coords, base.frac_coords)
    assert np.array_equal(result.lattice.matrix, base.lattice.matrix)


def test_substitute_count_exceeds_available_sites(base: Structure):
    with pytest.raises(ValueError, match="only 4 present"):
        builder.apply_operation(
            base,
            SubstituteOp(op="substitute", from_el="Ti", to_el="Nb", count=5),
            random.Random(1),
        )


def test_substitute_missing_element(base: Structure):
    with pytest.raises(ValueError, match="no Fe sites present"):
        builder.apply_operation(
            base,
            SubstituteOp(op="substitute", from_el="Fe", to_el="Nb", count=1),
            random.Random(1),
        )


# --------------------------------------------------------------------------------------
# vacancy (AGENTS.md §5.5)
# --------------------------------------------------------------------------------------


def test_vacancy_count_reduces_atom_count(base: Structure):
    result = builder.apply_operation(
        base, VacancyOp(op="vacancy", element="O", count=1), random.Random(1)
    )
    assert result.num_sites == 11
    assert counts(result) == {"Ti": 4, "O": 7}
    three = builder.apply_operation(
        base, VacancyOp(op="vacancy", element="O", count=3), random.Random(1)
    )
    assert three.num_sites == 9
    assert counts(three) == {"Ti": 4, "O": 5}


def test_vacancy_fraction(base: Structure):
    # 0.25 * 8 O = 2 vacancies.
    result = builder.apply_operation(
        base, VacancyOp(op="vacancy", element="O", fraction=0.25), random.Random(1)
    )
    assert result.num_sites == 10
    assert counts(result) == {"Ti": 4, "O": 6}


def test_vacancy_fraction_clamped_below_total():
    # Primitive cell: Ti2 O4. 0.75 * 2 Ti rounds to 2, but a fraction must
    # leave at least one Ti -> clamped to 1.
    primitive = builder.build(tio2(cell="primitive")).structure
    assert primitive.num_sites == 6
    result = builder.apply_operation(
        primitive, VacancyOp(op="vacancy", element="Ti", fraction=0.75), random.Random(1)
    )
    assert counts(result) == {"Ti": 1, "O": 4}
    assert result.num_sites == 5


def test_vacancy_fraction_on_one_site_element_rejected():
    # Substitute 3 of 4 Ti -> Nb first, leaving exactly one Ti site; a
    # fraction-based vacancy on it must be rejected, not empty the sublattice.
    with pytest.raises(ValueError, match="count=1"):
        builder.build(
            tio2(
                operations=[
                    SubstituteOp(op="substitute", from_el="Ti", to_el="Nb", count=3),
                    VacancyOp(op="vacancy", element="Ti", fraction=0.5),
                ]
            ),
            seed=3,
        )


def test_vacancy_count_exceeds_available_sites(base: Structure):
    with pytest.raises(ValueError, match="only 8 present"):
        builder.apply_operation(
            base, VacancyOp(op="vacancy", element="O", count=9), random.Random(1)
        )


def test_vacancy_missing_element(base: Structure):
    with pytest.raises(ValueError, match="no Fe sites present"):
        builder.apply_operation(
            base, VacancyOp(op="vacancy", element="Fe", count=1), random.Random(1)
        )


def test_vacancy_keeps_survivor_positions(base: Structure):
    result = builder.apply_operation(
        base, VacancyOp(op="vacancy", element="O", count=2), random.Random(1)
    )
    original = {tuple(np.round(row, 6)) for row in base.frac_coords}
    for row in result.frac_coords:
        assert tuple(np.round(row, 6)) in original


# --------------------------------------------------------------------------------------
# interstitial (AGENTS.md §5.5)
# --------------------------------------------------------------------------------------


def test_interstitial_count_increases_atom_count(base: Structure):
    result = builder.apply_operation(
        base, InterstitialOp(op="interstitial", element="Li", count=1), random.Random(1)
    )
    assert result.num_sites == 13
    assert counts(result) == {"Ti": 4, "O": 8, "Li": 1}
    two = builder.apply_operation(
        base, InterstitialOp(op="interstitial", element="Li", count=2), random.Random(1)
    )
    assert two.num_sites == 14
    assert counts(two) == {"Ti": 4, "O": 8, "Li": 2}


def test_interstitial_fraction(base: Structure):
    # 0.25 * 12 sites = 3 insertions.
    result = builder.apply_operation(
        base,
        InterstitialOp(op="interstitial", element="Li", fraction=0.25),
        random.Random(1),
    )
    assert result.num_sites == 15
    assert counts(result) == {"Ti": 4, "O": 8, "Li": 3}


def test_interstitial_fraction_clamped_to_one(base: Structure):
    # 0.04 * 12 = 0.48 -> rounds to 0 -> clamped to 1 insertion.
    result = builder.apply_operation(
        base,
        InterstitialOp(op="interstitial", element="Li", fraction=0.04),
        random.Random(1),
    )
    assert result.num_sites == 13
    assert counts(result) == {"Ti": 4, "O": 8, "Li": 1}


def test_interstitial_clears_validator_minimum_distance(base: Structure):
    result = builder.apply_operation(
        base, InterstitialOp(op="interstitial", element="Li", count=2), random.Random(1)
    )
    distances = result.distance_matrix.copy()
    np.fill_diagonal(distances, np.inf)
    # Voronoi generation guarantees >= 0.9 A from every atom (including the
    # other insertion), comfortably above the validator's 0.7 A hard minimum.
    assert distances.min() > 0.7


def test_interstitial_of_existing_element(base: Structure):
    result = builder.apply_operation(
        base, InterstitialOp(op="interstitial", element="O", count=1), random.Random(1)
    )
    assert result.num_sites == 13
    assert counts(result) == {"Ti": 4, "O": 9}


def test_interstitial_leaves_plain_species(base: Structure):
    # The VoronoiInterstitialGenerator decorates structures it is handed with
    # guessed oxidation states in place; the builder must shield both its
    # input and its output from that.
    result = builder.apply_operation(
        base, InterstitialOp(op="interstitial", element="Li", count=1), random.Random(1)
    )
    assert all(isinstance(site.specie, Element) for site in result)
    assert all(isinstance(site.specie, Element) for site in base)


def test_interstitial_requires_defects_package(base: Structure, monkeypatch):
    monkeypatch.setattr(builder, "_HAVE_INTERSTITIAL_GENERATOR", False)
    with pytest.raises(RuntimeError, match="pymatgen-analysis-defects"):
        builder.apply_operation(
            base,
            InterstitialOp(op="interstitial", element="Li", count=1),
            random.Random(1),
        )


# --------------------------------------------------------------------------------------
# Seed reproducibility (AGENTS.md §4: "fixed seed returned in the response")
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "op",
    [
        SubstituteOp(op="substitute", from_el="Ti", to_el="Nb", count=2),
        VacancyOp(op="vacancy", element="O", count=3),
        InterstitialOp(op="interstitial", element="Li", count=1),
    ],
    ids=["substitute", "vacancy", "interstitial"],
)
def test_same_seed_same_result(base: Structure, op):
    first = builder.apply_operation(base, op, random.Random(1234))
    second = builder.apply_operation(base, op, random.Random(1234))
    assert fingerprint(first) == fingerprint(second)


def test_build_defect_chain_reproducible_with_seed():
    intent = tio2(
        operations=[
            SubstituteOp(op="substitute", from_el="Ti", to_el="Nb", count=1),
            VacancyOp(op="vacancy", element="O", count=1),
            InterstitialOp(op="interstitial", element="Li", count=1),
        ]
    )
    out = builder.build(intent, seed=7)
    assert out.seed == 7
    assert counts(out.structure) == {"Ti": 3, "Nb": 1, "O": 7, "Li": 1}
    assert out.structure.num_sites == 12
    again = builder.build(intent, seed=7)
    assert fingerprint(again.structure) == fingerprint(out.structure)


def test_different_seeds_pick_different_substitute_sites():
    # 3x3x1 supercell: 36 Ti sites, 18 doped -> a collision between two seeds
    # would need the same 18-of-36 subset (~1e-10), so this cannot flake.
    big = builder.build(
        tio2(operations=[SupercellOp(op="supercell", scaling=[3, 3, 1])])
    ).structure
    assert big.num_sites == 108
    op = SubstituteOp(op="substitute", from_el="Ti", to_el="Nb", count=18)
    first = builder.apply_operation(big, op, random.Random(101))
    second = builder.apply_operation(big, op, random.Random(202))
    assert counts(first) == counts(second) == {"Ti": 18, "Nb": 18, "O": 72}
    # Substitution never moves atoms, so the coordinates are identical by
    # construction; what the seed changes is *which* sites carry Nb.
    assert np.array_equal(first.frac_coords, second.frac_coords)
    assert fingerprint(first) != fingerprint(second)


def test_different_seeds_pick_different_vacancy_sites():
    # 3x3x1 supercell: 72 O sites, 36 removed; collision odds ~1e-20.
    big = builder.build(
        tio2(operations=[SupercellOp(op="supercell", scaling=[3, 3, 1])])
    ).structure
    op = VacancyOp(op="vacancy", element="O", count=36)
    first = builder.apply_operation(big, op, random.Random(101))
    second = builder.apply_operation(big, op, random.Random(202))
    assert first.num_sites == second.num_sites == 72
    assert fingerprint(first) != fingerprint(second)


# --------------------------------------------------------------------------------------
# Purity: (Structure, OpSpec, rng) -> Structure never mutates its input
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "op",
    [
        SubstituteOp(op="substitute", from_el="Ti", to_el="Nb", count=1),
        VacancyOp(op="vacancy", element="O", count=2),
        InterstitialOp(op="interstitial", element="Li", count=1),
    ],
    ids=["substitute", "vacancy", "interstitial"],
)
def test_defect_ops_are_pure(base: Structure, op):
    before = base.copy()
    result = builder.apply_operation(base, op, random.Random(5))
    assert_untouched(base, before)
    # No shared coordinate memory either: corrupting the result's coordinates
    # must not bleed into the input.
    result.frac_coords[:] = 0.0
    assert_untouched(base, before)


# --------------------------------------------------------------------------------------
# Order and dispatch
# --------------------------------------------------------------------------------------


def test_ops_run_in_list_order_supercell_before_substitute():
    # Substitute 2 Ti then quadruple the cell: every doped site replicates.
    # Supercell then substitute 2: only 2 doped sites in total.
    before_supercell = builder.build(
        tio2(
            operations=[
                SubstituteOp(op="substitute", from_el="Ti", to_el="Nb", count=2),
                SupercellOp(op="supercell", scaling=[2, 2, 1]),
            ]
        ),
        seed=11,
    )
    after_supercell = builder.build(
        tio2(
            operations=[
                SupercellOp(op="supercell", scaling=[2, 2, 1]),
                SubstituteOp(op="substitute", from_el="Ti", to_el="Nb", count=2),
            ]
        ),
        seed=11,
    )
    assert counts(before_supercell.structure) == {"Ti": 8, "Nb": 8, "O": 32}
    assert counts(after_supercell.structure) == {"Ti": 14, "Nb": 2, "O": 32}


def test_apply_operation_accepts_raw_op_dict(base: Structure):
    result = builder.apply_operation(
        base,
        {"op": "vacancy", "element": "O", "count": 1},
        random.Random(0),
    )
    assert result.num_sites == 11
    assert counts(result) == {"Ti": 4, "O": 7}
