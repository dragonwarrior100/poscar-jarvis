"""Oxidation-state pruning must leave the reported guess unchanged."""

from unittest.mock import patch

import pytest
from pymatgen.core import Composition, Lattice, Structure

from app.validate import _oxi_state_charges, _oxi_state_guess_info


def _sample(formula: str) -> Structure:
    species = [
        element
        for element, count in Composition(formula).items()
        for _ in range(int(count))
    ]
    positions = [(i / len(species), 0, 0) for i in range(len(species))]
    return Structure(Lattice.cubic(3 * len(species)), species, positions)


@pytest.mark.parametrize(
    "formula",
    [
        "Ni32",  # pymatgen gives a neutral unary material even for a cation
        "Fe9Ni7Zn5Cr11",
        "PtAu",  # fallback to common states
        "OF2",  # all candidates negative
        "Fe3O4",  # mixed valence
        "LiNiO2",
        "NaCl2",  # mixed signs alone do not guarantee charge neutrality
        "PtO2",
        "SiO2",
    ],
)
def test_guesses_match_pymatgen(formula: str) -> None:
    structure = _sample(formula)
    reference = structure.composition.reduced_composition.oxi_state_guesses()
    assert _oxi_state_charges(structure) == (reference[0] if reference else None)
    if reference:
        pairs = " ".join(f"{el}({v:+g})" for el, v in sorted(reference[0].items()))
        expected = f"oxidation-state guess (info only): {pairs}"
    else:
        expected = "oxidation states: no charge-neutral guess found (info only)"
    assert _oxi_state_guess_info(structure) == expected


def test_alloy_avoids_combinatorial_search() -> None:
    alloy = _sample("Fe9Ni7Zn5Cr11")
    with patch.object(Composition, "oxi_state_guesses") as search:
        assert _oxi_state_charges(alloy) is None
        assert "no charge-neutral guess" in _oxi_state_guess_info(alloy)
        search.assert_not_called()
