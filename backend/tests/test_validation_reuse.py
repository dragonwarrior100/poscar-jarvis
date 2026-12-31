"""Repeated candidates still get independent geometric and chemical checks."""

from unittest.mock import PropertyMock, patch

import numpy as np
from pymatgen.core import Composition, Lattice, Structure

from app import validate


def test_exact_geometry_is_reusable_but_element_specific_checks_are_fresh() -> None:
    cache = validate.CheckCache()
    pts = [[0, 0, 0], [0.125, 0, 0]]
    cell = Lattice.cubic(8)
    small = Structure(cell, ["H", "H"], pts)
    large = Structure(cell, ["Ni", "Ni"], pts)
    independent = validate.run_checks(large)
    with patch.object(
        Structure, "distance_matrix", new_callable=PropertyMock
    ) as distances:
        distances.return_value = np.array([[0.0, 1.0], [1.0, 0.0]])
        assert not any(
            c.code == "E001" for c in validate.run_checks(small, cache=cache)
        )
        mixed = validate.run_checks(large, cache=cache)
        assert mixed == independent
        assert {"E001", "W107"} <= {c.code for c in mixed}
        distances.assert_called_once()
    # A new result must not alias the previous caller's mutable finding.
    next(c.atoms for c in mixed if c.code == "E001").clear()
    assert validate.run_checks(large, cache=cache) == independent


def test_mutable_structure_and_periodic_cell_changes_invalidate_contacts() -> None:
    cache = validate.CheckCache()
    s = Structure(Lattice.cubic(10), ["H", "H"], [[0, 0, 0], [0.8, 0, 0]])
    assert all(c.code != "E001" for c in validate.run_checks(s, cache=cache))
    s.translate_sites([1], [0.15, 0, 0])
    shifted = validate.run_checks(s, cache=cache)
    assert shifted == validate.run_checks(s)
    assert any(c.code == "E001" for c in shifted)
    # One ULP of motion must not collapse to rounded coordinates.
    s[1].frac_coords[0] = np.nextafter(s[1].frac_coords[0], 1)
    moved = validate.run_checks(s, cache=cache)
    assert moved == validate.run_checks(s) and moved != shifted
    s.lattice = Lattice.cubic(20)
    assert all(c.code != "E001" for c in validate.run_checks(s, cache=cache))
    s.lattice = Lattice.cubic(10)
    assert any(c.code == "E001" for c in validate.run_checks(s, cache=cache))
    s.lattice = Lattice.cubic(10, pbc=(False, True, True))
    changed = validate.run_checks(s, cache=cache)
    assert changed == validate.run_checks(s)
    assert all(c.code != "E001" for c in changed)


def test_reference_bonds_use_one_pair_matrix_even_with_cached_neighbors() -> None:
    s = Structure(
        Lattice.cubic(15), ["O", "H", "H"], [[0, 0, 0], [0.07, 0, 0], [0, 0.06, 0]]
    )
    ref = {"O-H": 1.3, "H-H": 1.1}
    cache = validate.CheckCache()
    validate.run_checks(s, cache=cache)
    actual = s.distance_matrix
    with patch.object(
        Structure, "distance_matrix", new_callable=PropertyMock
    ) as distances:
        distances.return_value = actual
        checks = validate.run_checks(s, molecule_reference=ref, cache=cache)
        distances.assert_called_once()
    assert checks == validate.run_checks(s, molecule_reference=ref)
    assert len([c for c in checks if c.code == "W105"]) == 2


def test_oxide_polarity_and_charge_share_guess_until_composition_changes() -> None:
    cache = validate.CheckCache()
    s = Structure(
        Lattice.tetragonal(4, 25),
        ["Li", "Ni", "O", "O"],
        [[0, 0, 0.4], [0.5, 0.5, 0.47], [0, 0, 0.5], [0.5, 0, 0.55]],
    )
    slab = (True, True, False)
    independent = validate.run_checks(s, periodic=slab)
    assert any(c.code == "W103" for c in independent)
    assert any(c.code == "I900" and "Ni(+3)" in c.message for c in independent)
    with patch.object(
        validate, "_guess_charges", wraps=validate._guess_charges
    ) as guess:
        assert validate.run_checks(s, periodic=slab, cache=cache) == independent
        s.translate_sites([1], [0, 0, 0.01])
        displaced = validate.run_checks(s, periodic=slab, cache=cache)
        assert guess.call_count == 1
        s[1] = "Co"
        changed = validate.run_checks(s, periodic=slab, cache=cache)
        assert guess.call_count == 2
    assert changed == validate.run_checks(s, periodic=slab)
    assert displaced != changed


def test_transient_guess_failure_can_recover() -> None:
    cell = Structure(Lattice.cubic(4), ["Mg", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    cache = validate.CheckCache()
    with patch.object(Composition, "oxi_state_guesses", side_effect=ValueError):
        failed = validate.run_checks(cell, cache=cache)
    assert any("no charge-neutral guess" in c.message for c in failed)
    assert any("Mg(+2)" in c.message for c in validate.run_checks(cell, cache=cache))
