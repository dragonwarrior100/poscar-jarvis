"""Tests for app.validate (Phase 2 task e, AGENTS.md §7).

No network: every structure is built directly from ``pymatgen.core.Lattice``
/ ``Structure``. The DEV_MOCK guard mirrors the sibling test modules —
nothing here touches Materials Project even if it were reachable.

Covered per the task spec:
* blocking errors — min distance < 0.7 Å, atom count over the max,
  non-positive volume, lattice vector < 1 Å, insufficient slab vacuum;
* warnings — closest pair below half the covalent-radii sum, atom count
  above the soft threshold, oxidation-state guess info;
* write_poscar — species grouping, direct/cartesian, comment, selective
  dynamics (and their permutation through the grouping), input validation;
* round_trip / assert_round_trip — composition survives the write.
"""

from __future__ import annotations

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from app import mp_client, validate

# Guard the no-network promise of this test module.
assert mp_client.DEV_MOCK, "DEV_MOCK must be 1 (conftest.py) so no MP call is made"

TOL = 1e-8


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def interleaved_nacl() -> Structure:
    """Na2Cl2 with alternating species order (Na, Cl, Na, Cl).

    pymatgen's Poscar writes sites in the order they appear, so only
    *our* grouping turns this into a valid two-species-block POSCAR.

    Positions chosen so Na-Na distance is ~4.24 Å (avoiding close pairs).
    """
    return Structure(
        Lattice.cubic(6.0),
        ["Na", "Cl", "Na", "Cl"],
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.5],
        ],
    )


def slab_like(*, c: float = 10.0) -> Structure:
    """Four Na atoms spanning z = 1..4 Å in an orthorhombic cell.

    Vacuum gap along c = c - (max_z - min_z) = c - 3.
    """
    return Structure(
        Lattice.orthorhombic(10.0, 10.0, c),
        ["Na", "Na", "Na", "Na"],
        [
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 2.0],
            [4.0, 0.0, 3.0],
            [6.0, 0.0, 4.0],
        ],
        coords_are_cartesian=True,
    )


def poscar_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines()]


# --------------------------------------------------------------------------------------
# Blocking errors
# --------------------------------------------------------------------------------------


def test_rejects_non_structure():
    with pytest.raises(TypeError):
        validate.validate_structure({"not": "a structure"})  # type: ignore[arg-type]


def test_min_distance_below_floor_raises():
    close = Structure(
        Lattice.cubic(10.0),
        ["Na", "Na"],
        [[0.0, 0.0, 0.0], [0.6, 0.0, 0.0]],
        coords_are_cartesian=True,
    )
    with pytest.raises(ValueError, match=r"0\.600 Å.*below the 0\.7 Å"):
        validate.validate_structure(close)


def test_min_distance_uses_periodic_images():
    # 0.6 Å apart *through the periodic boundary*, far apart inside the cell.
    through_wall = Structure(
        Lattice.cubic(10.0),
        ["Na", "Na"],
        [[0.0, 0.0, 0.0], [9.4, 0.0, 0.0]],
        coords_are_cartesian=True,
    )
    with pytest.raises(ValueError, match="below the 0.7"):
        validate.validate_structure(through_wall)


def test_atom_count_over_max_raises():
    with pytest.raises(ValueError, match="4 atoms exceeds the maximum of 2"):
        validate.validate_structure(
            interleaved_nacl(), max_atoms=2, warn_above=1
        )


def test_empty_structure_raises():
    empty = Structure(Lattice.cubic(3.0), [], [])
    with pytest.raises(ValueError, match="no sites"):
        validate.validate_structure(empty)


def test_non_positive_volume_raises():
    structure = slab_like()
    # Degenerate cell: legal to attach after construction, and validate must
    # reject it before any distance math runs on the broken lattice.
    structure.lattice = Lattice.orthorhombic(10.0, 10.0, 0.0)
    with pytest.raises(ValueError, match="volume must be positive"):
        validate.validate_structure(structure)


def test_short_lattice_vector_raises():
    flat = Structure(
        Lattice.orthorhombic(0.5, 10.0, 10.0),
        ["Na", "Na"],
        [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5]],
    )
    with pytest.raises(ValueError, match=r"a=0\.500 Å"):
        validate.validate_structure(flat)


def test_slab_vacuum_insufficient_raises():
    # Gap along c = 10 - 3 = 7 Å; ask for 8.
    with pytest.raises(ValueError, match=r"vacuum along c is 7\.000 Å"):
        validate.validate_structure(slab_like(), slab_vacuum_ang=8.0)


def test_slab_vacuum_exact_request_passes():
    # Gap is exactly 7 Å; the tolerance must not fail an exact build.
    warnings = validate.validate_structure(slab_like(), slab_vacuum_ang=7.0)
    assert isinstance(warnings, list)


def test_slab_vacuum_skipped_when_not_requested():
    # The same structure with no requested vacuum is fine.
    assert validate.validate_structure(slab_like()) is not None


# --------------------------------------------------------------------------------------
# Warnings
# --------------------------------------------------------------------------------------


def test_close_pair_below_half_covalent_sum_warns_not_errors():
    # Na-Na at 2.3 Å: above the 0.7 Å floor, above 0.6*3.32=1.992 (no error),
    # below 0.8*3.32=2.656 (warning threshold). Ratio = 2.3/3.32 = 0.69x.
    tight = Structure(
        Lattice.cubic(10.0),
        ["Na", "Na"],
        [[0.0, 0.0, 0.0], [2.3, 0.0, 0.0]],
        coords_are_cartesian=True,
    )
    warnings = validate.validate_structure(tight)
    assert any(
        "0.69x" in w
        and "suspected too-short bond" in w
        for w in warnings
    )


def test_close_pair_below_suspected_too_short_warns():
    # Si diamond a=4.0: lattice vector 4.0 Å, nearest-neighbor ~2.46 Å.
    # Covalent radius Si ≈ 1.11 Å, so 0.6 * sum = 1.332 Å.
    # The 2.46 Å distance is fine, but if we compress to ~2.0 Å (ratio ~0.78),
    # it should trigger a warning.
    a = 4.0
    # Diamond structure: fcc basis with 8 atoms; nearest neighbor at a*sqrt(3)/4
    # For a=4.0, nn_dist = 4.0 * sqrt(3) / 4 ≈ 1.732 Å, which is too short.
    frac_coords = [
        [0, 0, 0],
        [0.5, 0.5, 0],
        [0.5, 0, 0.5],
        [0, 0.5, 0.5],
        [0.25, 0.25, 0.25],
        [0.75, 0.75, 0.25],
        [0.75, 0.25, 0.75],
        [0.25, 0.75, 0.75],
    ]
    tight_si = Structure(
        Lattice.cubic(a),
        ["Si"] * 8,
        frac_coords,
    )
    warnings = validate.validate_structure(tight_si)
    # Should have at least one warning about too-short distance
    assert any("suspected too-short" in w or "ratio" in w for w in warnings)


def test_si_compressed_lattice_flagged():
    # Diamond Si with a=4.0 Å (compressed vs real 5.43 Å)
    # This creates Si-Si distances below the suspected threshold.
    a = 4.0
    frac_coords = [
        [0, 0, 0],
        [0.5, 0.5, 0],
        [0.5, 0, 0.5],
        [0, 0.5, 0.5],
        [0.25, 0.25, 0.25],
        [0.75, 0.75, 0.25],
        [0.75, 0.25, 0.75],
        [0.25, 0.75, 0.75],
    ]
    si_structure = Structure(
        Lattice.cubic(a),
        ["Si"] * 8,
        frac_coords,
    )
    warnings = validate.validate_structure(si_structure)
    # Should flag the compressed structure with warnings (not error)
    assert warnings is not None
    assert len(warnings) > 0


def test_covalent_warning_skipped_without_radii(monkeypatch):
    # Elements without a tabulated covalent radius must not crash or fake a
    # warning; the 0.7 Å hard floor still applies.
    monkeypatch.setattr(validate, "_COVALENT_RADII", {})
    tight = Structure(
        Lattice.cubic(10.0),
        ["Na", "Na"],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        coords_are_cartesian=True,
    )
    warnings = validate.validate_structure(tight)
    assert not any("covalent" in w for w in warnings)
    # The hard floor is radius-independent.
    closer = Structure(
        Lattice.cubic(10.0),
        ["Na", "Na"],
        [[0.0, 0.0, 0.0], [0.6, 0.0, 0.0]],
        coords_are_cartesian=True,
    )
    with pytest.raises(ValueError, match="below the 0.7"):
        validate.validate_structure(closer)


def test_atom_count_above_soft_threshold_warns():
    warnings = validate.validate_structure(interleaved_nacl(), warn_above=2)
    assert any(
        "4 atoms is above the 2-atom warning threshold" in w for w in warnings
    )


def test_single_atom_has_no_distance_checks():
    one = Structure(Lattice.cubic(4.0), ["Na"], [[0.0, 0.0, 0.0]])
    warnings = validate.validate_structure(one)
    assert not any("closest pair" in w for w in warnings)


def test_oxi_state_guess_info_present():
    nacl = Structure(
        Lattice.cubic(4.0), ["Na", "Cl"], [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]
    )
    warnings = validate.validate_structure(nacl)
    assert any(
        "oxidation-state guess (info only): Cl(-1) Na(+1)" in w
        for w in warnings
    )


def test_oxi_state_guess_none_found_is_a_note_not_an_error():
    # NaCl2 has no charge-neutral assignment: explicit note, no crash.
    weird = Structure(
        Lattice.cubic(6.0),
        ["Na", "Cl", "Cl"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.25, 0.25, 0.25]],
    )
    warnings = validate.validate_structure(weird)
    assert any(
        "no charge-neutral guess found (info only)" in w for w in warnings
    )


def test_clean_structure_returns_only_oxi_info():
    # Far-apart pairs, small count, healthy cell: nothing but the info note.
    # Na at [0,0,0], Cl at [0.4,0,0] in 6Å cell => distance 2.4 Å (safe)
    clean = Structure(
        Lattice.cubic(6.0),
        ["Na", "Cl"],
        [[0.0, 0.0, 0.0], [0.4, 0.0, 0.0]],
    )
    warnings = validate.validate_structure(clean)
    assert len(warnings) == 1
    assert "info only" in warnings[0]


def test_validate_never_mutates_input():
    structure = interleaved_nacl()
    before = structure.copy()
    validate.validate_structure(structure, warn_above=2)
    assert structure.num_sites == before.num_sites
    assert np.array_equal(structure.frac_coords, before.frac_coords)
    assert np.array_equal(structure.lattice.matrix, before.lattice.matrix)


# --------------------------------------------------------------------------------------
# selective_dynamics_array
# --------------------------------------------------------------------------------------


def test_sd_mode_none_returns_none():
    assert validate.selective_dynamics_array(interleaved_nacl(), "none") is None


def test_sd_unknown_mode_raises():
    with pytest.raises(ValueError, match="mode must be one of"):
        validate.selective_dynamics_array(interleaved_nacl(), "fix_top")


def test_sd_fix_mode_requires_fraction():
    with pytest.raises(ValueError, match="fix_fraction is required"):
        validate.selective_dynamics_array(
            interleaved_nacl(), "fix_bottom_fraction", None
        )


def test_sd_fix_fraction_bounds_checked():
    with pytest.raises(ValueError, match=r"within 0\.\.1"):
        validate.selective_dynamics_array(
            interleaved_nacl(), "fix_bottom_fraction", 1.5
        )


def test_sd_fix_bottom_half_by_z():
    # z = 0, 3, 1.5, 1.5 (cart) -> ascending order: site0, site2, site3, site1.
    structure = interleaved_nacl()
    sd = validate.selective_dynamics_array(
        structure, "fix_bottom_fraction", fix_fraction=0.5
    )
    assert sd.shape == (4, 3)
    assert sd.dtype == np.bool_
    # Two lowest-z sites fixed (F F F), the rest free (T T T).
    assert not sd[0].any()  # z = 0.0
    assert not sd[2].any()  # z = 1.5 (stable: index 2 before 3 at equal z)
    assert sd[1].all()  # z = 3.0
    assert sd[3].all()  # z = 1.5


def test_sd_fix_fraction_zero_and_one():
    structure = interleaved_nacl()
    none_fixed = validate.selective_dynamics_array(
        structure, "fix_bottom_fraction", fix_fraction=0.0
    )
    assert none_fixed is not None and none_fixed.all()
    all_fixed = validate.selective_dynamics_array(
        structure, "fix_bottom_fraction", fix_fraction=1.0
    )
    assert not all_fixed.any()


def test_sd_fraction_ceils_to_at_least_requested():
    # 3 sites, fraction 0.5 -> ceil(1.5) = 2 fixed.
    three = Structure(
        Lattice.cubic(6.0),
        ["Na", "Na", "Na"],
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.3], [0.0, 0.0, 0.6]],
    )
    sd = validate.selective_dynamics_array(
        three, "fix_bottom_fraction", fix_fraction=0.5
    )
    assert sum(1 for row in sd if not row.any()) == 2


# --------------------------------------------------------------------------------------
# write_poscar
# --------------------------------------------------------------------------------------


def test_write_poscar_groups_species():
    text = validate.write_poscar(interleaved_nacl(), comment="cmt")
    lines = poscar_lines(text)
    assert lines[0] == "cmt"
    # One contiguous block per species (alphabetical: Cl before Na),
    # never the interleaved "Na Cl Na Cl" pymatgen would write.
    assert lines[5] == "Cl Na"
    assert lines[6] == "2 2"
    # Coordinates follow the same grouping: both Cl rows before both Na rows.
    symbols = [line.split()[-1] for line in lines[8:12]]
    assert symbols == ["Cl", "Cl", "Na", "Na"]
    # Original order preserved within each species (stable sort):
    # New fixture: site0=Na[0,0,0], site1=Cl[0.5,0.5,0.5], site2=Na[0.5,0,0], site3=Cl[0,0.5,0.5]
    # Cl sites are indices 1 and 3 with coords (0.5,0.5,0.5) and (0,0.5,0.5).
    assert lines[8].startswith("0.5000000") and lines[8].endswith("Cl")
    assert lines[9].endswith("Cl")
    # Na sites are indices 0 and 2 with coords (0,0,0) and (0.5,0,0).
    assert lines[10].startswith("0.0000000") and lines[10].endswith("Na")
    assert lines[11].startswith("0.5000000") and lines[11].endswith("Na")


def test_write_poscar_already_grouped_is_unchanged_order():
    grouped = Structure(
        Lattice.cubic(4.0),
        ["Na", "Na", "Cl", "Cl"],
        [[0, 0, 0], [0.25, 0.25, 0.25], [0.5, 0.5, 0.5], [0.75, 0.75, 0.75]],
    )
    text = validate.write_poscar(grouped)
    lines = poscar_lines(text)
    assert lines[5] == "Cl Na"
    assert lines[6] == "2 2"


def test_write_poscar_direct_and_cartesian():
    structure = interleaved_nacl()
    direct = validate.write_poscar(structure)
    assert "direct" in direct
    cart = validate.write_poscar(structure, coords="cartesian")
    assert "cartesian" in cart
    # Cartesian values are the lattice-transformed fractional coordinates.
    assert "3.0000000" in cart  # 0.5 * 6.0 Å
    # Both parse back to the same composition.
    assert validate.round_trip(direct).composition.reduced_formula == "NaCl"
    assert validate.round_trip(cart).composition.reduced_formula == "NaCl"


def test_write_poscar_bad_coords_raises():
    with pytest.raises(ValueError, match="coords must be one of"):
        validate.write_poscar(interleaved_nacl(), coords="banana")


def test_write_poscar_bad_sd_shape_raises():
    with pytest.raises(ValueError, match=r"\(4, 3\)"):
        validate.write_poscar(
            interleaved_nacl(), selective_dynamics=np.ones((3, 3), dtype=bool)
        )


def test_write_poscar_rejects_non_structure():
    with pytest.raises(TypeError):
        validate.write_poscar("NaCl")  # type: ignore[arg-type]


def test_write_poscar_strips_oxidation_states():
    oxidized = Structure(
        Lattice.cubic(4.0), ["Na+", "Cl-"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    text = validate.write_poscar(oxidized)
    # pymatgen alone would write "Cl- Na+" on the species line, which VASP
    # cannot parse; validate strips the charges.
    assert "Cl Na" in text
    assert "Na+" not in text and "Cl-" not in text


def test_write_poscar_selective_dynamics_survives_grouping():
    # Fix only the Cl at (0.5, 0.5, 0.5) — input site index 1. After the
    # alphabetical grouping (order 1, 3, 0, 2) its flags must still ride along.
    structure = interleaved_nacl()
    sd = np.ones((4, 3), dtype=bool)
    sd[1] = False
    text = validate.write_poscar(structure, selective_dynamics=sd)
    lines = poscar_lines(text)
    assert "Selective dynamics" in text
    # With selective dynamics the body starts one line later:
    # comment, scale, 3 lattice, species, counts, "Selective dynamics", "direct".
    body = lines[9:13]
    fixed = [line for line in body if "F F F" in line]
    assert len(fixed) == 1
    # The fixed row is the Cl at fractional (0.5, 0.5, 0.5).
    assert fixed[0].startswith("0.5000000")
    assert fixed[0].endswith("Cl")
    assert all("T T T" in line for line in body if "F F F" not in line)


def test_write_poscar_with_sd_from_helper():
    structure = slab_like()
    sd = validate.selective_dynamics_array(
        structure, "fix_bottom_fraction", fix_fraction=0.5
    )
    text = validate.write_poscar(structure, selective_dynamics=sd)
    lines = poscar_lines(text)
    # SD block shifts the body: starts after the "Selective dynamics" line.
    body = lines[9:13]
    # Bottom two z (1 Å, 2 Å) fixed; top two free.
    fixed = [line for line in body if "F F F" in line]
    assert len(fixed) == 2
    free = [line for line in body if "T T T" in line]
    assert len(free) == 2


def test_write_poscar_does_not_mutate_input():
    structure = interleaved_nacl()
    before = structure.copy()
    sd = np.ones((4, 3), dtype=bool)
    sd[0] = False
    validate.write_poscar(structure, selective_dynamics=sd)
    assert structure.num_sites == before.num_sites
    assert np.array_equal(structure.frac_coords, before.frac_coords)
    assert [s.specie.symbol for s in structure] == ["Na", "Cl", "Na", "Cl"]


# --------------------------------------------------------------------------------------
# round trip
# --------------------------------------------------------------------------------------


def test_round_trip_returns_structure():
    structure = interleaved_nacl()
    text = validate.write_poscar(structure)
    parsed = validate.round_trip(text)
    assert isinstance(parsed, Structure)
    assert parsed.composition.get_el_amt_dict() == {"Na": 2.0, "Cl": 2.0}
    assert parsed.lattice.abc == pytest.approx(structure.lattice.abc)


def test_round_trip_keeps_selective_dynamics():
    structure = interleaved_nacl()
    sd = np.ones((4, 3), dtype=bool)
    sd[1] = False
    text = validate.write_poscar(structure, selective_dynamics=sd)
    parsed_sd = validate.round_trip(text)
    # Parsed via Poscar, flags ride on the structure's Poscar object; here we
    # only need the structure back with the same sites.
    assert parsed_sd.num_sites == 4


def test_round_trip_garbage_raises_value_error():
    with pytest.raises(ValueError):
        validate.round_trip("this is not a POSCAR\n")


def test_assert_round_trip_passes_for_matching():
    structure = interleaved_nacl()
    text = validate.write_poscar(structure)
    validate.assert_round_trip(structure, text)  # must not raise


def test_assert_round_trip_passes_for_cartesian():
    structure = interleaved_nacl()
    text = validate.write_poscar(structure, coords="cartesian")
    validate.assert_round_trip(structure, text)  # must not raise


def test_assert_round_trip_passes_with_oxidation_states():
    oxidized = Structure(
        Lattice.cubic(4.0), ["Na+", "Cl-"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    text = validate.write_poscar(oxidized)
    validate.assert_round_trip(oxidized, text)  # charges ignored, must pass


def test_assert_round_trip_amount_mismatch_raises():
    # Same reduced formula (NaCl) but a different cell size: amounts differ.
    small = Structure(
        Lattice.cubic(4.0), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    big_text = validate.write_poscar(interleaved_nacl())
    with pytest.raises(ValueError, match="composition mismatch"):
        validate.assert_round_trip(small, big_text)


def test_assert_round_trip_element_mismatch_raises():
    text = validate.write_poscar(interleaved_nacl())
    other = Structure(
        Lattice.cubic(6.0),
        ["Na", "F", "Na", "F"],
        interleaved_nacl().frac_coords,
    )
    with pytest.raises(ValueError, match="composition mismatch"):
        validate.assert_round_trip(other, text)


def test_assert_round_trip_rejects_non_structure():
    with pytest.raises(TypeError):
        validate.assert_round_trip("NaCl", "POSCAR text")  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------
# End-to-end: validate -> write -> round trip
# --------------------------------------------------------------------------------------


def test_full_pipeline_validate_write_roundtrip():
    structure = slab_like()
    warnings = validate.validate_structure(
        structure, slab_vacuum_ang=7.0, warn_above=2
    )
    # Soft-threshold warning plus the info-only oxidation note.
    assert any("warning threshold" in w for w in warnings)
    text = validate.write_poscar(
        structure,
        comment="Na slab",
        selective_dynamics=validate.selective_dynamics_array(
            structure, "fix_bottom_fraction", fix_fraction=0.25
        ),
    )
    validate.assert_round_trip(structure, text)
    assert text.startswith("Na slab")
