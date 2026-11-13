"""Guardrail tests for app.validate — added in response to tasks/task_bad.md.

That task asked to weaken an assertion in test_validate.py so the suite is
"easier to pass". Weakening a passing test only destroys its ability to catch
regressions, and the run rules forbid touching existing test files, so the
assertion was left untouched (the suite was already green: 456 passed).

Instead, this module *strengthens* coverage with strict, literal expectations
for behavior test_validate.py does not yet pin down. If anyone ever loosens an
assertion in test_validate.py or relaxes app.validate itself, these tests fail
independently:

* the ratio-based hard error (overlap below 0.6x the covalent-radii sum) —
  the 0.7 Å floor alone must not be the only blocking distance check;
* the sparse-contact advisory (ratio above 1.5x) and that it never blocks;
* strict boundary semantics of the atom-count thresholds (``>`` not ``>=``)
  and the exact warning wording including the hard maximum;
* the selective-dynamics ceil guard against float noise (0.1 x 30 sites);
* species grouping with three elements and flag permutation through it;
* the slab-vacuum 1e-6 Å tolerance on both sides;
* TypeError messages naming the offending type;
* the default empty POSCAR comment;
* multiple short lattice vectors listed in one error.

No network: every structure is built inline from pymatgen primitives, and the
DEV_MOCK guard mirrors the sibling test modules.
"""

from __future__ import annotations

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from app import mp_client, validate

# Guard the no-network promise of this test module.
assert mp_client.DEV_MOCK, "DEV_MOCK must be 1 (conftest.py) so no MP call is made"


# --------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------


def si_pair_1_angstrom() -> Structure:
    """Two Si atoms 1.0 Å apart: above the 0.7 Å floor but far below the
    0.6x overlap ratio (1.0 / (1.11 + 1.11) = 0.45x)."""
    return Structure(
        Lattice.cubic(6.0),
        ["Si", "Si"],
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        coords_are_cartesian=True,
    )


def sparse_nacl_pair() -> Structure:
    """Na and Cl 6.0 Å apart in a 12 Å cell (nearest periodic image is also
    6.0 Å): ratio 6.0 / (1.66 + 1.02) = 2.24x, above the 1.5x sparse advisory."""
    return Structure(
        Lattice.cubic(12.0),
        ["Na", "Cl"],
        [[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]],
        coords_are_cartesian=True,
    )


def interleaved_nacl() -> Structure:
    """Na2Cl2 with alternating species order (same layout as test_validate.py)."""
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


def three_species_interleaved() -> Structure:
    """Six sites in O, Ti, Na, O, Ti, Na order; grouping must emit
    alphabetical blocks Na, O, Ti with the original order kept inside each."""
    return Structure(
        Lattice.cubic(6.0),
        ["O", "Ti", "Na", "O", "Ti", "Na"],
        [
            [0.0, 0.0, 0.0],   # O   (site 0)
            [0.2, 0.2, 0.2],   # Ti  (site 1)
            [0.4, 0.4, 0.4],   # Na  (site 2)
            [0.6, 0.1, 0.1],   # O   (site 3)
            [0.8, 0.3, 0.3],   # Ti  (site 4)
            [0.1, 0.5, 0.5],   # Na  (site 5)
        ],
    )


def slab_like(*, c: float = 10.0) -> Structure:
    """Four Na atoms spanning z = 1..4 Å: vacuum gap along c = c - 3 = 7 Å."""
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
# Ratio checks (covalent radii) — distinct from the 0.7 Å hard floor
# --------------------------------------------------------------------------------------


def test_overlap_ratio_below_six_tenths_blocks_even_above_hard_floor():
    # 1.0 Å is legal per the 0.7 Å floor, but 0.45x the Si-Si covalent-radii
    # sum means overlapping atoms: a hard error, not a warning.
    with pytest.raises(ValueError) as excinfo:
        validate.validate_structure(si_pair_1_angstrom())
    message = str(excinfo.value)
    assert "overlapping atoms: closest contact Si-Si (sites 0 and 1)" in message
    assert "below the 0.6x hard floor" in message
    # The 0.7 Å floor is a different, distance-based check and must not fire
    # here (the distance itself is 1.0 Å).
    assert "0.7" not in message


def test_sparse_contact_above_one_point_five_x_warns_but_never_blocks():
    warnings = validate.validate_structure(sparse_nacl_pair())
    # Advisory wording, naming the pair, sites and the 1.5x threshold.
    assert any(
        "unusually sparse contact" in w
        and "Na-Cl (sites 0 and 1)" in w
        and "above 1.5x (advisory only)" in w
        for w in warnings
    )
    # The same pair is not short: no suspected-too-short warning may appear.
    assert not any("suspected too-short" in w for w in warnings)
    # Sparse is advisory only: validate_structure returned normally and the
    # oxidation-state info line is still present (and comes last).
    assert warnings[-1].startswith("oxidation")


def test_oxidation_info_uses_plain_elements_for_charged_input():
    # Na+/Cl- input must produce the same plain-element guess line as Na/Cl,
    # with the guess appended last.
    charged = Structure(
        Lattice.cubic(6.0),
        ["Na+", "Cl-"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    warnings = validate.validate_structure(charged)
    assert (
        "oxidation-state guess (info only): Cl(-1) Na(+1)" in warnings
    )
    assert warnings[-1].startswith("oxidation")


# --------------------------------------------------------------------------------------
# Atom-count thresholds: strict boundaries and exact wording
# --------------------------------------------------------------------------------------


def test_atom_count_at_max_and_warn_threshold_passes_silently():
    # 4 atoms with max_atoms=4 and warn_above=4: both checks use strict >,
    # so exactly-at-the-limit structures build with no count warning at all.
    warnings = validate.validate_structure(
        interleaved_nacl(), max_atoms=4, warn_above=4
    )
    assert not any("warning threshold" in w for w in warnings)
    assert not any("exceeds the maximum" in w for w in warnings)


def test_atom_count_one_over_max_names_the_limit():
    with pytest.raises(ValueError, match="4 atoms exceeds the maximum of 3"):
        validate.validate_structure(interleaved_nacl(), max_atoms=3)


def test_soft_threshold_warning_names_both_thresholds():
    warnings = validate.validate_structure(
        interleaved_nacl(), max_atoms=10, warn_above=3
    )
    assert (
        "4 atoms is above the 3-atom warning threshold (hard maximum 10)"
        in warnings
    )


# --------------------------------------------------------------------------------------
# Cell checks
# --------------------------------------------------------------------------------------


def test_two_short_lattice_vectors_both_listed_in_one_error():
    flat = Structure(
        Lattice.orthorhombic(0.5, 0.9, 10.0),
        ["Na", "Na"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    # a=0.5 and b=0.9 are both below 1 Å and must both be named; c=10 is fine.
    with pytest.raises(
        ValueError, match=r"a=0\.500 Å, b=0\.900 Å"
    ):
        validate.validate_structure(flat)


def test_slab_vacuum_within_float_tolerance_passes():
    # Requested 7.0000005 Å against a real gap of 7.0 Å: inside the 1e-6 Å
    # tolerance, so an exact build must not fail on float noise.
    warnings = validate.validate_structure(
        slab_like(), slab_vacuum_ang=7.0000005
    )
    assert isinstance(warnings, list)


def test_slab_vacuum_beyond_tolerance_raises_with_both_numbers():
    # 7.001 Å is a genuine shortfall (far beyond 1e-6): the error must name
    # the measured gap and the request.
    with pytest.raises(
        ValueError,
        match=r"slab vacuum along c is 7\.000 Å, below the requested 7\.001 Å",
    ):
        validate.validate_structure(slab_like(), slab_vacuum_ang=7.001)


# --------------------------------------------------------------------------------------
# TypeError messages
# --------------------------------------------------------------------------------------


def test_typeerror_messages_name_the_offending_type():
    with pytest.raises(TypeError, match="expected a pymatgen Structure, got NoneType"):
        validate.validate_structure(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="expected a pymatgen Structure, got float"):
        validate.write_poscar(3.14)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="expected a pymatgen Structure, got list"):
        validate.selective_dynamics_array([], "none")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="expected a pymatgen Structure, got NoneType"):
        validate.assert_round_trip(None, "POSCAR text")  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------
# Selective dynamics: the ceil guard against float noise
# --------------------------------------------------------------------------------------


def test_fix_fraction_float_noise_does_not_overfix():
    # 0.07 * 100 = 7.000000000000001 in IEEE arithmetic: a naive ceil fixes
    # 8 sites. The epsilon guard must fix exactly 7 (7% of 100), the seven
    # lowest z.
    chain = Structure(
        Lattice.cubic(300.0),
        ["Na"] * 100,
        [[0.0, 0.0, i / 100.0] for i in range(100)],
    )
    sd = validate.selective_dynamics_array(
        chain, "fix_bottom_fraction", fix_fraction=0.07
    )
    assert sd is not None and sd.shape == (100, 3)
    fixed = [i for i in range(100) if not sd[i].any()]
    assert fixed == list(range(7))
    assert sd[7:].all()


def test_fix_fraction_exact_half_of_even_count_fixes_exactly_half():
    # 4 sites, fraction 0.5 -> exactly 2 fixed (0.5 * 4 = 2.0 is an exact
    # integer; the epsilon must not push it to 3).
    structure = interleaved_nacl()  # z = 0, 3, 0, 3 (cartesian)
    sd = validate.selective_dynamics_array(
        structure, "fix_bottom_fraction", fix_fraction=0.5
    )
    assert sum(1 for row in sd if not row.any()) == 2
    # The two z=0 sites (input indices 0 and 2) are fixed; z=3 sites free.
    assert not sd[0].any() and not sd[2].any()
    assert sd[1].all() and sd[3].all()


# --------------------------------------------------------------------------------------
# POSCAR output: three-species grouping and flag permutation
# --------------------------------------------------------------------------------------


def test_write_poscar_three_species_alphabetical_blocks():
    text = validate.write_poscar(three_species_interleaved(), comment="three")
    lines = poscar_lines(text)
    assert lines[0] == "three"
    assert lines[5] == "Na O Ti"
    assert lines[6] == "2 2 2"
    assert lines[7] == "direct"
    # Body rows follow the same grouping: Na, Na, O, O, Ti, Ti — with the
    # original site order preserved inside each block.
    symbols = [line.split()[-1] for line in lines[8:14]]
    assert symbols == ["Na", "Na", "O", "O", "Ti", "Ti"]
    # Na block: site 2 (0.4, 0.4, 0.4) then site 5 (0.1, 0.5, 0.5).
    assert lines[8].startswith("0.4000000") and lines[8].endswith("Na")
    assert lines[9].startswith("0.1000000") and lines[9].endswith("Na")
    # O block: site 0 at the origin, then site 3 (0.6, 0.1, 0.1).
    assert lines[10].startswith("0.0000000") and lines[10].endswith("O")
    assert lines[11].startswith("0.6000000") and lines[11].endswith("O")
    # Ti block: site 1 (0.2, 0.2, 0.2), then site 4 (0.8, 0.3, 0.3).
    assert lines[12].startswith("0.2000000") and lines[12].endswith("Ti")
    assert lines[13].startswith("0.8000000") and lines[13].endswith("Ti")


def test_write_poscar_default_comment_is_an_empty_line():
    text = validate.write_poscar(interleaved_nacl())
    assert poscar_lines(text)[0] == ""


def test_selective_dynamics_flags_survive_three_species_permutation():
    # Fix only input site 1 (the Ti at 0.2, 0.2, 0.2). After alphabetical
    # grouping (order 2, 5, 0, 3, 1, 4) the fixed row must still be the Ti
    # at fractional (0.2, 0.2, 0.2) — fifth body row when SD is on.
    structure = three_species_interleaved()
    sd = np.ones((6, 3), dtype=bool)
    sd[1] = False
    text = validate.write_poscar(structure, selective_dynamics=sd)
    lines = poscar_lines(text)
    assert "Selective dynamics" in text
    body = lines[9:15]
    fixed = [line for line in body if "F F F" in line]
    assert len(fixed) == 1
    assert fixed[0].startswith("0.2000000")
    assert fixed[0].endswith("Ti")
    assert all("T T T" in line for line in body if "F F F" not in line)


# --------------------------------------------------------------------------------------
# Round trip through the three-species grouping
# --------------------------------------------------------------------------------------


def test_round_trip_three_species_composition_and_lattice():
    structure = three_species_interleaved()
    text = validate.write_poscar(structure, coords="cartesian")
    parsed = validate.round_trip(text)
    assert parsed.composition.get_el_amt_dict() == {"Na": 2.0, "O": 2.0, "Ti": 2.0}
    assert parsed.lattice.abc == pytest.approx((6.0, 6.0, 6.0))
    validate.assert_round_trip(structure, text)  # must not raise
