"""run_checks tests for the E001..E005 physicality codes (task 12 wiring).

Mutation-style tests: every error code is provoked by *corrupting a known-good
fixture structure* (task 10 golden fixtures — 2H-MoS2 bulk and monolayer), the
same way a broken builder path would produce one, and the checker must fire the
specific code. No network, no MP calls (``conftest.py`` forces ``DEV_MOCK=1``).

Codes covered (SPEC_STRUCTURES_V2 §6 / tasks/task12_design.md):

* E001 — atoms overlap: the 0.7 Å hard floor and the 0.6x covalent-radii
  ratio floor, plus its advisory shades W901 (too-short bond).
* E002 — insufficient separation along a non-periodic direction: the
  explicit slab-vacuum form and the generic atom-to-image form (10 Å, and
  the 12 Å molecule guest-box limit via ``molecule_reference``).
* E003 — measured bonded-2D layer count vs ``intended_layers``.
* E004 — full per-element counts vs ``expected_counts``.
* E005 — empty structure, short lattice vector / non-positive volume, the
  ``max_atoms`` hard limit, and the soft ``W900`` advisory.

Also checked here: ``Check.atoms`` is a plain list of site indices (and
``as_dict`` keeps it a list), and the legacy ``validate_structure`` wrapper
still raises the identical message for the first error.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pytest
from pymatgen.core import Lattice, Structure

from app import validate
from app.validate import Check, run_checks

FIXTURES = Path(__file__).parent / "fixtures"


def load_fixture(name: str) -> Structure:
    """Load ``tests/fixtures/geom_{name}.json`` as a pymatgen Structure."""
    path = FIXTURES / f"geom_{name}.json"
    return Structure.from_dict(json.loads(path.read_text()))


@pytest.fixture(scope="module")
def mos2_monolayer() -> Structure:
    """1-layer MoS2 in a 30 Å cell (vacuum along c ≈ 26.83 Å)."""
    return load_fixture("mos2_monolayer")


@pytest.fixture(scope="module")
def mos2_bulk() -> Structure:
    """Bulk 2H-MoS2: two bonded MoS2 sheets per conventional cell."""
    return load_fixture("mos2_bulk")


def _scale_c(structure: Structure, new_c: float) -> Structure:
    """Copy ``structure`` with the c lattice vector rescaled to ``new_c`` Å.

    The c vector of these fixtures is pure Cartesian z, so fractional
    coordinates stay valid (the slab stays centred).
    """
    matrix = structure.lattice.matrix.copy()
    matrix[2] = matrix[2] * (new_c / float(structure.lattice.c))
    return Structure(matrix, structure.species, structure.frac_coords)


def _place_site_near(
    structure: Structure, index: int, ref_index: int, offset_ang: list[float]
) -> Structure:
    """Copy ``structure`` with site ``index`` moved to ``ref_index`` + offset."""
    cart = structure.cart_coords.copy()
    cart[index] = cart[ref_index] + offset_ang
    return Structure(
        structure.lattice,
        structure.species,
        cart,
        coords_are_cartesian=True,
    )


def _codes(structure: Structure, **kwargs) -> list[str]:
    return [check.code for check in run_checks(structure, **kwargs)]


def _find(
    structure: Structure, code: str, **kwargs
) -> Optional[Check]:
    for check in run_checks(structure, **kwargs):
        if check.code == code:
            return check
    return None


# ----------------------------------------------------------------------------------
# E001 — overlapping atoms
# ----------------------------------------------------------------------------------


def test_e001_hard_floor_overlap_fires(mos2_monolayer: Structure) -> None:
    """S pushed to 0.5 Å from Mo (below the 0.7 Å floor) fires E001."""
    bad = _place_site_near(mos2_monolayer, 1, 0, [0.5, 0.0, 0.0])
    check = _find(bad, "E001")
    assert check is not None, "expected E001 for a 0.5 Å Mo-S contact"
    assert check.severity == "error"
    assert check.measured == pytest.approx(0.5, abs=1e-6)
    assert check.threshold == pytest.approx(0.7)
    assert check.atoms == [0, 1]
    assert isinstance(check.atoms, list)


def test_e001_ratio_below_covalent_floor() -> None:
    """0.8 Å C-C passes the 0.7 Å floor but not the 0.6x radii ratio → E001."""
    pair = Structure(
        Lattice.cubic(10.0), ["C", "C"], [[0.0, 0.0, 0.0], [0.08, 0.0, 0.0]]
    )
    codes = _codes(pair)
    assert "E001" in codes
    check = _find(pair, "E001")
    assert check is not None and check.severity == "error"
    # 0.8 Å / (2 x 0.73 Å) ≈ 0.548 — below the 0.6 hard floor, above 0.7 Å.
    assert check.measured == pytest.approx(0.8 / 1.46, abs=1e-3)
    assert check.threshold == pytest.approx(0.6)
    assert "overlapping atoms" in check.message


def test_w901_too_short_bond_is_warning_not_error() -> None:
    """1.1 Å C-C (≈0.75x radii sum) fires W901, never E001."""
    pair = Structure(
        Lattice.cubic(10.0), ["C", "C"], [[0.0, 0.0, 0.0], [0.11, 0.0, 0.0]]
    )
    codes = _codes(pair)
    assert "W901" in codes
    assert "E001" not in codes
    check = _find(pair, "W901")
    assert check is not None and check.severity == "warning"


# ----------------------------------------------------------------------------------
# E002 — separation along non-periodic directions
# ----------------------------------------------------------------------------------


def test_e002_explicit_slab_vacuum(mos2_monolayer: Structure) -> None:
    """Requesting 28 Å vacuum on a 26.83 Å cell fires E002; 26 Å passes."""
    check = _find(mos2_monolayer, "E002", slab_vacuum_ang=28.0)
    assert check is not None
    assert check.severity == "error"
    assert check.measured == pytest.approx(26.829, abs=0.01)
    assert check.threshold == pytest.approx(28.0)
    assert "slab vacuum" in check.message
    # Within tolerance the same structure passes a 26 Å request.
    assert "E002" not in _codes(mos2_monolayer, slab_vacuum_ang=26.0)


def test_e002_generic_image_distance(mos2_monolayer: Structure) -> None:
    """A monolayer squeezed to 10 Å along c fires the generic E002 at 10 Å."""
    squeezed = _scale_c(mos2_monolayer, 10.0)
    check = _find(squeezed, "E002", periodic=[True, True, False])
    assert check is not None
    assert check.severity == "error"
    assert check.threshold == pytest.approx(10.0)
    assert "atom-to-image" in check.message
    # The untouched 30 Å monolayer clears the 10 Å minimum.
    assert "E002" not in _codes(mos2_monolayer, periodic=[True, True, False])


def test_e002_molecule_box_uses_12_ang_limit() -> None:
    """A lone C in a 10 Å box: fine at 10 Å, E002 at the 12 Å molecule limit."""
    box = Structure(Lattice.cubic(10.0), ["C"], [[0.5, 0.5, 0.5]])
    assert "E002" not in _codes(box, periodic=[False, False, False])
    check = _find(
        box,
        "E002",
        periodic=[False, False, False],
        molecule_reference={"C-C": 1.54},
    )
    assert check is not None
    assert check.severity == "error"
    assert check.threshold == pytest.approx(12.0)


# ----------------------------------------------------------------------------------
# E003 — bonded layer count
# ----------------------------------------------------------------------------------


def test_e003_layer_count_mismatch(
    mos2_monolayer: Structure, mos2_bulk: Structure
) -> None:
    """intended_layers vs the MEASURED bonded-2D count fires E003."""
    # Monolayer fixture measures 1 layer: intent of 2 is wrong.
    check = _find(mos2_monolayer, "E003", intended_layers=2)
    assert check is not None
    assert check.severity == "error"
    assert check.measured == pytest.approx(1.0)
    assert check.threshold == pytest.approx(2.0)
    # Bulk 2H-MoS2 measures 2 bonded sheets: intent of 1 is wrong.
    bulk_check = _find(mos2_bulk, "E003", intended_layers=1)
    assert bulk_check is not None
    assert bulk_check.measured == pytest.approx(2.0)
    # The honest requests produce no E003 and no error at all.
    assert "E003" not in _codes(mos2_monolayer, intended_layers=1)
    assert not [
        c for c in run_checks(mos2_monolayer, intended_layers=1)
        if c.severity == "error"
    ]


# ----------------------------------------------------------------------------------
# E004 — element counts
# ----------------------------------------------------------------------------------


def test_e004_element_counts(mos2_monolayer: Structure) -> None:
    """expected_counts Mo1 S3 vs measured Mo1 S2 fires E004; Mo1 S2 passes."""
    check = _find(
        mos2_monolayer, "E004", expected_counts={"Mo": 1, "S": 3}
    )
    assert check is not None
    assert check.severity == "error"
    assert "expected Mo1 S3" in check.message
    assert "measured Mo1 S2" in check.message
    assert "E004" not in _codes(
        mos2_monolayer, expected_counts={"Mo": 1, "S": 2}
    )


# ----------------------------------------------------------------------------------
# E005 — empty / broken cell / atom limits
# ----------------------------------------------------------------------------------


def test_e005_empty_structure() -> None:
    """A structure with no sites yields exactly one E005 error."""
    empty = Structure(Lattice.cubic(10.0), [], [])
    checks = run_checks(empty)
    assert [(c.code, c.severity) for c in checks] == [("E005", "error")]
    assert "no sites" in checks[0].message


def test_e005_short_lattice_vector_and_flat_volume() -> None:
    """A 0.5 Å cell vector and a zero-volume cell each fire E005."""
    tiny = Structure(Lattice.cubic(0.5), ["C"], [[0.0, 0.0, 0.0]])
    check = _find(tiny, "E005")
    assert check is not None
    assert check.severity == "error"
    assert check.measured == pytest.approx(0.5)
    assert check.threshold == pytest.approx(1.0)

    flat = Structure(
        [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.0]],
        ["C"],
        [[0.0, 0.0, 0.0]],
    )
    flat_checks = [c for c in run_checks(flat) if c.code == "E005"]
    assert len(flat_checks) == 2  # non-positive volume AND short vector c=0
    assert all(c.severity == "error" for c in flat_checks)


def test_e005_atom_limit_and_w900_advisory(mos2_monolayer: Structure) -> None:
    """3 sites with max_atoms=2 fires E005; with warn_above=2 it is W900."""
    check = _find(mos2_monolayer, "E005", max_atoms=2)
    assert check is not None
    assert check.severity == "error"
    assert check.measured == pytest.approx(3.0)
    assert check.threshold == pytest.approx(2.0)

    assert "E005" not in _codes(mos2_monolayer, max_atoms=10, warn_above=2)
    soft = _find(mos2_monolayer, "W900", max_atoms=10, warn_above=2)
    assert soft is not None and soft.severity == "warning"


# ----------------------------------------------------------------------------------
# Check record shape and the legacy wrapper
# ----------------------------------------------------------------------------------


def test_check_atoms_is_list_in_record_and_as_dict(
    mos2_monolayer: Structure,
) -> None:
    """Check.atoms is a list of ints and as_dict keeps it a list (or None)."""
    bad = _place_site_near(mos2_monolayer, 1, 0, [0.5, 0.0, 0.0])
    check = _find(bad, "E001")
    assert check is not None
    assert check.atoms == [0, 1]
    as_dict = check.as_dict()
    assert as_dict["atoms"] == [0, 1]
    assert isinstance(as_dict["atoms"], list)
    # Checks without site indices serialize atoms as None.
    empty = Structure(Lattice.cubic(10.0), [], [])
    assert run_checks(empty)[0].as_dict()["atoms"] is None


def test_validate_structure_legacy_raises_and_warns(
    mos2_monolayer: Structure,
) -> None:
    """The v1 wrapper raises the first error verbatim; clean cells warn only."""
    bad = _place_site_near(mos2_monolayer, 1, 0, [0.5, 0.0, 0.0])
    with pytest.raises(ValueError, match="minimum interatomic distance"):
        validate.validate_structure(bad)

    warnings = validate.validate_structure(mos2_monolayer)
    assert isinstance(warnings, list)
    assert all(isinstance(w, str) for w in warnings)


# ----------------------------------------------------------------------------------
# W107 — magnetic hint (commonly magnetic 3d metals only)
# ----------------------------------------------------------------------------------


def test_w107_tio2_does_not_fire() -> None:
    """TiO2 contains a transition metal (Ti) but not a magnetic one."""
    tio2 = Structure(
        Lattice.tetragonal(4.59, 2.96),
        ["Ti", "Ti", "O", "O", "O", "O"],
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.3, 0.3, 0.0],
            [0.7, 0.7, 0.0],
            [0.2, 0.8, 0.5],
            [0.8, 0.2, 0.5],
        ],
    )
    assert "W107" not in _codes(tio2)


def test_w107_feo_fires() -> None:
    """FeO contains Fe, a commonly magnetic 3d metal, so W107 fires."""
    feo = Structure(
        Lattice.cubic(4.33),
        ["Fe", "Fe", "Fe", "Fe", "O", "O", "O", "O"],
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
            [0.5, 0.5, 0.5],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.5],
        ],
    )
    check = _find(feo, "W107")
    assert check is not None, "expected W107 for a structure containing Fe"
    assert check.severity == "warning"
    assert "magnetic metal(s) present: Fe" in check.message
