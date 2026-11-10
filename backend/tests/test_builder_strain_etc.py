"""Tests for strain / perturb / box_molecule in app.builder (Phase 2 task d).

AGENTS.md §5 item 6 (strain, small random perturbation) and item 8 (isolated
molecules boxed in vacuum). No network: structures are built directly from
``pymatgen.core.Lattice`` or through the ``DEV_MOCK=1`` Materials Project mock
(set by ``conftest.py`` before ``app`` is imported).

Covered per the task spec:
* strain scales lattice parameters by ``1 + percent/100`` and keeps
  fractional coordinates; volume follows the product of the factors;
* perturb moves Cartesian coordinates (each axis component within
  ``[-max, +max]``) but leaves the cell untouched;
* box_molecule grows the cell to bounding box + padding and centres the
  molecule; volume increases;
* determinism (same ``rng`` seed -> identical result; the deterministic ops
  are identical call-to-call) and purity (input never mutated).
"""

from __future__ import annotations

import random

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from app import builder, mp_client, prototypes
from app.intent import (
    BoxMoleculeOp,
    Intent,
    PerturbOp,
    Source,
    StrainOp,
)

# Guard the no-network promise of this test module.
assert mp_client.DEV_MOCK, "DEV_MOCK must be 1 (conftest.py) so no MP call is made"

TOL = 1e-8  # float64 round-trip tolerance (lattice/coord arithmetic)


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
# strain (AGENTS.md §5.6)
# --------------------------------------------------------------------------------------


def test_strain_scales_lattice_params(base: Structure):
    result = builder.apply_operation(
        base, StrainOp(op="strain", percent=[10, 0, 0]), random.Random(1)
    )
    a, b, c = result.lattice.abc
    old_a, old_b, old_c = base.lattice.abc
    assert a == pytest.approx(old_a * 1.10)
    assert b == pytest.approx(old_b)
    assert c == pytest.approx(old_c)
    # Volume follows the product of the scale factors.
    assert result.lattice.volume == pytest.approx(
        base.lattice.volume * 1.10, rel=1e-6
    )
    # Angles are untouched by a diagonal strain.
    assert result.lattice.angles == pytest.approx(base.lattice.angles)


def test_strain_biaxial_and_hydrostatic(base: Structure):
    biaxial = builder.apply_operation(
        base, StrainOp(op="strain", percent=[2, 2, 0]), random.Random(1)
    )
    a, b, c = biaxial.lattice.abc
    old_a, old_b, old_c = base.lattice.abc
    assert a == pytest.approx(old_a * 1.02)
    assert b == pytest.approx(old_b * 1.02)
    assert c == pytest.approx(old_c)
    assert biaxial.lattice.volume == pytest.approx(
        base.lattice.volume * 1.02 * 1.02, rel=1e-6
    )

    hydro = builder.apply_operation(
        base, StrainOp(op="strain", percent=[5, 5, 5]), random.Random(1)
    )
    assert hydro.lattice.volume == pytest.approx(
        base.lattice.volume * 1.05**3, rel=1e-6
    )


def test_strain_negative_compresses(base: Structure):
    result = builder.apply_operation(
        base, StrainOp(op="strain", percent=[-10, -10, -10]), random.Random(1)
    )
    assert result.lattice.volume == pytest.approx(
        base.lattice.volume * 0.9**3, rel=1e-6
    )
    assert result.lattice.a < base.lattice.a


def test_strain_keeps_fractional_coords(base: Structure):
    result = builder.apply_operation(
        base, StrainOp(op="strain", percent=[3, -3, 7]), random.Random(1)
    )
    assert np.allclose(result.frac_coords, base.frac_coords, atol=TOL)
    # Cartesian coordinates do move (same fraction in a bigger cell).
    assert not np.allclose(result.cart_coords, base.cart_coords, atol=1e-6)
    assert result.num_sites == base.num_sites
    assert fingerprint(result)[0][0] == "Ti"


def test_strain_is_deterministic(base: Structure):
    op = StrainOp(op="strain", percent=[4, -2, 6])
    first = builder.apply_operation(base, op, random.Random(0))
    second = builder.apply_operation(base, op, random.Random(999))
    # No rng draws: the seed cannot matter.
    assert fingerprint(first) == fingerprint(second)
    assert np.array_equal(first.lattice.matrix, second.lattice.matrix)


def test_strain_pure(base: Structure):
    before = base.copy()
    result = builder.apply_operation(
        base, StrainOp(op="strain", percent=[8, 8, 8]), random.Random(5)
    )
    assert_untouched(base, before)
    # No shared coordinate memory: corrupting the result must not bleed back.
    result.frac_coords[:] = 0.0
    assert_untouched(base, before)


# --------------------------------------------------------------------------------------
# perturb (AGENTS.md §5.6)
# --------------------------------------------------------------------------------------


def test_perturb_moves_coords_keeps_cell(base: Structure):
    result = builder.apply_operation(
        base, PerturbOp(op="perturb", max_disp_ang=0.05), random.Random(1)
    )
    assert np.array_equal(result.lattice.matrix, base.lattice.matrix)
    assert result.num_sites == base.num_sites
    assert result.composition.get_el_amt_dict() == {"Ti": 4, "O": 8}
    # Every atom moved (12 sites * 3 axes, displacement well above TOL).
    delta = result.cart_coords - base.cart_coords
    assert np.all(np.abs(delta) > TOL)
    assert np.any(np.abs(delta) > 1e-4)


def test_perturb_displacement_within_max(base: Structure):
    max_disp = 0.1
    result = builder.apply_operation(
        base, PerturbOp(op="perturb", max_disp_ang=max_disp), random.Random(1)
    )
    delta = result.cart_coords - base.cart_coords
    # Uniform per-Cartesian-component draw in [-max, max].
    assert np.all(np.abs(delta) <= max_disp + TOL)
    # With 36 components at max_disp=0.1, at least one must be sizeable.
    assert np.max(np.abs(delta)) > max_disp / 2


def test_perturb_periodic_positions_stay_close():
    # Perturb a structure whose atoms sit exactly on the cell boundary; an
    # atom nudged across a face may carry a small negative fractional
    # coordinate, which is the same periodic position (not a lost atom).
    tight = Structure(
        Lattice.cubic(5.0), ["Si", "Si"], [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]
    )
    max_disp = 0.4
    result = builder.apply_operation(
        tight, PerturbOp(op="perturb", max_disp_ang=max_disp), random.Random(3)
    )
    assert result.num_sites == 2
    # Minimum-image per-axis displacement never exceeds max_disp.
    delta_frac = result.frac_coords - tight.frac_coords
    min_image = (delta_frac + 0.5) % 1.0 - 0.5
    assert np.all(np.abs(min_image) * 5.0 <= max_disp + TOL)
    # And the displacement is real, not all wrapped to zero.
    assert np.any(np.abs(min_image) > 0.01)


def test_perturb_same_seed_same_result(base: Structure):
    op = PerturbOp(op="perturb", max_disp_ang=0.05)
    first = builder.apply_operation(base, op, random.Random(1234))
    second = builder.apply_operation(base, op, random.Random(1234))
    assert np.array_equal(first.frac_coords, second.frac_coords)
    assert np.array_equal(first.cart_coords, second.cart_coords)
    assert fingerprint(first) == fingerprint(second)


def test_perturb_different_seeds_differ(base: Structure):
    op = PerturbOp(op="perturb", max_disp_ang=0.05)
    first = builder.apply_operation(base, op, random.Random(101))
    second = builder.apply_operation(base, op, random.Random(202))
    # 36 independent uniform components; identical output would be ~1e-46.
    assert not np.allclose(first.cart_coords, second.cart_coords, atol=TOL)


def test_perturb_pure(base: Structure):
    before = base.copy()
    result = builder.apply_operation(
        base, PerturbOp(op="perturb", max_disp_ang=0.2), random.Random(5)
    )
    assert_untouched(base, before)
    # No shared coordinate memory: corrupting the result must not bleed back.
    result.frac_coords[:] = 0.0
    assert_untouched(base, before)


def test_perturb_keeps_site_properties():
    tagged = Structure(
        Lattice.cubic(4.0),
        ["Fe", "Fe"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        site_properties={"magmom": [3.0, -3.0]},
    )
    result = builder.apply_operation(
        tagged, PerturbOp(op="perturb", max_disp_ang=0.1), random.Random(7)
    )
    assert result.site_properties == {"magmom": [3.0, -3.0]}


# --------------------------------------------------------------------------------------
# box_molecule (AGENTS.md §5.8)
# --------------------------------------------------------------------------------------


def tight_diatomic() -> Structure:
    """A 2-atom 'molecule' spanning (1, 1, 0.5) Å, in an oversized cell."""
    return Structure(
        Lattice.orthorhombic(4.0, 3.0, 2.0),
        ["H", "H"],
        [[0.0, 0.0, 0.0], [1.0, 1.0, 0.5]],
        coords_are_cartesian=True,
        site_properties={"label": ["a", "b"]},
    )


def test_box_molecule_volume_increases():
    tight = tight_diatomic()
    result = builder.apply_operation(
        tight, BoxMoleculeOp(op="box_molecule", padding_ang=5.0), random.Random(1)
    )
    # Extent 1 x 1 x 0.5 Å + 2*5 Å padding per axis; volume strictly larger
    # than the tight cell.
    assert result.lattice.volume > tight.lattice.volume


def test_box_molecule_sizes_cell_to_bounding_box_plus_padding():
    # Cartesian extent of the diatomic: (1, 1, 0.5) Å -> lengths + 2*padding.
    tight = tight_diatomic()
    padding = 5.0
    result = builder.apply_operation(
        tight, BoxMoleculeOp(op="box_molecule", padding_ang=padding), random.Random(1)
    )
    assert result.lattice.abc == pytest.approx(
        [1.0 + 2 * padding, 1.0 + 2 * padding, 0.5 + 2 * padding]
    )
    assert result.lattice.volume == pytest.approx(
        (1.0 + 2 * padding) * (1.0 + 2 * padding) * (0.5 + 2 * padding)
    )
    # The cell is orthorhombic and axis-aligned.
    assert result.lattice.is_orthogonal


def test_box_molecule_centers_molecule():
    tight = tight_diatomic()
    padding = 3.0
    result = builder.apply_operation(
        tight, BoxMoleculeOp(op="box_molecule", padding_ang=padding), random.Random(1)
    )
    cart = result.cart_coords
    # Every atom at least `padding` from each face (allow float noise)...
    assert cart.min() >= padding - 1e-6
    lengths = np.array(result.lattice.abc)
    assert np.all(lengths - cart.max(axis=0) >= padding - 1e-6)
    # ...and the bounding-box centre sits exactly at the cell centre.
    center = (cart.min(axis=0) + cart.max(axis=0)) / 2
    assert center == pytest.approx(lengths / 2, abs=1e-8)


def test_box_molecule_zero_extent_axis_gets_two_padding():
    # A linear molecule along x: zero extent along y and z.
    linear = Structure(
        Lattice.orthorhombic(5.0, 1.0, 1.0),
        ["H", "H"],
        [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        coords_are_cartesian=True,
    )
    result = builder.apply_operation(
        linear, BoxMoleculeOp(op="box_molecule", padding_ang=4.0), random.Random(1)
    )
    assert result.lattice.abc == pytest.approx([3.0 + 8.0, 8.0, 8.0])
    assert result.lattice.volume > 0


def test_box_molecule_keeps_atoms_and_properties():
    tight = tight_diatomic()
    result = builder.apply_operation(
        tight, BoxMoleculeOp(op="box_molecule", padding_ang=2.0), random.Random(1)
    )
    assert result.num_sites == tight.num_sites
    assert [site.specie.symbol for site in result] == ["H", "H"]
    assert result.site_properties == {"label": ["a", "b"]}
    # Interatomic distance is preserved (pure translation + new cell).
    d_before = tight.distance_matrix[0, 1]
    d_after = result.distance_matrix[0, 1]
    assert d_after == pytest.approx(d_before, abs=1e-8)


def test_box_molecule_is_deterministic():
    tight = tight_diatomic()
    op = BoxMoleculeOp(op="box_molecule", padding_ang=6.0)
    first = builder.apply_operation(tight, op, random.Random(0))
    second = builder.apply_operation(tight, op, random.Random(999))
    assert fingerprint(first) == fingerprint(second)
    assert np.array_equal(first.lattice.matrix, second.lattice.matrix)


def test_box_molecule_pure():
    tight = tight_diatomic()
    before = tight.copy()
    result = builder.apply_operation(
        tight, BoxMoleculeOp(op="box_molecule", padding_ang=7.0), random.Random(5)
    )
    assert_untouched(tight, before)
    result.frac_coords[:] = 0.0
    assert_untouched(tight, before)


def test_box_molecule_on_mock_water_molecule():
    # A real molecule source through the full build pipeline: H2O is already
    # boxed by prototypes with the default padding; box_molecule re-boxes it
    # with the requested one. Network-free under DEV_MOCK=1.
    out = builder.build(
        Intent(
            source=Source(kind="molecule", value="H2O"),
            cell="as_is",
            operations=[BoxMoleculeOp(op="box_molecule", padding_ang=9.0)],
        ),
        seed=42,
    )
    structure = out.structure
    assert structure.composition.get_el_amt_dict() == {"H": 2, "O": 1}
    lengths = np.array(structure.lattice.abc)
    cart = structure.cart_coords
    extent = cart.max(axis=0) - cart.min(axis=0)
    assert np.all(lengths - extent >= 2 * 9.0 - 1e-6)
    center = (cart.min(axis=0) + cart.max(axis=0)) / 2
    assert center == pytest.approx(lengths / 2, abs=1e-8)


# --------------------------------------------------------------------------------------
# Molecule boxing assumptions (effective padding, not a hardcoded default)
# --------------------------------------------------------------------------------------


def test_resolve_source_molecule_adds_no_padding_assumption():
    # The padding assumption moved to build(): resolve_source must not claim
    # the default 10 Å box, which a box_molecule op may override.
    _structure, mp_id, assumptions = builder.resolve_source(
        Source(kind="molecule", value="H2O"), "as_is"
    )
    assert mp_id is None
    assert assumptions == []


def test_molecule_build_assumption_reports_default_padding():
    # No box_molecule op: the assumption reflects the default padding the
    # molecule was actually boxed with.
    out = builder.build(
        Intent(source=Source(kind="molecule", value="H2O"), cell="as_is"),
        seed=1,
    )
    assert any(
        a
        == f"Boxed molecule with {prototypes.MOLECULE_PADDING_ANG:g} Å vacuum padding."
        for a in out.assumptions
    )


def test_molecule_build_assumption_reports_op_padding():
    out = builder.build(
        Intent(
            source=Source(kind="molecule", value="H2O"),
            cell="as_is",
            operations=[BoxMoleculeOp(op="box_molecule", padding_ang=9.0)],
        ),
        seed=1,
    )
    assert any("Boxed molecule with 9 Å vacuum padding" in a for a in out.assumptions)
    assert not any("10 Å" in a for a in out.assumptions)


def test_molecule_build_assumption_last_box_op_wins():
    out = builder.build(
        Intent(
            source=Source(kind="molecule", value="H2O"),
            cell="as_is",
            operations=[
                BoxMoleculeOp(op="box_molecule", padding_ang=4.0),
                BoxMoleculeOp(op="box_molecule", padding_ang=6.0),
            ],
        ),
        seed=1,
    )
    # The final box comes from the last box_molecule op; so does the note.
    assert any("Boxed molecule with 6 Å vacuum padding" in a for a in out.assumptions)
    assert not any("4 Å" in a for a in out.assumptions)
    lengths = np.array(out.structure.lattice.abc)
    cart = out.structure.cart_coords
    extent = cart.max(axis=0) - cart.min(axis=0)
    assert np.all(lengths - extent >= 2 * 6.0 - 1e-6)


def test_box_molecule_site_properties_inner_lists_isolated():
    # Per-site property values may be lists (e.g. magmom vectors); they must
    # be deep-copied so mutating the result cannot bleed into the input.
    tagged = Structure(
        Lattice.cubic(4.0),
        ["Fe", "Fe"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
        site_properties={"magmom": [[3.0, 0.0, 0.0], [0.0, 0.0, -3.0]]},
    )
    result = builder.apply_operation(
        tagged, BoxMoleculeOp(op="box_molecule", padding_ang=2.0), random.Random(1)
    )
    assert result.site_properties == {"magmom": [[3.0, 0.0, 0.0], [0.0, 0.0, -3.0]]}
    result.site_properties["magmom"][0][0] = 99.0
    assert tagged.site_properties["magmom"][0][0] == 3.0


# --------------------------------------------------------------------------------------
# Dispatch, integration and order
# --------------------------------------------------------------------------------------


def test_apply_operation_accepts_raw_op_dicts(base: Structure):
    strained = builder.apply_operation(
        base, {"op": "strain", "percent": [1, 2, 3]}, random.Random(0)
    )
    a, b, c = strained.lattice.abc
    old_a, old_b, old_c = base.lattice.abc
    assert a == pytest.approx(old_a * 1.01)
    assert b == pytest.approx(old_b * 1.02)
    assert c == pytest.approx(old_c * 1.03)

    perturbed = builder.apply_operation(
        base, {"op": "perturb", "max_disp_ang": 0.1}, random.Random(3)
    )
    assert np.array_equal(perturbed.lattice.matrix, base.lattice.matrix)
    assert not np.allclose(perturbed.cart_coords, base.cart_coords, atol=1e-6)


def test_build_chain_strain_then_perturb_reproducible_with_seed():
    intent = tio2(
        operations=[
            StrainOp(op="strain", percent=[2, 2, 0]),
            PerturbOp(op="perturb", max_disp_ang=0.05),
        ]
    )
    out = builder.build(intent, seed=21)
    assert out.seed == 21
    assert out.structure.num_sites == 12
    assert out.structure.composition.get_el_amt_dict() == {"Ti": 4, "O": 8}
    # Strain applied before the perturb: the cell grew by 2% on a and b.
    fresh = builder.build(tio2(), seed=21)
    a, b, _ = out.structure.lattice.abc
    old_a, old_b, _ = fresh.structure.lattice.abc
    assert a == pytest.approx(old_a * 1.02)
    assert b == pytest.approx(old_b * 1.02)

    again = builder.build(intent, seed=21)
    assert np.array_equal(again.structure.frac_coords, out.structure.frac_coords)


def test_build_perturb_then_strain_changes_cell_after_move():
    # Order matters (AGENTS.md §4): perturb first (small Cartesian jitter,
    # negligible for lattice params), then strain 10% along c only.
    intent = tio2(
        operations=[
            PerturbOp(op="perturb", max_disp_ang=0.05),
            StrainOp(op="strain", percent=[0, 0, 10]),
        ]
    )
    out = builder.build(intent, seed=5)
    fresh = builder.build(tio2(), seed=5)
    _a, _b, c = out.structure.lattice.abc
    _oa, _ob, old_c = fresh.structure.lattice.abc
    assert c == pytest.approx(old_c * 1.10)
    # Fractional coords differ from the unstrained cell (jitter + bigger c).
    assert not np.allclose(
        out.structure.frac_coords, fresh.structure.frac_coords, atol=1e-6
    )
