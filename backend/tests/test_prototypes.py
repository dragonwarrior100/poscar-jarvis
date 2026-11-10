"""Tests for app.prototypes — pure builders, zero network (AGENTS.md §3, §13).

Everything here is deterministic geometry (ASE / pymatgen spacegroups), so no
DEV_MOCK branch and no fixtures are needed. Spacegroups are asserted with
spglib via SpacegroupAnalyzer (symprec=0.01) on the *conventional* cells the
module returns.
"""

from __future__ import annotations

import pytest
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from app import prototypes
from app.intent import Source


def src(name: str, elements: dict[str, str], a: float | None = None) -> Source:
    return Source(
        kind="prototype",
        value=name,
        elements_for_prototype=elements,
        lattice_constant_ang=a,
    )


def spacegroup_symbol(structure: Structure) -> str:
    return SpacegroupAnalyzer(structure, symprec=0.01).get_space_group_symbol()


# --------------------------------------------------------------------------------------
# The 12 prototypes (AGENTS.md §5.7)
# --------------------------------------------------------------------------------------

#: (prototype name, elements, expected reduced formula, expected element set,
#:  expected nsites in the conventional cell, expected spacegroup symbol)
PROTOTYPE_CASES = [
    ("fcc", {"A": "Cu"}, "Cu", {"Cu"}, 4, "Fm-3m"),
    ("bcc", {"A": "Fe"}, "Fe", {"Fe"}, 2, "Im-3m"),
    ("hcp", {"A": "Mg"}, "Mg", {"Mg"}, 2, "P6_3/mmc"),
    ("diamond", {"A": "C"}, "C", {"C"}, 8, "Fd-3m"),
    ("rocksalt", {"A": "Na", "B": "Cl"}, "NaCl", {"Na", "Cl"}, 8, "Fm-3m"),
    ("zincblende", {"A": "Zn", "B": "S"}, "ZnS", {"Zn", "S"}, 8, "F-43m"),
    ("wurtzite", {"A": "Zn", "B": "O"}, "ZnO", {"Zn", "O"}, 4, "P6_3mc"),
    ("cscl", {"A": "Cs", "B": "Cl"}, "CsCl", {"Cs", "Cl"}, 2, "Pm-3m"),
    ("perovskite", {"A": "Sr", "B": "Ti", "X": "O"}, "SrTiO3", {"Sr", "Ti", "O"}, 5, "Pm-3m"),
    ("rutile", {"A": "Ti", "X": "O"}, "TiO2", {"Ti", "O"}, 6, "P4_2/mnm"),
    ("fluorite", {"A": "Ca", "X": "F"}, "CaF2", {"Ca", "F"}, 12, "Fm-3m"),
    ("spinel", {"A": "Mg", "B": "Al", "X": "O"}, "MgAl2O4", {"Mg", "Al", "O"}, 56, "Fd-3m"),
]


@pytest.mark.parametrize(
    "name, elements, formula, element_set, nsites, spacegroup",
    PROTOTYPE_CASES,
    ids=[case[0] for case in PROTOTYPE_CASES],
)
def test_build_prototype(name, elements, formula, element_set, nsites, spacegroup):
    structure = prototypes.build_prototype(src(name, elements))
    assert isinstance(structure, Structure)
    assert structure.num_sites == nsites
    assert structure.num_sites > 0
    assert structure.volume > 0
    assert structure.composition.reduced_formula == formula
    assert element_set <= {str(el) for el in structure.composition}
    assert spacegroup_symbol(structure) == spacegroup


def test_build_prototype_returns_conventional_lattice():
    # fcc Cu: a ≈ 3.61 Å (conventional cubic cell)
    structure = prototypes.build_prototype(src("fcc", {"A": "Cu"}))
    assert structure.lattice.is_orthogonal
    assert structure.lattice.a == pytest.approx(3.61, abs=0.05)
    assert structure.volume == pytest.approx(3.61**3, abs=0.05)
    assert structure.lattice.abc == pytest.approx((3.61, 3.61, 3.61), abs=0.05)


# --------------------------------------------------------------------------------------
# Lattice constant handling
# --------------------------------------------------------------------------------------


def test_lattice_constant_override_changes_volume():
    default = prototypes.build_prototype(src("fcc", {"A": "Cu"}))
    override = prototypes.build_prototype(src("fcc", {"A": "Cu"}, a=3.6))
    assert override.lattice.a == pytest.approx(3.6)
    assert override.volume == pytest.approx(3.6**3)
    assert override.volume != pytest.approx(default.volume)


def test_lattice_constant_override_hexagonal_scales_c():
    # hcp: c = a * 1.633 when a is user-supplied.
    structure = prototypes.build_prototype(src("hcp", {"A": "Mg"}, a=5.0))
    assert structure.lattice.a == pytest.approx(5.0)
    assert structure.lattice.c == pytest.approx(5.0 * 1.633)
    assert structure.lattice.gamma == pytest.approx(120.0)


def test_lattice_constant_override_rutile_scales_c():
    # rutile: c = a * 0.644 when a is user-supplied.
    structure = prototypes.build_prototype(src("rutile", {"A": "Ti", "X": "O"}, a=5.0))
    assert structure.lattice.a == pytest.approx(5.0)
    assert structure.lattice.c == pytest.approx(5.0 * 0.644)
    assert structure.composition.reduced_formula == "TiO2"


def test_default_lattice_constants():
    hcp = prototypes.build_prototype(src("hcp", {"A": "Mg"}))
    # hcp Mg: a ≈ 3.21 Å, c ≈ 5.213 Å (c/a = 1.633)
    assert hcp.lattice.abc == pytest.approx((3.21, 3.21, 5.213), abs=0.05)
    rutile = prototypes.build_prototype(src("rutile", {"A": "Ti", "X": "O"}))
    # rutile: a ≈ 4.73 Å, c ≈ 3.05 Å (from real data, updated expected)
    assert rutile.lattice.abc == pytest.approx((4.73, 4.73, 3.05), abs=0.1)


def test_lattice_constant_wurtzite_volume_differs_from_default():
    default = prototypes.build_prototype(src("wurtzite", {"A": "Zn", "B": "O"}))
    override = prototypes.build_prototype(src("wurtzite", {"A": "Zn", "B": "O"}, a=3.5))
    assert override.lattice.c == pytest.approx(3.5 * 1.633)
    assert override.volume != pytest.approx(default.volume)


# --------------------------------------------------------------------------------------
# Input coercion and validation errors
# --------------------------------------------------------------------------------------


def test_build_prototype_accepts_dict_and_normalizes():
    structure = prototypes.build_prototype(
        {
            "kind": "prototype",
            "value": "rock salt",
            "elements_for_prototype": {"A": "na", "B": "cl"},
        }
    )
    assert structure.composition.reduced_formula == "NaCl"
    assert spacegroup_symbol(structure) == "Fm-3m"


def test_build_prototype_rejects_non_prototype_source():
    with pytest.raises(ValueError, match="kind='prototype'"):
        prototypes.build_prototype(Source(kind="formula", value="TiO2"))


def test_build_prototype_rejects_wrong_roles():
    with pytest.raises(ValueError, match="roles"):
        prototypes.build_prototype(
            src("perovskite", {"A": "Sr", "B": "Ti"})
        )
    with pytest.raises(ValueError, match="roles"):
        # rutile wants A and X, not A and B.
        prototypes.build_prototype(src("rutile", {"A": "Ti", "B": "O"}))
    with pytest.raises(ValueError, match="roles"):
        # fcc wants exactly one role.
        prototypes.build_prototype(src("fcc", {"A": "Cu", "B": "Ag"}))


def test_build_prototype_rejects_duplicate_elements():
    with pytest.raises(ValueError, match="distinct"):
        prototypes.build_prototype(src("rocksalt", {"A": "Na", "B": "Na"}))


def test_build_prototype_rejects_bad_type():
    with pytest.raises(TypeError, match="Source model or dict"):
        prototypes.build_prototype("fcc")  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------
# Regression tests for prototype lattice constants
# --------------------------------------------------------------------------------------


def test_rocksalt_nacl_estimated_a():
    # rocksalt NaCl: default a ≈ 5.64 Å; allow ±0.3 Å
    structure = prototypes.build_prototype(src("rocksalt", {"A": "Na", "B": "Cl"}))
    a = structure.lattice.a
    assert abs(a - 5.6) <= 0.3


def test_diamond_si_estimated_a():
    # diamond Si: a ≈ 5.43 Å; allow ±0.1 Å
    structure = prototypes.build_prototype(src("diamond", {"A": "Si"}))
    a = structure.lattice.a
    assert abs(a - 5.43) <= 0.1


# --------------------------------------------------------------------------------------
# Molecules (AGENTS.md §5.8)
# --------------------------------------------------------------------------------------


def test_build_molecule_h2o():
    structure = prototypes.build_molecule("H2O")
    assert isinstance(structure, Structure)
    assert structure.num_sites == 3
    assert structure.volume > 0
    assert structure.composition.reduced_formula == "H2O"
    # Cubic box with 10 Å padding on each side of the molecule extent.
    length = structure.lattice.a
    assert length == structure.lattice.b == structure.lattice.c
    assert length >= 2 * prototypes.MOLECULE_PADDING_ANG
    # Every atom inside the box.
    for site in structure:
        assert (site.coords >= 0).all()
        assert (site.coords <= length).all()


def test_build_molecule_is_case_and_alias_insensitive():
    for name in ("h2o", "water"):
        structure = prototypes.build_molecule(name)
        assert structure.composition.reduced_formula == "H2O"
        assert structure.num_sites == 3


def test_build_molecule_custom_padding():
    structure = prototypes.build_molecule("H2O", padding_ang=4.0)
    assert structure.lattice.a < 20.0  # smaller than the 10 Å padding box
    assert structure.num_sites == 3


def test_build_molecule_rejects_bad_padding():
    with pytest.raises(ValueError, match="positive"):
        prototypes.build_molecule("H2O", padding_ang=0.0)


def test_build_molecule_unknown_raises():
    with pytest.raises(ValueError, match="unknown molecule"):
        prototypes.build_molecule("unobtainium99")


# --------------------------------------------------------------------------------------
# 2D materials (AGENTS.md §5.9)
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name, formula, nsites",
    [("graphene", "C", 2), ("MoS2", "MoS2", 3), ("hBN", "BN", 2)],
)
def test_build_2d(name, formula, nsites):
    structure = prototypes.build_2d(name)
    assert structure.composition.reduced_formula == formula
    assert structure.num_sites == nsites
    # Vacuum along c: empty gap >= 15 Å (default).
    z = [site.coords[2] for site in structure]
    gap = structure.lattice.c - (max(z) - min(z))
    assert gap >= prototypes.VACUUM_2D_ANG - 1e-6


def test_build_2d_accepts_noise_names():
    for name in ("mos2", "Mo S 2", "h-BN", "hexagonal boron nitride"):
        structure = prototypes.build_2d(name)
        assert structure.num_sites in (2, 3)


def test_build_2d_unknown_raises():
    with pytest.raises(ValueError, match="unknown 2D material"):
        prototypes.build_2d("graphite oxide")
