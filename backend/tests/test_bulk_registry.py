"""Offline reference, connectivity and mutation tests for local bulk crystals."""

from copy import deepcopy

import pytest

from app import builder, geom, registry, validate
from app.intent import Intent, SlabOp, Source


def test_bulk_and_monolayer_catalogs_are_separate() -> None:
    assert "alpha-quartz" in registry.list_bulk_entries()
    assert "alpha-quartz" not in registry.list_entries()
    assert registry.is_bulk("α-quartz")
    assert not registry.is_bulk("WS2")
    assert len(registry.build_monolayer("WS2")) == 3
    with pytest.raises(ValueError, match="bulk crystal"):
        registry.build_monolayer("alpha quartz")
    with pytest.raises(ValueError, match="slab operation"):
        registry.build("alpha quartz", vacuum_ang=15)


@pytest.mark.parametrize(
    "name",
    [
        "alpha-quartz",
        "Alpha Quartz",
        "α-quartz",
        "α‑quartz SiO₂",
        "low quartz",
        "SiO2 alpha quartz",
    ],
)
def test_bulk_aliases_reproduce_the_same_site_order(name: str) -> None:
    assert registry.is_bulk(name)
    actual = registry.build(name)
    reference = registry.build("alpha-quartz")
    assert actual.species == reference.species
    assert actual.frac_coords == pytest.approx(reference.frac_coords)


@pytest.mark.parametrize("name", ["SiO2", "silica", "amorphous SiO2", "beta-quartz"])
def test_no_unrequested_silica_phase(name: str) -> None:
    assert registry.get_entry(name) is None
    with pytest.raises(ValueError, match="clarifying_question"):
        registry.resolve_registry(Source(kind="registry", value=name))


@pytest.mark.parametrize(
    "overrides",
    [{"phase": "beta"}, {"polymorph_hint": "cristobalite"}, {"spacegroup": 152}],
)
def test_incompatible_override_rejected(overrides: dict) -> None:
    with pytest.raises(ValueError, match="clarifying_question"):
        registry.resolve_registry(
            Source(kind="registry", value="alpha quartz", **overrides)
        )


@pytest.mark.parametrize("setting", ["as_is", "primitive", "conventional"])
def test_quartz_298_k_bulk_reference(setting: str) -> None:
    # Kihara 1990, AMCSD 6362. Check independent cell, symmetry AND bonding invariants.
    source = Source(
        kind="registry", value="alpha-quartz", phase="α", spacegroup="P 32 2 1"
    )
    s, mp_id, notes = registry.resolve_registry(source, cell=setting)
    assert mp_id is None and any("AMCSD 6362" in note for note in notes)
    assert len(s) == 9 and s.composition.as_dict() == {"Si": 3, "O": 6}
    assert s.lattice.abc == pytest.approx((4.9137, 4.9137, 5.4047), abs=1e-5)
    assert s.lattice.angles == pytest.approx((90, 90, 120))
    assert s.volume == pytest.approx(113.011, abs=0.001)
    assert s.get_space_group_info()[1] == 154
    components = geom.bonded_components(s)
    assert [c.dimensionality for c in components] == [3]
    for site in s:
        bonds = s.get_neighbors(site, 2.0)
        assert len(bonds) == (4 if site.specie.symbol == "Si" else 2)
        assert all(
            n.specie != site.specie and 1.60 < n.nn_distance < 1.62 for n in bonds
        )


def test_bulk_and_001_cleavage_use_distinct_periodicity() -> None:
    source = Source(kind="registry", value="alpha quartz")
    bulk = builder.build(Intent(source=source), seed=11)
    assert len(bulk.structure) == 9
    slab_op = SlabOp(
        op="slab",
        miller=[0, 0, 1],
        min_thickness_ang=10,
        vacuum_ang=20,
        symmetric=False,
    )
    cut = builder.build(Intent(source=source, operations=[slab_op]), seed=11)
    assert cut.structure.composition.reduced_formula == "SiO2"
    assert cut.structure.lattice.abc[:2] == pytest.approx(
        bulk.structure.lattice.abc[:2]
    )
    assert geom.measure_vacuum(cut.structure, [0, 0, 1]) >= 20
    assert not any(check.severity == "error" for check in (*bulk.checks, *cut.checks))


def test_bad_origin_does_not_silently_generate_the_wrong_stoichiometry() -> None:
    bad = deepcopy(registry.get_entry("alpha-quartz"))
    del bad["origin_shift"]
    with pytest.raises(ValueError, match="composition mismatch"):
        registry._build_bulk(bad)


def test_corrupted_quartz_is_blocked() -> None:
    structure = registry.build("alpha-quartz")
    structure.replace(3, "O", coords=structure[0].frac_coords)
    checks = validate.run_checks(structure, periodic=[True, True, True])
    assert any(check.code == "E001" and check.severity == "error" for check in checks)


def test_generic_bulk_builder_accepts_other_space_groups() -> None:
    # Synthetic P1 fixture, no registry entry or phase-specific code required.
    entry = {
        "formula": "LiF",
        "formula_units": 1,
        "spacegroup": 1,
        "symbol": "P1",
        "lattice": [3.4, 4.5, 5.6, 81, 96, 105],
        "asymmetric_unit": [["Li", 0, 0, 0], ["F", 0.4, 0.3, 0.5]],
    }
    s, _ = registry._build_bulk(entry)
    assert len(s) == 2 and s.composition.reduced_formula == "LiF"
    assert s.lattice.angles == pytest.approx(entry["lattice"][3:])
