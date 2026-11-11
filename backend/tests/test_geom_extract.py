"""Golden and mutation tests for ``geom.extract_layers`` (task 11a).

Golden reference ranges come from tasks/task11a.md, tasks/task11.md and
SPEC_STRUCTURES_V2.md — NOT from measured output: a regression in the
extraction code must fail these numbers, never redefine them. Do not loosen
a range without asking the user.

One deliberate deviation, documented here and reported to the user:
task11a says black P n=1 should have "b about 4.6" — that is the *relaxed
monolayer* phosphorene armchair constant. The task 10 bulk fixture carries
the experimental bulk value c = 4.3763 A, and extraction is a rigid
geometric operation (SPEC section 1: every fact is measured, nothing is
relaxed), so the extracted in-plane constant must equal the fixture's
4.3763 A exactly. The test pins that value instead; a 4.6 A b would mean
the code changed the lattice, which it must never do.

No network and no builder: only the geom package and the task 10 fixtures
(conftest.py sets ``DEV_MOCK=1`` before ``app`` is imported).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from app import geom

FIXTURES = Path(__file__).parent / "fixtures"

#: Floating-point slack (Å) for values that are exact by construction
#: (vacuum, cell height, preserved in-plane lattice constants).
EXACT_SLACK_ANG = 1e-6

#: Acceptance tolerance from task11a: the layer normal is perpendicular to
#: the in-plane lattice vectors with dot product below 1e-6.
PERPENDICULAR_DOT_TOL = 1e-6


def load_fixture(name: str) -> Structure:
    """Load ``tests/fixtures/geom_{name}.json`` as a pymatgen Structure."""
    path = FIXTURES / f"geom_{name}.json"
    try:
        return Structure.from_dict(json.loads(path.read_text()))
    except Exception:  # pragma: no cover - only if the pymatgen build changes
        return Structure.from_file(str(path))


def element_counts(structure: Structure) -> Counter:
    """Element -> atom count, for composition assertions."""
    return Counter(site.specie.symbol for site in structure)


@pytest.fixture(scope="module")
def mos2_bulk() -> Structure:
    return load_fixture("mos2_bulk")


@pytest.fixture(scope="module")
def graphite() -> Structure:
    return load_fixture("graphite")


@pytest.fixture(scope="module")
def bi2se3() -> Structure:
    return load_fixture("bi2se3")


@pytest.fixture(scope="module")
def black_p() -> Structure:
    return load_fixture("black_p")


def two_d_fixtures() -> list[tuple[str, Structure]]:
    """Every layered fixture as ``(name, structure)`` for the sweep tests."""
    return [
        ("mos2_bulk", load_fixture("mos2_bulk")),
        ("mos2_monolayer", load_fixture("mos2_monolayer")),
        ("graphite", load_fixture("graphite")),
        ("bi2se3", load_fixture("bi2se3")),
        ("black_p", load_fixture("black_p")),
    ]


# --------------------------------------------------------------------------------------
# 1. Golden extractions (reference ranges from task11a / task11 / SPEC)
# --------------------------------------------------------------------------------------


def test_golden_mos2_bulk_monolayer(mos2_bulk: Structure) -> None:
    """2H-MoS2 bulk, n=1: 3 atoms (1 Mo, 2 S), a in [3.10, 3.22], exactly
    1 layer, thickness 3.0-3.3 A, default vacuum 20."""
    extraction = geom.extract_layers(mos2_bulk, n=1)
    assert extraction.nsites == 3
    assert element_counts(extraction.structure) == Counter({"Mo": 1, "S": 2})
    assert extraction.n_layers == 1
    assert 3.10 <= extraction.a_A <= 3.22, extraction.a_A
    assert 3.0 <= extraction.thickness_A <= 3.3, extraction.thickness_A
    # Default vacuum 20: measured, and the cell height is thickness + 20.
    assert extraction.vacuum_A >= 20.0 - EXACT_SLACK_ANG
    assert extraction.vacuum_A <= extraction.cell_height_A
    assert extraction.cell_height_A == pytest.approx(
        extraction.thickness_A + 20.0, abs=EXACT_SLACK_ANG
    )


def test_golden_mos2_bulk_bilayer(mos2_bulk: Structure) -> None:
    """2H-MoS2 bulk, n=2: 6 atoms, exactly 2 layers of 3, and the original
    stacking kept: the interlayer plane-to-plane gap matches the bulk
    golden range 2.8-3.2 A (the cyclic second gap is the vacuum)."""
    extraction = geom.extract_layers(mos2_bulk, n=2)
    assert extraction.nsites == 6
    assert element_counts(extraction.structure) == Counter({"Mo": 2, "S": 4})
    assert extraction.n_layers == 2
    stats = geom.layer_stats(extraction.structure)
    assert [len(layer.site_ids) for layer in stats.layers] == [3, 3]
    assert len(stats.gaps_plane_A) == 2
    interlayer, wrap = stats.gaps_plane_A
    assert 2.8 <= interlayer <= 3.2, interlayer
    assert wrap == pytest.approx(extraction.vacuum_A, abs=EXACT_SLACK_ANG)
    assert 3.10 <= extraction.a_A <= 3.22, extraction.a_A


def test_golden_mos2_monolayer_4x4_supercell(mos2_bulk: Structure) -> None:
    """A 4x4x1 supercell of the extracted monolayer: 48 atoms (16 Mo,
    32 S), still exactly 1 layer, the same measured vacuum; and extracting
    from that supercell reproduces the same facts."""
    monolayer = geom.extract_layers(mos2_bulk, n=1, vacuum=20.0)
    supercell = monolayer.structure.copy()
    supercell.make_supercell([[4, 0, 0], [0, 4, 0], [0, 0, 1]])

    assert supercell.num_sites == 48
    assert element_counts(supercell) == Counter({"Mo": 16, "S": 32})

    stats = geom.layer_stats(supercell)
    assert stats.n_layers == 1
    assert len(stats.layers[0].site_ids) == 48
    assert stats.normal is not None
    vacuum = geom.measure_vacuum(supercell, stats.normal)
    assert vacuum == pytest.approx(monolayer.vacuum_A, abs=EXACT_SLACK_ANG)

    reextracted = geom.extract_layers(supercell, n=1, vacuum=20.0)
    assert reextracted.nsites == 48
    assert reextracted.n_layers == 1
    assert reextracted.vacuum_A == pytest.approx(
        monolayer.vacuum_A, abs=EXACT_SLACK_ANG
    )


def test_golden_graphene(graphite: Structure) -> None:
    """Graphite n=1: 2 atoms, a = 2.46 +/- 0.05, exactly flat."""
    extraction = geom.extract_layers(graphite, n=1)
    assert extraction.nsites == 2
    assert element_counts(extraction.structure) == Counter({"C": 2})
    assert extraction.n_layers == 1
    assert 2.46 - 0.05 <= extraction.a_A <= 2.46 + 0.05, extraction.a_A
    stats = geom.layer_stats(extraction.structure)
    assert stats.layers[0].thickness_A == pytest.approx(0.0, abs=1e-9)
    assert extraction.thickness_A == pytest.approx(0.0, abs=1e-9)


def test_golden_bi2se3_quintuple_layer(bi2se3: Structure) -> None:
    """Bi2Se3 n=1: one quintuple layer = 5 atoms (2 Bi, 3 Se), thickness
    in the bulk golden range 6.7-7.2 A."""
    extraction = geom.extract_layers(bi2se3, n=1)
    assert extraction.nsites == 5
    assert element_counts(extraction.structure) == Counter({"Bi": 2, "Se": 3})
    assert extraction.n_layers == 1
    assert 6.7 <= extraction.thickness_A <= 7.2, extraction.thickness_A


def test_golden_black_p_monolayer(black_p: Structure) -> None:
    """Black P n=1: 4 atoms, the bulk normal (along b) rotated onto z,
    a about 3.3 and the second in-plane constant equal to the fixture's
    bulk c (4.3763 A — see the module docstring for the 4.6 A note)."""
    bulk_stats = geom.layer_stats(black_p)
    assert bulk_stats.normal is not None
    assert abs(np.asarray(bulk_stats.normal)[1]) > 0.99  # stacks along b

    extraction = geom.extract_layers(black_p, n=1)
    assert extraction.nsites == 4
    assert element_counts(extraction.structure) == Counter({"P": 4})
    assert extraction.n_layers == 1
    # Normal rotated to z: the measured normal of the extracted cell.
    assert abs(extraction.normal[2]) > 0.99, extraction.normal
    assert 3.3 - 0.15 <= extraction.a_A <= 3.3 + 0.15, extraction.a_A
    # Rigid extraction: the in-plane constant equals the bulk fixture's c.
    assert extraction.b_A == pytest.approx(4.3763, abs=0.02), extraction.b_A
    assert extraction.gamma_deg == pytest.approx(90.0, abs=1e-6)


# --------------------------------------------------------------------------------------
# 2. Vacuum, perpendicularity and purity sweeps
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["mos2_bulk", "mos2_monolayer", "graphite", "bi2se3", "black_p"]
)
def test_requested_vacuum_15_is_measured(name: str) -> None:
    """Requested vacuum 15 gives a measured vacuum of at least 15 A,
    never above the cell height along the normal (which stays
    thickness + 15), on every 2D fixture."""
    extraction = geom.extract_layers(load_fixture(name), n=1, vacuum=15.0)
    assert extraction.vacuum_A >= 15.0 - EXACT_SLACK_ANG, extraction.vacuum_A
    assert extraction.vacuum_A <= extraction.cell_height_A
    assert extraction.cell_height_A == pytest.approx(
        extraction.thickness_A + 15.0, abs=EXACT_SLACK_ANG
    )
    # Cross-check with the independent gap measurement along z.
    independent = geom.measure_vacuum(extraction.structure, (0.0, 0.0, 1.0))
    assert independent == pytest.approx(extraction.vacuum_A, abs=EXACT_SLACK_ANG)


@pytest.mark.parametrize(
    "name", ["mos2_bulk", "mos2_monolayer", "graphite", "bi2se3", "black_p"]
)
def test_normal_perpendicular_to_in_plane_vectors(name: str) -> None:
    """The measured layer normal of the extracted cell is perpendicular to
    both in-plane lattice vectors: dot product below 1e-6 on every 2D
    fixture (task11a)."""
    extraction = geom.extract_layers(load_fixture(name), n=1)
    stats = geom.layer_stats(extraction.structure)
    assert stats.normal is not None
    normal = np.asarray(stats.normal, dtype=float)
    for in_plane in extraction.structure.lattice.matrix[:2]:
        assert abs(float(np.dot(normal, in_plane))) < PERPENDICULAR_DOT_TOL, (
            name,
            in_plane,
        )


@pytest.mark.parametrize("name", ["mos2_bulk", "mos2_monolayer", "black_p"])
def test_extraction_does_not_mutate_input(name: str) -> None:
    """extract_layers is a pure function: the input structure is untouched."""
    structure = load_fixture(name)
    before = structure.copy()
    geom.extract_layers(structure, n=1)
    assert structure.num_sites == before.num_sites
    np.testing.assert_allclose(
        structure.frac_coords, before.frac_coords, atol=1e-12
    )
    np.testing.assert_allclose(
        structure.lattice.matrix, before.lattice.matrix, atol=1e-12
    )


def test_start_selects_the_other_layer(mos2_bulk: Structure) -> None:
    """start=1 picks the second layer along the stacking direction: same
    composition and geometry, different atoms (and cyclic wrap works)."""
    first = geom.extract_layers(mos2_bulk, n=1, start=0)
    second = geom.extract_layers(mos2_bulk, n=1, start=1)
    assert first.nsites == second.nsites == 3
    assert set(first.selected[0]).isdisjoint(second.selected[0])
    assert 3.0 <= second.thickness_A <= 3.3, second.thickness_A

    wrapped = geom.extract_layers(mos2_bulk, n=2, start=1, vacuum=15.0)
    assert wrapped.nsites == 6
    assert wrapped.n_layers == 2
    stats = geom.layer_stats(wrapped.structure)
    interlayer, _wrap = stats.gaps_plane_A
    assert 2.8 <= interlayer <= 3.2, interlayer  # stacking kept across the wrap


# --------------------------------------------------------------------------------------
# 3. Mutation test: a corrupted extraction must be caught by measurement
# --------------------------------------------------------------------------------------


def test_mutation_atom_pushed_off_layer_breaks_integrity(
    mos2_bulk: Structure,
) -> None:
    """One atom pushed 3 A off its layer breaks layer integrity: the
    extracted monolayer no longer measures as one intact 3-atom layer, and
    the pushed atom is no longer part of any 2D component."""
    extraction = geom.extract_layers(mos2_bulk, n=1)
    monolayer = extraction.structure
    before = geom.layer_stats(monolayer)
    assert before.n_layers == 1
    assert [len(layer.site_ids) for layer in before.layers] == [3]

    s_index = next(
        i for i, site in enumerate(monolayer) if site.specie.symbol == "S"
    )
    normal = np.asarray(before.normal, dtype=float)
    cart = monolayer.cart_coords.copy()
    cart[s_index] += normal * 3.0
    mutated = Structure(
        monolayer.lattice,
        [site.specie for site in monolayer],
        cart,
        coords_are_cartesian=True,
    )

    after = geom.layer_stats(mutated)
    sizes = [len(layer.site_ids) for layer in after.layers]
    assert after.n_layers != 1 or sizes != [3], (
        f"pushed atom still measured inside an intact layer: {sizes}"
    )
    assert not any(
        s_index in layer.site_ids for layer in after.layers
    ), "the atom pushed 3 A off its layer is still bonded into a 2D layer"


# --------------------------------------------------------------------------------------
# 4. Errors
# --------------------------------------------------------------------------------------


def test_error_on_bulk_without_2d_component() -> None:
    """A 3D bulk (rocksalt, built inline — no network) has no bonded 2D
    layer: extraction must refuse with a clear error, never produce a
    fake 'monolayer'."""
    rocksalt = Structure(
        Lattice.cubic(5.0),
        ["Na", "Cl"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
    )
    with pytest.raises(ValueError, match=r"no bonded 2D layer"):
        geom.extract_layers(rocksalt, n=1)


def test_error_bad_arguments(mos2_bulk: Structure) -> None:
    """n below 1, n above the available layers, non-positive vacuum and a
    non-integer start are rejected; a non-Structure raises TypeError."""
    with pytest.raises(ValueError, match=r"n must be a positive integer"):
        geom.extract_layers(mos2_bulk, n=0)
    with pytest.raises(ValueError, match=r"only \d+"):
        geom.extract_layers(mos2_bulk, n=5)  # the bulk has 2 layers
    with pytest.raises(ValueError, match=r"vacuum must be positive"):
        geom.extract_layers(mos2_bulk, n=1, vacuum=0.0)
    with pytest.raises(ValueError, match=r"start must be an integer"):
        geom.extract_layers(mos2_bulk, n=1, start="top")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match=r"expected a pymatgen Structure"):
        geom.extract_layers({"not": "a structure"})  # type: ignore[arg-type]
