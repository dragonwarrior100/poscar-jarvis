"""Golden, independent and mutation tests for the ``app.geom`` package (task 10d).

Golden reference ranges come from SPEC_STRUCTURES_V2.md and tasks/task10d.md,
NOT from measured output: a regression in the geom code must fail these
numbers, never redefine them. Do not loosen a range without asking.

Three layers of cover:

1. **Golden** — every layered fixture measures its spec'd layer count,
   atoms-per-layer, thickness and interlayer gap (§"Reference ranges").
2. **Independent vacuum** — a from-scratch projection/gap implementation
   (only borrowing ``period_along_normal`` for the period) must agree with
   ``geom.measure_vacuum`` within 0.01 Å on every 2D fixture and on a tilted
   builder slab whose normal is ``c*``; and ``measure_vacuum`` may never
   exceed the cell height along the normal.
3. **Mutations** — corrupting a good structure must change the measurement:
   an S atom moved into the Mo plane trips the overlap error in
   ``validate.validate_structure``; halving the monolayer vacuum drops
   ``image_distances``; merging two layers changes the layer count; shifting
   one atom 3 Å off its layer breaks layer integrity.

No network: the tilted slab is cut from the DEV_MOCK TiO2 fixture
(conftest.py sets ``DEV_MOCK=1`` before ``app`` is imported).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from app import builder, geom, mp_client, validate
from app.intent import Intent, SlabOp, Source

# Guard the no-network promise: the tilted slab is cut from the mocked TiO2.
assert mp_client.DEV_MOCK, "DEV_MOCK must be 1 (conftest.py) so no MP call is made"

FIXTURES = Path(__file__).parent / "fixtures"

#: Agreement tolerance (Å) between the independent vacuum implementation
#: and ``geom.measure_vacuum`` (task 10d: within 0.01 Å).
VACUUM_AGREEMENT_ANG = 0.01

#: Slack (Å) for the "vacuum never exceeds the cell height" invariant: pure
#: floating-point noise, far below any physical difference.
HEIGHT_SLACK_ANG = 1e-6


def load_fixture(name: str) -> Structure:
    """Load ``tests/fixtures/geom_{name}.json`` as a pymatgen Structure.

    ``Structure.from_dict`` is the verified loader for this pymatgen build
    (the fixtures are pymatgen ``as_dict()`` output); ``from_file`` is the
    documented fallback for a JSON the dict loader cannot take.
    """
    path = FIXTURES / f"geom_{name}.json"
    try:
        return Structure.from_dict(json.loads(path.read_text()))
    except Exception:  # pragma: no cover - only if the pymatgen build changes
        return Structure.from_file(str(path))


@pytest.fixture(scope="module")
def mos2_bulk() -> Structure:
    return load_fixture("mos2_bulk")


@pytest.fixture(scope="module")
def mos2_monolayer() -> Structure:
    return load_fixture("mos2_monolayer")


@pytest.fixture(scope="module")
def graphite() -> Structure:
    return load_fixture("graphite")


@pytest.fixture(scope="module")
def bi2se3() -> Structure:
    return load_fixture("bi2se3")


@pytest.fixture(scope="module")
def black_p() -> Structure:
    return load_fixture("black_p")


@pytest.fixture(scope="module")
def tio2_tilted_slab() -> Structure:
    """A genuinely tilted slab: anatase (101), 12 Å thick, 15 Å vacuum.

    Cut by the real builder (``SlabOp``) so the test exercises the exact
    cells the app produces; its surface normal is ``c*``, which is *not*
    Cartesian z (the in-plane b vector carries a z component), so a
    Cartesian-z vacuum would be wrong here.
    """
    out = builder.build(
        Intent(
            source=Source(kind="formula", value="TiO2"),
            cell="conventional",
            operations=[
                SlabOp(
                    op="slab",
                    miller=[1, 0, 1],
                    min_thickness_ang=12.0,
                    vacuum_ang=15.0,
                )
            ],
        )
    )
    return out.structure


def independent_vacuum(structure: Structure, normal: Sequence[float]) -> float:
    """From-scratch largest periodic gap along ``normal`` (wrap-around incl.).

    Shares nothing with ``app.geom.vacuum`` except ``period_along_normal``
    (the task allows it for the projection period): projections are folded
    modulo the height, sorted, and the largest consecutive gap — including
    the wrap-around gap from last atom back to first — is returned.
    """
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    height = geom.period_along_normal(structure.lattice, n)
    folded = np.sort(np.mod(structure.cart_coords @ n, height))
    gaps = np.diff(folded)
    wrap_gap = folded[0] + height - folded[-1]
    return float(max(gaps.max(), wrap_gap))


def all_two_d_fixtures() -> list[tuple[str, Structure]]:
    """Every layered fixture as ``(name, structure)`` for the sweep tests."""
    return [
        ("mos2_bulk", load_fixture("mos2_bulk")),
        ("mos2_monolayer", load_fixture("mos2_monolayer")),
        ("graphite", load_fixture("graphite")),
        ("bi2se3", load_fixture("bi2se3")),
        ("black_p", load_fixture("black_p")),
    ]


# --------------------------------------------------------------------------------------
# 1. Golden measurements (reference ranges from SPEC_STRUCTURES_V2 / task10d)
# --------------------------------------------------------------------------------------


def test_golden_mos2_bulk_two_layers_of_three(mos2_bulk: Structure) -> None:
    """2H-MoS2 bulk: 2 layers x 3 atoms, thickness 3.0-3.3 Å, vdW gap 2.8-3.2 Å."""
    stats = geom.layer_stats(mos2_bulk)
    assert stats.n_layers == 2
    assert [len(layer.site_ids) for layer in stats.layers] == [3, 3]
    for layer in stats.layers:
        assert 3.0 <= layer.thickness_A <= 3.3, layer.thickness_A
    assert len(stats.gaps_plane_A) == 2  # cyclic: layer0->1 and wrap-around
    for gap in stats.gaps_plane_A:
        assert 2.8 <= gap <= 3.2, gap


def test_golden_mos2_monolayer_vacuum(mos2_monolayer: Structure) -> None:
    """MoS2 monolayer: exactly 1 layer of 3 atoms; vacuum = 30 - thickness."""
    stats = geom.layer_stats(mos2_monolayer)
    assert stats.n_layers == 1
    assert len(stats.layers[0].site_ids) == 3
    thickness = stats.layers[0].thickness_A
    vacuum = geom.measure_vacuum(mos2_monolayer, stats.normal)
    assert abs(vacuum - (30.0 - thickness)) <= VACUUM_AGREEMENT_ANG


def test_golden_graphite_flat_layers(graphite: Structure) -> None:
    """Graphite: 2 layers x 2 atoms, exactly flat (thickness 0), spacing 3.30-3.40 Å."""
    stats = geom.layer_stats(graphite)
    assert stats.n_layers == 2
    assert [len(layer.site_ids) for layer in stats.layers] == [2, 2]
    for layer in stats.layers:
        assert layer.thickness_A == pytest.approx(0.0, abs=1e-9)
    assert len(stats.gaps_plane_A) == 2
    for gap in stats.gaps_plane_A:
        assert 3.30 <= gap <= 3.40, gap


def test_golden_bi2se3_three_quintuple_layers(bi2se3: Structure) -> None:
    """Bi2Se3: 3 layers x 5 atoms, thickness 6.7-7.2 Å, vdW gap 2.4-2.8 Å."""
    stats = geom.layer_stats(bi2se3)
    assert stats.n_layers == 3
    assert [len(layer.site_ids) for layer in stats.layers] == [5, 5, 5]
    for layer in stats.layers:
        assert 6.7 <= layer.thickness_A <= 7.2, layer.thickness_A
    assert len(stats.gaps_plane_A) == 3  # cyclic over 3 consecutive pairs
    for gap in stats.gaps_plane_A:
        assert 2.4 <= gap <= 2.8, gap


def test_golden_black_p_normal_along_b(black_p: Structure) -> None:
    """Black P: 2 layers x 4 atoms, thickness 2.0-2.3 Å, normal along b."""
    stats = geom.layer_stats(black_p)
    assert stats.n_layers == 2
    assert [len(layer.site_ids) for layer in stats.layers] == [4, 4]
    for layer in stats.layers:
        assert 2.0 <= layer.thickness_A <= 2.3, layer.thickness_A
    assert stats.normal is not None
    normal = np.asarray(stats.normal)
    # The layer normal is along b (|normal_y| > 0.99), NOT along c.
    assert abs(normal[1]) > 0.99, stats.normal


# --------------------------------------------------------------------------------------
# 2. Independent vacuum cross-check (task 10d item 2)
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["mos2_bulk", "mos2_monolayer", "graphite", "bi2se3", "black_p"])
def test_independent_vacuum_matches_on_fixtures(name: str) -> None:
    """The from-scratch gap agrees with geom.measure_vacuum within 0.01 Å,
    measured along each fixture's own layer normal, and never exceeds the
    cell height along that normal."""
    structure = load_fixture(name)
    stats = geom.layer_stats(structure)
    assert stats.n_layers >= 1, f"{name} lost its layers"
    assert stats.normal is not None
    height = geom.period_along_normal(structure.lattice, stats.normal)
    vacuum = geom.measure_vacuum(structure, stats.normal)
    assert abs(vacuum - independent_vacuum(structure, stats.normal)) <= (
        VACUUM_AGREEMENT_ANG
    )
    assert vacuum <= height + HEIGHT_SLACK_ANG


def test_independent_vacuum_matches_on_tilted_slab(tio2_tilted_slab: Structure) -> None:
    """Same cross-check on a genuinely tilted slab (anatase 101): the surface
    normal is c*, which is not Cartesian z, so only a normal-aware
    measurement can be right."""
    slab = tio2_tilted_slab
    assert slab.num_sites > 0
    normal = np.asarray(geom.c_star_normal(slab.lattice), dtype=float)
    # The cell really is tilted: c* deviates from Cartesian z.
    assert abs(normal[0]) + abs(normal[1]) > 1e-3, normal
    height = geom.period_along_normal(slab.lattice, normal)
    vacuum = geom.measure_vacuum(slab, normal)
    assert abs(vacuum - independent_vacuum(slab, normal)) <= VACUUM_AGREEMENT_ANG
    assert vacuum <= height + HEIGHT_SLACK_ANG


@pytest.mark.parametrize(
    "name", ["mos2_bulk", "mos2_monolayer", "graphite", "bi2se3", "black_p"]
)
def test_vacuum_never_exceeds_cell_height(name: str) -> None:
    """Explicit height invariant (task10d item 2, second half): the measured
    gap is bounded by the projection period on every fixture, including the
    wrap-around gap."""
    structure = load_fixture(name)
    for normal in (
        geom.layer_stats(structure).normal,
        geom.c_star_normal(structure.lattice),
        (0.0, 0.0, 1.0),
    ):
        assert normal is not None
        height = geom.period_along_normal(structure.lattice, normal)
        assert geom.measure_vacuum(structure, normal) <= height + HEIGHT_SLACK_ANG


# --------------------------------------------------------------------------------------
# 3. Mutation tests (task 10d item 3): a corrupted structure must be caught
# --------------------------------------------------------------------------------------


def test_mutation_s_atom_into_mo_plane_overlaps(mos2_bulk: Structure) -> None:
    """Move one S atom into the Mo plane, onto a Mo site of its own layer:
    validate.validate_structure must raise the overlap error (E001-class
    ValueError: hard distance floor / overlapping atoms)."""
    stats = geom.layer_stats(mos2_bulk)
    layer_ids = list(stats.layers[0].site_ids)
    mo_site = next(
        i for i in layer_ids if mos2_bulk[i].specie.symbol == "Mo"
    )
    s_site = next(
        i for i in layer_ids if mos2_bulk[i].specie.symbol == "S"
    )
    assert s_site != mo_site
    mutated = mos2_bulk.copy()
    mutated.replace(
        s_site, mutated[s_site].specie, mos2_bulk.frac_coords[mo_site]
    )
    with pytest.raises(
        ValueError,
        match=r"minimum interatomic distance|overlapping atoms",
    ):
        validate.validate_structure(mutated)


def test_mutation_halved_vacuum_drops_image_distance(
    mos2_monolayer: Structure,
) -> None:
    """Halve the monolayer's vacuum: the smallest atom-to-image distance
    across the non-periodic axis must fall with it (roughly halve)."""
    monolayer = mos2_monolayer
    periodic = (True, True, False)  # c is the non-periodic slab axis
    before = geom.image_distances(monolayer, periodic)

    stats = geom.layer_stats(monolayer)
    normal = np.asarray(stats.normal, dtype=float)
    projections = monolayer.cart_coords @ normal
    band_center = (projections.min() + projections.max()) / 2.0
    thickness = stats.layers[0].thickness_A
    old_height = stats.cell_height_A
    assert old_height is not None
    new_height = thickness + (old_height - thickness) / 2.0

    # Same in-plane vectors, c rescaled; the layer is re-centred in the new
    # cell so only the vacuum changes, not the layer geometry.
    matrix = monolayer.lattice.matrix.copy()
    matrix[2] = matrix[2] * (new_height / monolayer.lattice.c)
    shift = normal * (new_height / 2.0 - band_center)
    halved = Structure(
        Lattice(matrix),
        [site.specie for site in monolayer],
        monolayer.cart_coords + shift,
        coords_are_cartesian=True,
    )

    # The mutation only changed the vacuum: still one intact layer.
    halved_stats = geom.layer_stats(halved)
    assert halved_stats.n_layers == 1
    assert abs(
        halved_stats.layers[0].thickness_A - thickness
    ) < VACUUM_AGREEMENT_ANG

    after = geom.image_distances(halved, periodic)
    assert after < before
    assert after == pytest.approx(before / 2.0, abs=VACUUM_AGREEMENT_ANG)


def test_mutation_merged_layers_change_layer_count(mos2_bulk: Structure) -> None:
    """Shift one MoS2 layer by half a cell along c so it bonds to the other:
    the two layers must merge into one, changing the measured layer count."""
    bulk = mos2_bulk
    before = geom.layer_stats(bulk)
    assert before.n_layers == 2

    frac = bulk.frac_coords.copy()
    shifted_ids = list(before.layers[0].site_ids)
    frac[shifted_ids, 2] += 0.5
    merged_structure = Structure(
        bulk.lattice, [site.specie for site in bulk], frac
    )

    after = geom.layer_stats(merged_structure)
    assert after.n_layers != before.n_layers
    assert after.n_layers == 1
    assert len(after.layers[0].site_ids) == 6  # both old layers, one sheet


def test_mutation_atom_shifted_off_layer_breaks_integrity(
    black_p: Structure,
) -> None:
    """Shift one P atom 3 Å along the layer normal: it must leave its layer,
    so the layer count or the layer membership changes."""
    before = geom.layer_stats(black_p)
    assert before.n_layers == 2
    assert before.normal is not None
    before_sizes = [len(layer.site_ids) for layer in before.layers]

    normal = np.asarray(before.normal, dtype=float)
    cart = black_p.cart_coords.copy()
    cart[0] += normal * 3.0
    shifted = Structure(
        black_p.lattice,
        [site.specie for site in black_p],
        cart,
        coords_are_cartesian=True,
    )

    after = geom.layer_stats(shifted)
    after_sizes = [len(layer.site_ids) for layer in after.layers]
    assert after.n_layers != before.n_layers or after_sizes != before_sizes
    # And the moved atom is no longer part of an intact 4-atom puckered
    # layer: its old layer lost it.
    intact_layers = [size for size in after_sizes if size == 4]
    site_0_in_a_layer = any(0 in layer.site_ids for layer in after.layers)
    assert not (site_0_in_a_layer and len(intact_layers) == 2), (
        f"site 0 still measured as part of two intact layers: {after_sizes}"
    )
