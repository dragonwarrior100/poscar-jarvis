"""Task 11b: the builder wires ``geom.extract_layers`` into layer requests.

The Materials Project client is monkeypatched to return the task-10 golden
fixtures — the 2H-MoS2 bulk cell with Mo swapped for W, and graphite — so
the layer path is exercised with zero network (AGENTS.md §3: local
development has no secrets; all live testing happens in the cluster).

Golden values come from task 11 / SPEC §8: one MX2 layer is 3 atoms with
in-plane a between 3.10 and 3.22 Å, one graphene cell is 2 flat atoms with
a = 2.46 ± 0.05 Å, and the requested vacuum (15 Å) is always measured, never
more than the cell height.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest
from pymatgen.core import Composition, Structure

from app import builder, geom, mp_client
from app.intent import Intent, Source, SupercellOp

assert mp_client.DEV_MOCK, "DEV_MOCK must be 1 (conftest.py) so no MP call is made"

FIXTURES = Path(__file__).parent / "fixtures"

#: The builder's 2D vacuum (``prototypes.VACUUM_2D_ANG``); every extraction
#: must measure at least this much vacuum along the layer normal.
VACUUM_ANG = 15.0


def load_fixture(name: str) -> Structure:
    """Load ``tests/fixtures/geom_{name}.json`` (task 10 golden fixtures)."""
    path = FIXTURES / f"geom_{name}.json"
    try:
        return Structure.from_dict(json.loads(path.read_text()))
    except Exception:  # pragma: no cover - only if the pymatgen build changes
        return Structure.from_file(str(path))


def swap_element(structure: Structure, old: str, new: str) -> Structure:
    """A copy of ``structure`` with every ``old`` atom replaced by ``new``."""
    species = [
        new if site.specie.symbol == old else site.specie.symbol
        for site in structure
    ]
    return Structure(structure.lattice, species, structure.frac_coords)


def element_counts(structure: Structure) -> Counter:
    """Element -> atom count, for composition assertions."""
    return Counter(site.specie.symbol for site in structure)


def fake_mp(monkeypatch: pytest.MonkeyPatch, entries: dict[str, Structure]) -> None:
    """Monkeypatch ``mp_client.get_structure``: reduced formula -> fixture.

    The fake mirrors the real client's contract
    ``(source, cell) -> (structure, mp_id)`` and raises ``ValueError`` for
    unknown formulas, exactly like the DEV_MOCK client does.
    """

    def _get_structure(source, cell):  # noqa: ANN001, ANN202 - test double
        value = source.value if isinstance(source, Source) else source["value"]
        formula = Composition(value).reduced_formula
        if formula not in entries:
            raise ValueError(f"no mock Materials Project entry for {value!r}")
        return entries[formula].copy(), f"mp-test-{formula.lower()}"

    monkeypatch.setattr(mp_client, "get_structure", _get_structure)


def vacuum_along_c(structure: Structure) -> float:
    """Measured vacuum along c* — the same measurement the builder reports."""
    return geom.measure_vacuum(structure, geom.c_star_normal(structure.lattice))


@pytest.fixture
def ws2_bulk() -> Structure:
    """The task-10 2H-MoS2 bulk fixture with Mo swapped for W.

    6 atoms (2 W + 4 S), two layers — the SPEC §0 regression cell that the
    deployed app once returned unchanged for "monolayer of WS2".
    """
    return swap_element(load_fixture("mos2_bulk"), "Mo", "W")


@pytest.fixture
def layered_mp(monkeypatch: pytest.MonkeyPatch, ws2_bulk: Structure) -> None:
    """MP mock: WS2 -> 2H WS2 bulk, C -> graphite (graphene's parent)."""
    fake_mp(monkeypatch, {"WS2": ws2_bulk, "C": load_fixture("graphite")})


# --- the SPEC §0 regression: layer requests become layers, not the bulk cell ----------


def test_monolayer_of_ws2_is_three_atoms(layered_mp) -> None:
    out = builder.build(
        Intent(source=Source(kind="formula", value="monolayer of WS2"))
    )
    assert out.mp_id == "mp-test-ws2"  # provenance: the bulk entry
    assert out.structure.num_sites == 3
    assert element_counts(out.structure) == Counter({"W": 1, "S": 2})
    assert geom.layer_stats(out.structure).n_layers == 1
    # Measured geometry (task 11 golden): in-plane a of the 2H cell, and the
    # requested vacuum, never more than the cell height.
    assert 3.10 <= out.structure.lattice.a <= 3.22
    vacuum = vacuum_along_c(out.structure)
    assert VACUUM_ANG - 1e-6 <= vacuum <= out.structure.lattice.c
    # The extraction assumption reports layers, thickness and vacuum — all
    # measured by geom, never copied from the intent.
    note = next(a for a in out.assumptions if "Measured layer stack" in a)
    assert "1 layer(s)" in note
    assert "thickness" in note
    assert f"{vacuum:.2f} Å vacuum" in note
    # The final measured-facts note reports the layer count and vacuum too.
    assert any(a.startswith("Measured slab:") for a in out.assumptions)


def test_4x4x1_monolayer_of_ws2_is_48_atoms(layered_mp) -> None:
    intent = Intent(
        source=Source(kind="formula", value="monolayer of WS2"),
        operations=[SupercellOp(op="supercell", scaling=[4, 4, 1])],
    )
    out = builder.build(intent)
    assert out.structure.num_sites == 48
    assert element_counts(out.structure) == Counter({"W": 16, "S": 32})
    # One layer and the same vacuum survive the in-plane supercell
    # (task 11 item 4).
    assert geom.layer_stats(out.structure).n_layers == 1
    assert VACUUM_ANG - 1e-6 <= vacuum_along_c(out.structure)


def test_bilayer_of_ws2_is_two_layers(layered_mp) -> None:
    out = builder.build(
        Intent(source=Source(kind="formula", value="bilayer of WS2"))
    )
    assert out.structure.num_sites == 6  # both layers of the 2H bulk
    assert geom.layer_stats(out.structure).n_layers == 2
    assert VACUUM_ANG - 1e-6 <= vacuum_along_c(out.structure)


def test_graphene_is_two_flat_atoms(layered_mp) -> None:
    """Graphene resolves its bulk (graphite) and extracts one layer."""
    out = builder.build(Intent(source=Source(kind="formula", value="graphene")))
    assert out.structure.num_sites == 2
    assert element_counts(out.structure) == Counter({"C": 2})
    z = [site.coords[2] for site in out.structure]
    assert max(z) - min(z) < 1e-6  # flat
    assert 2.41 <= out.structure.lattice.a <= 2.51  # 2.46 ± 0.05 (SPEC §8)
    assert geom.layer_stats(out.structure).n_layers == 1


def test_bare_ws2_stays_the_six_atom_bulk(layered_mp, ws2_bulk: Structure) -> None:
    """A bare formula without "monolayer" never routes to layer extraction."""
    out = builder.build(Intent(source=Source(kind="formula", value="WS2")))
    assert out.structure.num_sites == 6  # the 6-atom 2H bulk, unchanged
    assert out.structure.lattice.c == pytest.approx(ws2_bulk.lattice.c)
    assert out.mp_id == "mp-test-ws2"
    assert not any("Measured layer stack" in a for a in out.assumptions)
    # No vacuum was added along c either.
    assert not any(a.startswith("Measured slab:") for a in out.assumptions)


def test_layer_keyword_in_polymorph_hint_routes_to_extraction(layered_mp) -> None:
    """The keyword may live in the hint ("WS2" + hint "monolayer")."""
    source = Source(kind="formula", value="WS2", polymorph_hint="monolayer")
    out = builder.build(Intent(source=source))
    assert out.structure.num_sites == 3


# --- clarifying questions instead of garbage -------------------------------------------


def test_non_layered_bulk_suggests_a_slab_instead() -> None:
    """A 3D material has no layer to extract: ask, suggesting a slab.

    Uses the real DEV_MOCK client (anatase TiO2, a 3D bond graph) — no
    monkeypatch needed.
    """
    with pytest.raises(ValueError, match=r"^clarifying_question:") as excinfo:
        builder.build(
            Intent(source=Source(kind="formula", value="monolayer of TiO2"))
        )
    assert "slab" in str(excinfo.value)


def test_no_bulk_entry_for_unknown_layered_material_asks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MP miss + not a built-in 2D prototype -> clarifying question."""

    def _miss(source, cell):  # noqa: ANN001, ANN202 - test double
        raise ValueError(
            f"no mock Materials Project entry for {source.value!r}"
        )

    monkeypatch.setattr(mp_client, "get_structure", _miss)
    with pytest.raises(ValueError, match=r"^clarifying_question:"):
        builder.build(
            Intent(source=Source(kind="formula", value="monolayer of WS2"))
        )


def test_source_already_one_2d_layer_only_sets_vacuum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An MP entry that is already a single 2D layer is not re-cut.

    Only the vacuum is reset (task 11 item 2): the fixture monolayer has
    ~27 Å of vacuum; the build must measure exactly the builder's 15 Å.
    """
    ws2_monolayer = swap_element(load_fixture("mos2_monolayer"), "Mo", "W")
    fake_mp(monkeypatch, {"WS2": ws2_monolayer})
    out = builder.build(
        Intent(source=Source(kind="formula", value="monolayer of WS2"))
    )
    assert out.structure.num_sites == 3
    assert any("already a single 2D layer" in a for a in out.assumptions)
    assert vacuum_along_c(out.structure) == pytest.approx(VACUUM_ANG, abs=1e-6)
