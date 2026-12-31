"""Golden interfaces, deliberately invalid geometry and offline MP fixtures."""

from __future__ import annotations

import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Structure

from app import builder, geom, match, mp_client, registry, stack, validate
from app.intent import IntentV2, Source

assert mp_client.DEV_MOCK


def sheet(cid: str, name: str = "WS2") -> dict:
    return {"id": cid, "kind": "layer", "source": {"kind": "registry", "value": name}}


def quartz() -> dict:
    return {
        "schema_version": 2,
        "components": [
            sheet("film"),
            {
                "id": "sub",
                "kind": "slab",
                "miller": [0, 0, 1],
                "source": {"kind": "registry", "value": "alpha-quartz"},
                "n_layers": 2,
            },
        ],
        "stack": {
            "order": ["sub", "film"],
            "interfaces": [
                {"between": ["sub", "film"], "gap_A": 3.3, "shift_frac": [0, 0]},
            ],
            "vacuum_A": 21,
            "match": {
                "max_atoms": 400,
                "max_strain_pct": 3,
                "strain_on": ["sub", "film"],
            },
        },
    }


def bilayer() -> dict:
    return {
        "components": [sheet("a"), sheet("b", "MoS2")],
        "stack": {"order": ["a", "b"]},
    }


def test_shared_quartz_ws2_geometry_and_measured_notes() -> None:
    events = []
    request = IntentV2.model_validate(quartz())
    out = builder.build(request, seed=41, progress=events.append)
    s = out.structure
    assert out.seed == 41 and out.mp_id is None
    assert events == [
        "querying_materials_project",
        "building_lattice",
        "matching",
        "applying_operations",
        "validating",
    ]
    assert Counter(s.site_properties["component"]) == {"sub": 72, "film": 27}
    assert s.composition.as_dict() == {"Si": 24, "O": 48, "W": 9, "S": 18}
    assert s.lattice.gamma == pytest.approx(120)
    assert s.lattice.a == pytest.approx(s.lattice.b)
    assert 9.54 < s.lattice.a < 9.8274
    zs = s.cart_coords[:, 2]
    labels = np.array(s.site_properties["component"])
    gap = min(zs[labels == "film"]) - max(zs[labels == "sub"])
    assert gap == pytest.approx(3.3)
    assert geom.measure_vacuum(s, [0, 0, 1]) == pytest.approx(21)
    assert geom.layer_stats(s).n_layers == 2
    notes = "\n".join(out.assumptions)
    assert "2 oriented unit-cell" in notes
    assert "sub: matched matrix [[2, 0], [0, 2]]" in notes
    assert "film: matched matrix [[3, 0], [0, 3]]" in notes
    for length in (4.9137 * 2, 3.18 * 3):
        measured = 100 * (s.lattice.a / length - 1)
        assert abs(measured) <= 3
        assert f"{measured:+.5f}%" in notes
    assert "gap 3.3000 Å" in notes and "21.0000 Å external vacuum" in notes
    assert "W106" in {c.code for c in out.checks}
    assert all(c.severity != "error" for c in out.checks)
    validate.assert_round_trip(s, validate.write_poscar(s, comment="quartz/WS2"))


def test_rigid_quartz_respects_unrounded_limit_and_explicit_film() -> None:
    req = quartz()
    req["stack"]["match"].pop("strain_on")
    with pytest.raises(ValueError, match=r"3%.*400 atoms.*3\.0126%"):
        builder.build(req)
    req["stack"]["match"]["max_strain_pct"] = 3.02
    out = builder.build(req)
    assert out.structure.lattice.a == pytest.approx(2 * 4.9137)
    assert any(c.code == "W101" and "film" in c.message for c in out.checks)
    req["stack"]["match"]["strain_on"] = ["film"]
    req["stack"]["interfaces"] = [{"between": ["sub", "film"]}]
    first = builder.build(req, seed=25)
    second = builder.build(req, seed=25)
    assert first.structure == second.structure
    assert first.assumptions == second.assumptions
    assert any("5×5 shift" in note for note in first.assumptions)
    assert first.structure.lattice.a == pytest.approx(2 * 4.9137)


def test_equivalent_hexagonal_bases_match_without_strain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Express the same physical layer with b' = b+a, changing gamma to 60°.
    original = registry.build("WS2")
    changed = original * [[1, 0, 0], [1, 1, 0], [0, 0, 1]]
    assert changed.lattice.gamma == pytest.approx(60)

    def resolve(source: Source, cell: str) -> tuple[Structure, None, list]:
        return (original if source.value == "WS2" else changed), None, []

    monkeypatch.setattr("app.builder.interfaces.resolve_source", resolve)
    result = builder.build(bilayer())
    assert len(result.structure) == 6
    assert result.structure.lattice.gamma == pytest.approx(120)
    assert result.structure.lattice.a == pytest.approx(original.lattice.a)


def test_pre_and_post_repeats_with_multiple_registry_layers() -> None:
    req = bilayer()
    for c in req["components"]:
        c["repeat"] = [2, 1]
    req["components"][0]["n_layers"] = 2
    req["operations"] = [{"op": "supercell", "scaling": [2, 3, 1]}]
    result = builder.build(req)
    s = result.structure
    assert Counter(s.site_properties["component"]) == {"a": 72, "b": 36}
    assert geom.layer_stats(s).n_layers == 3
    assert s.lattice.a == pytest.approx(4 * 3.18)
    assert s.lattice.b == pytest.approx(3 * 3.18)


@pytest.mark.parametrize("n", [2, 3])
def test_mp_bulk_layer_extraction(monkeypatch: pytest.MonkeyPatch, n: int) -> None:
    parent = Structure.from_dict(
        json.loads((Path(__file__).parent / "fixtures/geom_mos2_bulk.json").read_text())
    )

    def fake_mp(source: Source, cell: str) -> tuple[Structure, str]:
        assert source.value == "mp-2815" and cell == "as_is"
        return parent, source.value

    monkeypatch.setattr(mp_client, "get_structure", fake_mp)
    req = bilayer()
    for count, c in zip((1, n), req["components"], strict=True):
        c.update(source={"kind": "mp_id", "value": "mp-2815"}, n_layers=count)
    out = builder.build(req)
    assert len(parent) == 6
    assert Counter(out.structure.site_properties["component"]) == {"a": 3, "b": 3 * n}
    assert geom.layer_stats(out.structure).n_layers == n + 1
    assert "mp-2815" in " ".join(out.assumptions)


@pytest.mark.parametrize("count", [3, 4])
def test_relative_shifts_are_cumulative(count: int) -> None:
    order = list("abcd"[:count])
    req = {
        "components": [sheet(x) for x in order],
        "stack": {
            "order": order,
            "interfaces": [
                {"between": [lo, hi], "shift_frac": [0.2, 0.1], "gap_A": 3.5}
                for lo, hi in pairwise(order)
            ],
        },
    }
    s = builder.build(req).structure
    positions = np.array(
        [site.frac_coords[:2] for site in s if site.specie.symbol == "W"]
    )
    assert np.allclose(np.diff(positions, axis=0) % 1, [0.2, 0.1])
    assert geom.layer_stats(s).n_layers == count


def test_atom_cap_and_search_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    req = bilayer()
    req["stack"]["match"] = {"max_atoms": 2000}
    req["operations"] = [{"op": "supercell", "scaling": [2, 2, 1]}]
    find = match.find_match

    def capture(*args: object, **kwargs: object) -> dict:
        assert kwargs["max_atoms"] == 100
        assert 0 < kwargs["time_budget_s"] <= 20
        return find(*args, **kwargs)

    monkeypatch.setattr(match, "find_match", capture)
    assert len(builder.build(req).structure) == 24
    req["operations"][0]["scaling"] = [10, 10, 1]
    with pytest.raises(ValueError, match="atom cap"):
        builder.build(req)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("orientation", "search"),
        ("passivation", "H"),
        ("termination", "polar"),
        ("fixed_bottom_layers", 1),
        ("periodic", [True, True, True]),
        ("kind", "ribbon"),
    ],
)
def test_explicitly_unsupported_component_options(field: str, value: object) -> None:
    req = quartz()
    req["components"][1][field] = value
    with pytest.raises(ValueError):
        builder.build(req)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("twist", "untwisted"),
        ("duplicate", "adjacent"),
        ("omitted", "exactly once"),
        ("vertical", "supercell"),
        ("vacuum", "E002"),
        ("overlap", "E001"),
    ],
)
def test_invalid_or_unphysical_stacks(case: str, message: str) -> None:
    req = bilayer()
    spec = req["stack"]
    adjacent = {"between": ["a", "b"], "gap_A": 3.3, "shift_frac": [0, 0]}
    spec["interfaces"] = [adjacent]
    if case == "twist":
        adjacent["twist_deg"] = 15
    elif case == "duplicate":
        spec["interfaces"].append(adjacent)
    elif case == "omitted":
        req["components"].append(sheet("extra"))
    elif case == "vertical":
        req["operations"] = [{"op": "supercell", "scaling": [1, 1, 2]}]
    elif case == "vacuum":
        spec["vacuum_A"] = 4
    else:
        adjacent["gap_A"] = 0.1
    with pytest.raises(ValueError, match=message):
        builder.build(req)


def test_composition_mutation_is_detected(monkeypatch: pytest.MonkeyPatch) -> None:
    assemble = stack.assemble_stack

    def corrupted(*args: object, **kwargs: object) -> Structure:
        s = assemble(*args, **kwargs)
        s.replace_species({"W": "Mo"})
        return s

    monkeypatch.setattr(stack, "assemble_stack", corrupted)
    with pytest.raises(ValueError, match="E004"):
        builder.build(bilayer())
