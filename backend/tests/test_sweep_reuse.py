"""Alloy reuse must be equivalent to independent, per-case preparation."""

from pathlib import Path
from unittest.mock import patch

import pytest
from pymatgen.core import Lattice, Structure

from app import vasp_prep, workflows
from app.geom import bonding


def test_graph_reuse_rechecks_actual_bonds_and_keeps_components_immutable() -> None:
    bonding._small_components.cache_clear()
    sites = [[0, 0, 0], [0.5, 0.5, 0.5]]
    same = Structure(Lattice.cubic(3.4), ["Fe", "Ni"], sites)
    original = bonding.bonded_components(same, method="cutoff")
    assert len(original) == 1 and original[0].dimensionality == 3
    original.clear()
    # The Fe self-image bonds move, but the shared Ni-Fe bonds span 3D.
    same[0] = "Ni"
    same[1] = "Fe"
    assert bonding.bonded_components(same, method="cutoff")[0].dimensionality == 3
    assert bonding._small_components.cache_info().hits == 1
    same[1] = "H"  # smaller radii break all the bonds at the same sites
    split = bonding.bonded_components(same, method="cutoff")
    assert [comp.dimensionality for comp in split] == [0, 0]
    same[1] = "Ni"
    same.translate_sites([1], [0, 0, 0.45])
    changed = bonding.bonded_components(same, method="cutoff")
    assert changed[0].dimensionality == 2


def test_short_bonds_alone_cannot_prove_a_layer() -> None:
    # Ni-Fe and Ni-Ni in the ab plane span 2D. Only the longer Fe-Fe
    # self-image bonds reach periodic images along c.
    structure = Structure(
        Lattice.tetragonal(3.0, 3.4), ["Fe", "Ni"], [[0, 0, 0], [0.5, 0.5, 0]]
    )
    result = bonding.bonded_components(structure, method="cutoff")
    assert len(result) == 1 and result[0].dimensionality == 3


def test_unrelaxed_grid_reuses_decks_and_keeps_each_poscar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(workflows, "ROOT", tmp_path)
    request = workflows.Request(
        text="Build a 1x1x1 Ni FCC alloy with all compositions of FeNi, 3 orderings each.",
        seed=42,
        research=False,
        mode="off",
        settings={"spacing": 0.4, "potentials": {"Fe": "Fe_pv"}, "encut": 600},
    )
    with patch.object(vasp_prep, "prepare", wraps=vasp_prep.prepare) as prepare:
        uid = workflows.start(request)["id"]
        workflows.RUNS.submit(lambda: None).result(timeout=15)
    state = workflows.status(uid)
    assert state["status"] == "complete"
    assert prepare.call_count == 5  # one per composition, even with different orderings
    assert state["staged"] == 11
    bodies = set()
    for row in state["cases"]:
        if row["status"] == "duplicate":
            continue
        record = workflows._load(tmp_path / uid / (row["id"] + ".json"))
        text = record["poscar"]
        assert record["vasp"] == vasp_prep.prepare(text, request.settings, [])
        bodies.add(text.partition("\n")[2])
        key = vasp_prep.grid_key(text)
        assert key is not None
        lines = text.splitlines()
        lines[2] = "12 0 0"
        assert vasp_prep.grid_key("\n".join(lines)) != key
        lines = text.splitlines()
        lines[8] = "0.142 0.35 0.2 " + lines[8].split()[-1]
        assert vasp_prep.grid_key("\n".join(lines)) != key
        assert (
            vasp_prep.grid_key(text.replace("direct", "Selective dynamics\ndirect"))
            is None
        )
    assert len(bodies) == 11
