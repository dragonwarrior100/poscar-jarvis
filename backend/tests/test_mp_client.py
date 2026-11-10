"""Tests for app.mp_client — all DEV_MOCK, zero network (AGENTS.md §3, §13).

conftest.py sets DEV_MOCK=1 before app imports, so mp_client.DEV_MOCK is True.
The real-mode branches (MPRester) are deliberately untested here: no secrets
exist locally, live checks happen in the cluster via /api/diagnostics.
"""

from __future__ import annotations

import pytest
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from app import mp_client
from app.intent import Source


# --------------------------------------------------------------------------------------
# fetch_material
# --------------------------------------------------------------------------------------


def test_fetch_material_reads_fixture():
    data = mp_client.fetch_material("mp-test-1")
    assert data["material_id"] == "mp-test-1"
    assert data["formula_pretty"] == "TiO2"
    assert data["nsites"] == 12
    assert data["spacegroup"] == "I4_1/amd"
    assert data["energy_above_hull"] == 0.0


def test_fetch_material_mock_table_fallback():
    # No fixture file for mp-test-2, but the in-code mock table knows it.
    data = mp_client.fetch_material("mp-test-2")
    assert data["material_id"] == "mp-test-2"
    assert data["formula_pretty"] == "TiO2"
    assert data["spacegroup"] == "P4_2/mnm"
    assert data["nsites"] == 6


def test_fetch_material_unknown_id_still_returns_row():
    # Existing diagnostics-safe behavior: unknown mock ids return a stub row
    # instead of raising.
    data = mp_client.fetch_material("mp-999999")
    assert data["material_id"] == "mp-999999"
    assert "nsites" in data


def test_dev_mock_is_on():
    assert mp_client.DEV_MOCK is True


# --------------------------------------------------------------------------------------
# search_materials
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("query", ["TiO2", "tio2", "Ti-O"])
def test_search_materials_tio2(query):
    results = mp_client.search_materials(query)
    assert len(results) >= 2
    ids = {r["mp_id"] for r in results}
    assert {"mp-test-1", "mp-test-2"} <= ids
    for row in results:
        assert set(row) == {
            "mp_id",
            "formula",
            "spacegroup",
            "spacegroup_number",
            "e_above_hull",
            "nsites",
        }
        assert row["formula"] == "TiO2"


def test_search_materials_sorted_by_e_above_hull():
    results = mp_client.search_materials("TiO2")
    ehulls = [r["e_above_hull"] for r in results]
    assert ehulls == sorted(ehulls)
    assert results[0]["mp_id"] == "mp-test-1"  # anatase is the mock ground state


def test_search_materials_unknown_formula_is_empty():
    assert mp_client.search_materials("Fe2O3") == []
    assert mp_client.search_materials("Li-Fe-P-O") == []


def test_search_materials_mp_id_query():
    results = mp_client.search_materials("mp-test-2")
    assert [r["mp_id"] for r in results] == ["mp-test-2"]


# --------------------------------------------------------------------------------------
# get_structure — formula / polymorph path
# --------------------------------------------------------------------------------------


def test_get_structure_anatase_by_hint():
    src = Source(kind="formula", value="TiO2", polymorph_hint="anatase")
    struct, mp_id = mp_client.get_structure(src, "as_is")
    assert isinstance(struct, Structure)
    assert mp_id == "mp-test-1"
    assert len(struct) == 12
    assert struct.composition.reduced_formula == "TiO2"
    sg = SpacegroupAnalyzer(struct, symprec=0.01)
    assert sg.get_space_group_symbol() == "I4_1/amd"
    assert sg.get_space_group_number() == 141


def test_get_structure_rutile_by_hint():
    src = Source(kind="formula", value="TiO2", polymorph_hint="rutile")
    struct, mp_id = mp_client.get_structure(src, "as_is")
    assert mp_id == "mp-test-2"
    assert len(struct) == 6
    sg = SpacegroupAnalyzer(struct, symprec=0.01)
    assert sg.get_space_group_number() == 136


def test_get_structure_by_spacegroup_number_hint():
    src = Source(kind="formula", value="TiO2", polymorph_hint="rutile")
    src2 = Source(kind="formula", value="TiO2", spacegroup=136)
    struct1, _ = mp_client.get_structure(src, "as_is")
    struct2, _ = mp_client.get_structure(src2, "as_is")
    assert len(struct1) == len(struct2) == 6


def test_get_structure_ground_state_default_is_anatase():
    # No hint: lowest e_above_hull (mp-test-1, anatase) must be picked.
    src = Source(kind="formula", value="TiO2")
    struct, mp_id = mp_client.get_structure(src, "as_is")
    assert mp_id == "mp-test-1"
    assert len(struct) == 12


def test_get_structure_chemsys_source():
    src = Source(kind="chemsys", value="Ti-O")
    struct, mp_id = mp_client.get_structure(src, "as_is")
    assert mp_id == "mp-test-1"
    assert struct.composition.reduced_formula == "TiO2"


def test_get_structure_accepts_dict_source():
    struct, mp_id = mp_client.get_structure(
        {"kind": "formula", "value": "TiO2", "polymorph_hint": "anatase"}, "as_is"
    )
    assert mp_id == "mp-test-1"
    assert len(struct) == 12


# --------------------------------------------------------------------------------------
# get_structure — mp_id path and cell conversion
# --------------------------------------------------------------------------------------


def test_get_structure_mp_id_anatase():
    struct, mp_id = mp_client.get_structure(
        Source(kind="mp_id", value="mp-test-1"), "as_is"
    )
    assert mp_id == "mp-test-1"
    assert len(struct) == 12


def test_get_structure_mp_id_rutile():
    struct, mp_id = mp_client.get_structure(
        Source(kind="mp_id", value="mp-test-2"), "as_is"
    )
    assert mp_id == "mp-test-2"
    assert len(struct) == 6


def test_primitive_cell_has_fewer_or_equal_sites():
    conv, _ = mp_client.get_structure(
        Source(kind="mp_id", value="mp-test-1"), "conventional"
    )
    prim, _ = mp_client.get_structure(Source(kind="mp_id", value="mp-test-1"), "primitive")
    assert len(prim) <= len(conv)
    assert len(prim) == 6  # body-centered tetragonal: half of 12
    # Same composition, both are valid TiO2 cells.
    assert prim.composition.reduced_formula == "TiO2"
    assert conv.composition.reduced_formula == "TiO2"


def test_conventional_cell_roundtrip_same_size():
    struct, _ = mp_client.get_structure(
        Source(kind="mp_id", value="mp-test-1"), "conventional"
    )
    assert len(struct) == 12
    sg = SpacegroupAnalyzer(struct, symprec=0.01)
    assert sg.get_space_group_symbol() == "I4_1/amd"


def test_as_is_matches_conventional_for_mock():
    # Mock structures are built as conventional cells, so as_is == conventional.
    as_is, _ = mp_client.get_structure(Source(kind="mp_id", value="mp-test-2"), "as_is")
    conv, _ = mp_client.get_structure(Source(kind="mp_id", value="mp-test-2"), "conventional")
    assert len(as_is) == len(conv) == 6


# --------------------------------------------------------------------------------------
# Error paths
# --------------------------------------------------------------------------------------


def test_get_structure_rejects_prototype_source():
    with pytest.raises(ValueError, match="prototype"):
        mp_client.get_structure(
            Source(kind="prototype", value="rocksalt", elements_for_prototype={"A": "Na", "B": "Cl"}),
            "as_is",
        )


def test_get_structure_rejects_molecule_source():
    with pytest.raises(ValueError, match="molecule"):
        mp_client.get_structure(
            Source(kind="molecule", value="H2O", selection="ground_state"), "as_is"
        )


def test_get_structure_unknown_mock_formula_raises():
    with pytest.raises(ValueError, match="TiO2"):
        mp_client.get_structure(Source(kind="formula", value="Fe2O3"), "as_is")


def test_get_structure_unknown_mock_mp_id_raises():
    with pytest.raises(ValueError, match="mp-123456"):
        mp_client.get_structure(Source(kind="mp_id", value="mp-123456"), "as_is")


def test_get_structure_rejects_bad_cell():
    with pytest.raises(ValueError, match="cell"):
        mp_client.get_structure(Source(kind="mp_id", value="mp-test-1"), "cubic")


def test_get_structure_rejects_non_source_input():
    with pytest.raises(TypeError):
        mp_client.get_structure("mp-test-1", "as_is")  # type: ignore[arg-type]


def test_pick_candidate_hint_not_found_errors_when_required():
    src = Source(
        kind="formula",
        value="TiO2",
        polymorph_hint="wurtzite",
        selection="lowest_ehull_matching_hint",
    )
    with pytest.raises(ValueError, match="wurtzite"):
        mp_client._pick_candidate(src, mp_client.search_materials("TiO2"))


def test_pick_candidate_empty_candidates_raises():
    with pytest.raises(ValueError, match="no Materials Project candidates"):
        mp_client._pick_candidate(Source(kind="formula", value="Fe2O3"), [])


def test_pick_candidate_unmatched_hint_ground_state_falls_back():
    # ground_state + bogus hint: fall back to lowest e_above_hull, not an error.
    src = Source(kind="formula", value="TiO2", polymorph_hint="wurtzite")
    chosen = mp_client._pick_candidate(src, mp_client.search_materials("TiO2"))
    assert chosen["mp_id"] == "mp-test-1"


# --------------------------------------------------------------------------------------
# No-network guarantee
# --------------------------------------------------------------------------------------


def test_no_mp_api_import_in_mock(monkeypatch):
    """Real mode must never trigger in tests: MP_API_KEY absent would raise."""
    monkeypatch.delenv("MP_API_KEY", raising=False)
    # These all succeed in mock mode without any key or network.
    mp_client.fetch_material("mp-test-1")
    mp_client.search_materials("TiO2")
    mp_client.get_structure(Source(kind="formula", value="TiO2"), "primitive")
    import sys

    assert "mp_api" not in sys.modules
