"""Tests for app.builder core — resolve_source, supercell, slab, cell conversion.

No network: Materials Project lookups run under ``DEV_MOCK=1`` (set by
``conftest.py`` before ``app`` is imported), which serves the TiO2 polymorph
mocks from :mod:`app.mp_client`. Everything else is deterministic pymatgen
geometry (AGENTS.md §5, §13).
"""

from __future__ import annotations

import random

import pytest
from pymatgen.core import Structure

from app import builder, geom, mp_client
from app.intent import (
    Intent,
    SlabOp,
    Source,
    SupercellOp,
)

# Guard the no-network promise of this test module.
assert mp_client.DEV_MOCK, "DEV_MOCK must be 1 (conftest.py) so no MP call is made"


def tio2_intent(**overrides) -> Intent:
    """Anatase TiO2 by formula, defaulting to the conventional cell."""
    source = overrides.pop("source", None) or Source(kind="formula", value="TiO2")
    return Intent(source=source, **overrides)


def slab_thickness_gap(structure: Structure) -> tuple[float, float]:
    """(slab thickness, vacuum gap) along c, both in Å."""
    z = [site.coords[2] for site in structure]
    thickness = max(z) - min(z)
    return thickness, structure.lattice.c - thickness


# --------------------------------------------------------------------------------------
# resolve_source: formula -> conventional / primitive cells (AGENTS.md §5.1, §5.2)
# --------------------------------------------------------------------------------------


def test_formula_conventional_anatase_12_sites():
    out = builder.build(tio2_intent(cell="conventional"))
    assert isinstance(out.structure, Structure)
    assert out.structure.num_sites == 12
    assert out.structure.composition.reduced_formula == "TiO2"
    assert out.mp_id == "mp-test-1"  # mock ground state (e_above_hull = 0)
    # Builder notes come after the intent's (empty) assumptions.
    assert any("mp-test-1" in a for a in out.assumptions)
    assert isinstance(out.warnings, list)


def test_anatase_lattice_parameters():
    # Anatase TiO2: a ≈ 3.784 Å, c ≈ 9.515 Å
    out = builder.build(tio2_intent(cell="conventional"))
    a, b, c = out.structure.lattice.abc
    assert a == pytest.approx(3.784, abs=0.05)
    assert b == pytest.approx(3.784, abs=0.05)
    assert c == pytest.approx(9.515, abs=0.05)


def test_primitive_cell_conversion_reduces_sites():
    out = builder.build(tio2_intent(cell="primitive"))
    # Body-centered tetragonal anatase: conventional 12 -> primitive 6.
    assert out.structure.num_sites < 12
    assert out.structure.num_sites == 6
    assert out.structure.composition.reduced_formula == "TiO2"


def test_as_is_cell_matches_mock_entry():
    out = builder.build(tio2_intent(cell="as_is"))
    # The mock builds conventional cells directly, so as_is == conventional.
    assert out.structure.num_sites == 12


# --------------------------------------------------------------------------------------
# resolve_source: prototype / molecule / 2D routing (AGENTS.md §5.7–§5.9)
# --------------------------------------------------------------------------------------


def test_prototype_source_resolves_without_mp():
    source = Source(
        kind="prototype",
        value="rocksalt",
        elements_for_prototype={"A": "Na", "B": "Cl"},
    )
    out = builder.build(Intent(source=source, cell="as_is"))
    assert out.mp_id is None
    assert out.structure.num_sites == 8
    assert out.structure.composition.reduced_formula == "NaCl"
    assert any("rocksalt" in a for a in out.assumptions)


def test_molecule_source_resolves_boxed():
    source = Source(kind="molecule", value="H2O")
    out = builder.build(Intent(source=source))  # cell forced to as_is by Intent
    assert out.mp_id is None
    assert out.structure.num_sites == 3
    assert out.structure.composition.reduced_formula == "H2O"
    # Isolated box: molecule extent + 2 * 10 Å padding on every axis.
    assert out.structure.lattice.is_orthogonal
    assert all(length > 20.0 for length in out.structure.lattice.abc)


def test_2d_formula_routes_to_monolayer_builder():
    source = Source(kind="formula", value="MoS2 monolayer")
    out = builder.build(Intent(source=source))
    assert out.mp_id is None
    assert out.structure.composition.reduced_formula == "MoS2"
    z = [site.coords[2] for site in out.structure]
    gap = out.structure.lattice.c - (max(z) - min(z))
    assert gap >= 15.0  # AGENTS.md §5.9: vacuum enforced along c
    assert any("monolayer" in a for a in out.assumptions)


# --------------------------------------------------------------------------------------
# resolve_source decision order: prototype > molecule > 2D > formula (MP, then
# prototype fallback) > chemsys/mp_id (MP only)
# --------------------------------------------------------------------------------------


def test_prototype_kind_never_touches_mp_even_when_formula_exists(monkeypatch):
    # TiO2 exists in the mock MP (mp-149), but a rutile prototype built from
    # Ti/O must come from the prototype builder alone (decision order rule 1).
    def _fail(*args, **kwargs):  # pragma: no cover - fails the test if called
        raise AssertionError("mp_client.get_structure called for a prototype source")

    monkeypatch.setattr(mp_client, "get_structure", _fail)
    source = Source(
        kind="prototype",
        value="rutile",
        elements_for_prototype={"A": "Ti", "X": "O"},
    )
    out = builder.build(Intent(source=source))
    assert out.mp_id is None
    assert out.structure.num_sites == 6  # rutile conventional cell: 2 Ti + 4 O
    assert out.structure.composition.reduced_formula == "TiO2"


def test_formula_in_mp_uses_mp_and_never_prototypes(monkeypatch):
    # An MP hit must win for kind='formula': the prototype builders are not
    # even consulted (decision order rule 4a).
    def _fail(*args, **kwargs):  # pragma: no cover - fails the test if called
        raise AssertionError("prototypes.build_prototype called for an MP hit")

    monkeypatch.setattr(builder.prototypes, "build_prototype", _fail)
    out = builder.build(tio2_intent(cell="conventional"))
    assert out.mp_id == "mp-test-1"
    assert out.structure.num_sites == 12
    assert any("mp-test-1" in a for a in out.assumptions)


def test_formula_missing_in_mp_falls_back_to_prototype():
    # Mock MP only knows TiO2: NaCl misses and the rocksalt prototype fits
    # (decision order rule 4b), with both fallback assumptions (AGENTS.md §4).
    out = builder.build(Intent(source=Source(kind="formula", value="NaCl")))
    assert out.mp_id is None
    assert out.structure.num_sites == 8  # rocksalt conventional cell
    assert out.structure.composition.reduced_formula == "NaCl"
    assert (
        "Materials Project had no entry for NaCl; fell back to the rocksalt "
        "prototype." in out.assumptions
    )
    assert (
        "Lattice constant estimated from tabulated radii; structure is "
        "unrelaxed." in out.assumptions
    )


def test_formula_missing_everywhere_raises_clarifying_question():
    # 'C' is the canonical ambiguous request (AGENTS.md §4): no mock MP entry
    # and no unambiguous prototype for a lone element — ask, don't guess
    # (decision order rule 4c).
    with pytest.raises(ValueError, match=r"^clarifying_question:"):
        builder.build(Intent(source=Source(kind="formula", value="C")))


@pytest.mark.parametrize(
    "formula, expected",
    [
        ("NaCl", ("rocksalt", {"A": "Na", "B": "Cl"})),
        ("MgO", ("rocksalt", {"A": "Mg", "B": "O"})),
        ("FeO", ("rocksalt", {"A": "Fe", "B": "O"})),
        ("CsCl", ("cscl", {"A": "Cs", "B": "Cl"})),
        ("GaAs", ("zincblende", {"A": "Ga", "B": "As"})),
        ("ZnS", ("zincblende", {"A": "Zn", "B": "S"})),
        ("SiC", ("zincblende", {"A": "Si", "B": "C"})),
        ("TiO2", ("rutile", {"A": "Ti", "X": "O"})),
        ("CaF2", ("fluorite", {"A": "Ca", "X": "F"})),
        ("SrTiO3", ("perovskite", {"A": "Sr", "B": "Ti", "X": "O"})),
        ("KMgF3", ("perovskite", {"A": "K", "B": "Mg", "X": "F"})),
        ("MgAl2O4", ("spinel", {"A": "Mg", "B": "Al", "X": "O"})),
        ("Fe", None),  # lone element: ambiguous (AGENTS.md §4)
        ("C", None),
        ("H2O", None),  # molecular composition: not a prototype
        ("CO", None),
        ("TiS2", None),  # layered dichalcogenide: no Phase 1 prototype
        ("Al2O3", None),  # corundum: not in the prototype list
        ("garbage", None),  # unparsable: ask, don't guess
    ],
)
def test_prototype_for_formula_matches_stoichiometry(formula, expected):
    assert builder._prototype_for_formula(formula) == expected


# --------------------------------------------------------------------------------------
# single-element rule and ambiguous-prototype clarifying questions
# --------------------------------------------------------------------------------------


def test_single_element_explicit_prototype_builds():
    # The bare-element ambiguity only applies to the formula fallback: an
    # explicit kind="prototype" request must always build (AGENTS.md §4/§5.7).
    source = Source(
        kind="prototype",
        value="diamond",
        elements_for_prototype={"A": "Si"},
    )
    out = builder.build(Intent(source=source, cell="as_is"))
    assert out.structure.num_sites == 8  # diamond conventional cell
    assert out.structure.composition.reduced_formula == "Si"
    assert out.mp_id is None


def test_bare_nacl_mp_miss_resolves_rocksalt():
    # Mock MP only knows TiO2, so bare NaCl misses and the rocksalt
    # prototype fits unambiguously.
    out = builder.build(Intent(source=Source(kind="formula", value="NaCl")))
    assert out.mp_id is None
    assert out.structure.composition.reduced_formula == "NaCl"
    assert out.structure.num_sites == 8  # rocksalt conventional cell
    assert any("estimated" in a for a in out.assumptions)


def test_bare_mgo_mp_miss_resolves_rocksalt():
    out = builder.build(Intent(source=Source(kind="formula", value="MgO")))
    assert out.mp_id is None
    assert out.structure.composition.reduced_formula == "MgO"
    assert out.structure.num_sites == 8  # rocksalt conventional cell
    assert any("rocksalt" in a for a in out.assumptions)


def test_bare_gaas_mp_miss_resolves_zincblende():
    out = builder.build(Intent(source=Source(kind="formula", value="GaAs")))
    assert out.mp_id is None
    assert out.structure.composition.reduced_formula == "GaAs"
    assert out.structure.num_sites == 8  # zincblende conventional cell
    assert any("zincblende" in a for a in out.assumptions)


def test_bare_cscl_mp_miss_resolves_cscl():
    out = builder.build(Intent(source=Source(kind="formula", value="CsCl")))
    assert out.mp_id is None
    assert out.structure.composition.reduced_formula == "CsCl"
    assert out.structure.num_sites == 2  # CsCl: one formula unit per cell
    assert any("cscl" in a for a in out.assumptions)


def test_ambiguous_prototype_raises_clarifying_with_options():
    # BeS: the radius ratio (Be2+/S2-) is below the rocksalt floor, so both
    # CN4 polytypes fit. The builder must ask, listing the candidates.
    with pytest.raises(ValueError) as excinfo:
        builder.build(Intent(source=Source(kind="formula", value="BeS")))
    message = str(excinfo.value)
    assert "clarifying_question" in message
    assert "candidate prototypes" in message
    assert "zincblende" in message
    assert "wurtzite" in message


# --------------------------------------------------------------------------------------
# supercell (AGENTS.md §5.3)
# --------------------------------------------------------------------------------------


def test_supercell_vector_2_2_1():
    out = builder.build(
        tio2_intent(cell="conventional", operations=[SupercellOp(op="supercell", scaling=[2, 2, 1])])
    )
    assert out.structure.num_sites == 48  # 12 * 2 * 2 * 1
    a, b, c = out.structure.lattice.abc
    assert a == pytest.approx(2 * 3.784, abs=1e-3)
    assert b == pytest.approx(2 * 3.784, abs=1e-3)
    assert c == pytest.approx(9.515, abs=1e-3)
    assert out.structure.composition.reduced_formula == "TiO2"


@pytest.mark.parametrize(
    "matrix, expected_sites",
    [
        ([[2, 0, 0], [0, 2, 0], [0, 0, 1]], 48),  # det 4
        ([[1, 1, 0], [0, 1, 0], [0, 0, 1]], 12),  # det 1 shear: same atom count
        ([[2, 1, 0], [0, 3, 0], [0, 0, 1]], 72),  # det 6
    ],
    ids=["diagonal-det4", "shear-det1", "mixed-det6"],
)
def test_supercell_matrix_scales_by_determinant(matrix, expected_sites):
    out = builder.build(
        tio2_intent(cell="conventional", operations=[SupercellOp(op="supercell", scaling=matrix)])
    )
    assert out.structure.num_sites == expected_sites
    base = builder.build(tio2_intent(cell="conventional"))
    det = (
        matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
    )
    assert out.structure.num_sites == det * base.structure.num_sites
    assert out.structure.volume == pytest.approx(det * base.structure.volume, rel=1e-6)
    # A det-1 shear keeps the volume: the supercell is just a re-description.
    if det == 1:
        assert out.structure.volume == pytest.approx(base.structure.volume, rel=1e-6)


def test_supercell_is_pure_input_untouched():
    base = builder.build(tio2_intent(cell="conventional"))
    structure = base.structure
    before = structure.copy()
    builder.apply_operation(
        structure,
        SupercellOp(op="supercell", scaling=[3, 3, 1]),
        random.Random(0),
    )
    assert structure.num_sites == before.num_sites
    assert structure.lattice.abc == before.lattice.abc


def test_ops_run_in_list_order():
    # Supercell then slab: the slab is cut from the 2x2x1 supercell, so the
    # (101) termination of a doubled surface cell must carry more atoms per
    # layer than the same slab cut from the base cell (24 sites).
    out = builder.build(
        tio2_intent(
            cell="conventional",
            operations=[
                SupercellOp(op="supercell", scaling=[2, 2, 1]),
                SlabOp(op="slab", miller=[1, 0, 1], min_thickness_ang=12.0, vacuum_ang=15.0),
            ],
        )
    )
    assert out.structure.num_sites > 24  # more than the base-cell slab


# --------------------------------------------------------------------------------------
# slab (AGENTS.md §5.4)
# --------------------------------------------------------------------------------------


def test_slab_has_vacuum_along_c():
    out = builder.build(
        tio2_intent(
            cell="conventional",
            operations=[
                SlabOp(op="slab", miller=[1, 0, 1], min_thickness_ang=12.0, vacuum_ang=15.0)
            ],
        )
    )
    slab = out.structure
    assert slab.num_sites > 0
    # Symmetric terminations can be slightly non-stoichiometric (a mirrored
    # (101) anatase slab is O-rich), so check the element set, not 1:2.
    assert {str(el) for el in slab.composition} == {"Ti", "O"}
    thickness, gap = slab_thickness_gap(slab)
    assert slab.lattice.c >= 20.0  # 12 Å slab + 15 Å vacuum, plus centering slack
    assert gap >= 15.0  # requested vacuum honoured
    assert thickness > 0.0


def test_slab_symmetric_false_terminations():
    out = builder.build(
        tio2_intent(
            cell="conventional",
            operations=[
                SlabOp(
                    op="slab",
                    miller=[1, 0, 1],
                    min_thickness_ang=12.0,
                    vacuum_ang=15.0,
                    symmetric=False,
                )
            ],
        )
    )
    assert out.structure.num_sites > 0
    _, gap = slab_thickness_gap(out.structure)
    assert gap >= 15.0


def test_slab_miller_zero_rejected_by_intent():
    with pytest.raises(Exception):
        SlabOp(op="slab", miller=[0, 0, 0])


# --------------------------------------------------------------------------------------
# apply_operation dispatch
# --------------------------------------------------------------------------------------
# strain / perturb / box_molecule dispatch is covered by
# tests/test_builder_strain_etc.py (Phase 2 task d); every op in the
# Operation union is now implemented, so the NotImplementedError fallback is
# unreachable through a validated intent.


# --------------------------------------------------------------------------------------
# build: seed handling, assumptions, clarifying guard
# --------------------------------------------------------------------------------------


def test_build_returns_and_reuses_seed():
    out = builder.build(tio2_intent(cell="conventional"), seed=42)
    assert out.seed == 42
    again = builder.build(tio2_intent(cell="conventional"), seed=42)
    assert again.seed == 42
    assert again.structure.num_sites == out.structure.num_sites


def test_build_autogenerates_seed_when_none():
    out = builder.build(tio2_intent(cell="conventional"))
    assert 0 <= out.seed < 2**32


def test_build_prepends_intent_assumptions():
    intent = tio2_intent(
        cell="conventional",
        assumptions=["Interpreted 'anatase TiO2' as mp-test-1 ground state"],
    )
    out = builder.build(intent)
    assert out.assumptions[0] == "Interpreted 'anatase TiO2' as mp-test-1 ground state"
    assert len(out.assumptions) > 1  # builder notes appended after


def test_build_rejects_clarifying_question_intent():
    intent = Intent(
        source=Source(kind="formula", value="C"),
        clarifying_question="Graphite or diamond?",
        confidence=0.4,
    )
    with pytest.raises(ValueError, match="clarifying_question"):
        builder.build(intent)


def test_build_accepts_raw_intent_dict():
    out = builder.build(
        {
            "source": {"kind": "formula", "value": "TiO2"},
            "cell": "conventional",
            "confidence": 1.0,
        }
    )
    assert out.structure.num_sites == 12


# --------------------------------------------------------------------------------------
# Additional routing tests
# --------------------------------------------------------------------------------------


def test_2d_bare_mos2_does_not_route_to_monolayer():
    # Bare "MoS2" (no 2D keyword) should NOT route to the 2D builder.
    # Mock MP has no entry for MoS2, and no Phase 1 prototype fits AX2
    # dichalcogenides, so the builder raises clarifying_question.
    with pytest.raises(ValueError, match=r"^clarifying_question:"):
        builder.build(
            Intent(
                source=Source(kind="formula", value="MoS2"), cell="as_is"
            )
        )


def test_2d_mos2_monolayer_routes_to_2d():
    # "MoS2 monolayer" (with keyword) MUST route to the 2D builder.
    source = Source(kind="formula", value="MoS2 monolayer")
    out = builder.build(Intent(source=source))
    assert out.mp_id is None
    assert out.structure.composition.reduced_formula == "MoS2"
    z = [site.coords[2] for site in out.structure]
    gap = out.structure.lattice.c - (max(z) - min(z))
    assert gap >= 15.0  # AGENTS.md §5.9: vacuum enforced along c
    assert any("monolayer" in a for a in out.assumptions)


def test_pinned_polymorph_no_match_raises_clarifying():
    # "TiO2" with polymorph_hint "brookite" (spacegroup 61) and
    # selection="lowest_ehull_matching_hint" must raise clarifying_question
    # when MP has no matching candidate (anatase 141, rutile 136, no brookite).
    source = Source(
        kind="formula",
        value="TiO2",
        polymorph_hint="brookite",
        selection="lowest_ehull_matching_hint",
    )
    intent = Intent(source=source)
    with pytest.raises(ValueError, match=r"^clarifying_question:"):
        builder.build(intent)


def test_nano3_not_perovskite():
    # NaNO3 has stoichiometry 1:1:3 but is *not* a perovskite (no A-B-X
    # arrangement). No prototype fallback, so clarifying_question.
    with pytest.raises(ValueError, match=r"^clarifying_question:"):
        builder.build(
            Intent(
                source=Source(kind="formula", value="NaNO3"), cell="as_is"
            )
        )


def test_caco3_not_perovskite():
    # CaCO3 has stoichiometry 1:1:3 but calcite is *not* cubic perovskite.
    # No prototype fallback, so clarifying_question.
    with pytest.raises(ValueError, match=r"^clarifying_question:"):
        builder.build(
            Intent(
                source=Source(kind="formula", value="CaCO3"), cell="as_is"
            )
        )


def test_single_element_raises_clarifying():
    # Single-element formulas have no prototype (ambiguous: graphite/diamond
    # for C, fcc/bcc/hcp for Fe). Clarifying_question, not a guess.
    with pytest.raises(ValueError, match=r"^clarifying_question:"):
        builder.build(
            Intent(
                source=Source(kind="formula", value="Si"), cell="as_is"
            )
        )


# --------------------------------------------------------------------------------------
# build -> validate integration: errors propagate, warnings pass through (§7)
# --------------------------------------------------------------------------------------


def diamond_si_intent(lattice_constant_ang: float) -> Intent:
    """Diamond Si prototype with an explicit (possibly unphysical) ``a``."""
    source = Source(
        kind="prototype",
        value="diamond",
        elements_for_prototype={"A": "Si"},
        lattice_constant_ang=lattice_constant_ang,
    )
    return Intent(source=source, cell="as_is")


def test_build_validation_error_raises_with_reason():
    # a = 1.0 A puts the Si-Si bond at sqrt(3)/4 A = 0.433 A, below the
    # 0.7 A hard floor (the 1.0 A lattice vectors themselves are legal).
    # builder.build must let the validator's ValueError propagate with a
    # reason naming the offending distance, never swallow it.
    with pytest.raises(ValueError, match=r"0\.7|0\.6x|minimum interatomic"):
        builder.build(diamond_si_intent(lattice_constant_ang=1.0))


def test_build_validation_warning_passes_through():
    # a = 4.0 A (vs 5.43 A relaxed) keeps every distance above the hard
    # floors, but the Si-Si bond sits at 1.732 A = 0.78x the covalent-radii
    # sum: advisory only, so the build succeeds and the warning flows into
    # BuildOutput.warnings verbatim.
    out = builder.build(diamond_si_intent(lattice_constant_ang=4.0))
    assert out.structure.num_sites == 8  # diamond conventional cell
    assert out.warnings, "expected the too-short-bond warning"
    assert any(
        "suspected too-short" in warning or "0." in warning
        for warning in out.warnings
    )


# --------------------------------------------------------------------------------------
# measured facts (Task 3): assumptions report the FINAL structure, and intent
# assumptions that contradict the measurement become warnings
# --------------------------------------------------------------------------------------


def test_measured_final_structure_note_reports_real_geometry():
    out = builder.build(tio2_intent(cell="conventional"))
    note = next(a for a in out.assumptions if a.startswith("Measured final structure:"))
    assert "TiO2" in note
    assert "12 atoms" in note
    a, b, c = out.structure.lattice.abc
    alpha, beta, gamma = out.structure.lattice.angles
    assert f"a={a:.3f}" in note
    assert f"b={b:.3f}" in note
    assert f"c={c:.3f}" in note
    assert f"alpha={alpha:.2f}" in note
    assert f"beta={beta:.2f}" in note
    assert f"gamma={gamma:.2f}" in note


def test_measured_final_structure_note_follows_operations():
    # The note must describe the structure AFTER the supercell, not the source.
    out = builder.build(
        tio2_intent(
            cell="conventional",
            operations=[SupercellOp(op="supercell", scaling=[3, 3, 1])],
        )
    )
    assert out.structure.num_sites == 108
    note = next(a for a in out.assumptions if a.startswith("Measured final structure:"))
    assert "108 atoms" in note
    a, _b, _c = out.structure.lattice.abc
    assert f"a={a:.3f}" in note  # 3x the conventional a


def test_measured_slab_note_reports_one_connected_sheet():
    # Bonded-sheet semantics (SPEC_STRUCTURES_V2 §3): the note counts 2D
    # bonded components — one connected sheet — never distinct atomic
    # planes (the old z-bucket count called this slab "16 layers").
    out = builder.build(
        tio2_intent(
            cell="conventional",
            operations=[
                SlabOp(op="slab", miller=[1, 0, 1], min_thickness_ang=12.0, vacuum_ang=15.0)
            ],
        )
    )
    note = next(a for a in out.assumptions if a.startswith("Measured slab:"))
    # Vacuum along the true c* normal, wrap-around included — the same
    # measurement validate.py enforces (SPEC_STRUCTURES_V2 §4). The naive
    # Cartesian-z gap (lattice.c - z extent) misreads this slab as 20.81 Å
    # because a/b are tilted (alpha ≈ 94°), so the surface normal is c*,
    # not z; the true normal gap is smaller and the note reports it.
    gap = geom.measure_vacuum(out.structure, geom.c_star_normal(out.structure.lattice))
    assert 15.0 <= gap  # at least the requested vacuum
    # Layer count from the bond graph, not from clustering atom heights.
    layers = geom.layer_stats(out.structure).n_layers
    assert layers == 1  # layer_stats returns 1: the slab is one connected sheet
    assert f"{layers} connected sheet" in note
    assert f"{gap:.2f} Å vacuum along c" in note


def test_measured_slab_note_without_slab_op_when_vacuum_above_5a():
    # A 2D monolayer has > 5 A vacuum along c but no slab op: the measured
    # note must still report the vacuum and layer count.
    out = builder.build(Intent(source=Source(kind="formula", value="MoS2 monolayer")))
    _, gap = slab_thickness_gap(out.structure)
    assert gap > 5.0
    assert any(a.startswith("Measured slab:") for a in out.assumptions)


def test_bulk_structure_has_no_measured_slab_note():
    # A conventional bulk cell has no vacuum along c: no slab note.
    out = builder.build(tio2_intent(cell="conventional"))
    assert not any(a.startswith("Measured slab:") for a in out.assumptions)


def test_intent_atom_count_mismatch_warns():
    intent = tio2_intent(
        cell="conventional",
        assumptions=["Supercell built; the final cell has 107 atoms"],
    )
    out = builder.build(intent)
    assert out.structure.num_sites == 12
    assert any(
        "stated 107 atoms but measured structure has 12 atoms; "
        "using measured value" in warning
        for warning in out.warnings
    )


def test_matching_intent_atom_count_does_not_warn():
    intent = tio2_intent(
        cell="conventional",
        assumptions=["Conventional anatase cell with 12 atoms"],
    )
    out = builder.build(intent)
    assert not any("using measured value" in warning for warning in out.warnings)


def test_slab_vacuum_mismatch_warns():
    intent = tio2_intent(
        cell="conventional",
        operations=[
            SlabOp(op="slab", miller=[1, 0, 1], min_thickness_ang=12.0, vacuum_ang=15.0)
        ],
        assumptions=["Slab with 25 Å of vacuum separating periodic images"],
    )
    out = builder.build(intent)
    _, gap = slab_thickness_gap(out.structure)
    assert 15.0 <= gap < 24.5  # measured vacuum genuinely differs from 25 Å
    assert any(
        "Å vacuum but measured structure has" in warning
        and "using measured value" in warning
        for warning in out.warnings
    )


def test_canned_assumptions_never_trigger_measured_warnings():
    # The normal canned/prose assumptions carry no atom-count / layer /
    # vacuum number patterns, so the comparison must stay silent.
    intent = tio2_intent(
        cell="conventional",
        assumptions=["Interpreted 'anatase TiO2' as the I4_1/amd polymorph"],
        operations=[SupercellOp(op="supercell", scaling=[2, 2, 1])],
    )
    out = builder.build(intent)
    assert not any("using measured value" in warning for warning in out.warnings)


def test_build_does_not_mutate_intent():
    intent = tio2_intent(
        cell="conventional",
        assumptions=["Interpreted 'anatase TiO2' as the I4_1/amd polymorph"],
        operations=[SupercellOp(op="supercell", scaling=[2, 2, 1])],
    )
    snapshot = intent.model_dump()
    builder.build(intent, seed=1)
    assert intent.model_dump() == snapshot
