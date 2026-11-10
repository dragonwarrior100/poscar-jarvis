"""Offline tests for the iterative-refinement backend (Task 5).

Everything runs under ``DEV_MOCK=1`` (set in conftest.py): no network, no LLM.
Covers llm.refine's deterministic mock semantics and the POST /api/refine wire
contract. The real-mode Voyager path (wrapper parse + retry loop) shares its
transport and retry machinery with interpret(), which is tested elsewhere.
"""

import os

os.environ.setdefault("DEV_MOCK", "1")

import pytest
from fastapi.testclient import TestClient

from app import llm
from app.intent import (
    InterstitialOp,
    Intent,
    SlabOp,
    StrainOp,
    SubstituteOp,
    SupercellOp,
    VacancyOp,
)
from app.main import app

client = TestClient(app)


# --------------------------------------------------------------------------------------
# fixtures / helpers
# --------------------------------------------------------------------------------------


def _tio2_intent(operations=None, confidence=0.95) -> dict:
    """The canonical '3x3x1 supercell of anatase TiO2 with one oxygen vacancy' intent."""
    return {
        "source": {
            "kind": "formula",
            "value": "TiO2",
            "polymorph_hint": "anatase",
            "selection": "lowest_ehull_matching_hint",
        },
        "cell": "conventional",
        "operations": operations
        if operations is not None
        else [
            {"op": "supercell", "scaling": [3, 3, 1]},
            {"op": "vacancy", "element": "O", "count": 1},
        ],
        "output": {"comment": "anatase TiO2 supercell with one oxygen vacancy"},
        "assumptions": ["Interpreted 'anatase TiO2' as the I4_1/amd polymorph"],
        "confidence": confidence,
    }


def _refine(text: str, previous: dict) -> tuple[Intent, list[str]]:
    return llm.refine(text, Intent.model_validate(previous))


def _ops_of(intent: Intent):
    return intent.operations


# --------------------------------------------------------------------------------------
# llm.refine — DEV_MOCK semantics
# --------------------------------------------------------------------------------------


class TestSupercellRefinement:
    def test_supercell_replaced_in_place(self):
        intent, changes = _refine("make it 4x4x1", _tio2_intent())
        ops = _ops_of(intent)
        assert len(ops) == 2
        assert isinstance(ops[0], SupercellOp)
        assert ops[0].scaling == [4, 4, 1]
        # the vacancy survives, in its original position
        assert isinstance(ops[1], VacancyOp)
        assert ops[1].element == "O" and ops[1].count == 1
        assert changes and any("4x4x1" in c and "3x3x1" in c for c in changes)
        assert intent.confidence == 0.9
        assert intent.clarifying_question is None

    def test_supercell_appended_when_absent(self):
        previous = _tio2_intent(operations=[{"op": "vacancy", "element": "O", "count": 1}])
        intent, changes = _refine("make it 5x5x5", previous)
        ops = _ops_of(intent)
        assert [op.op for op in ops] == ["supercell", "vacancy"]
        assert ops[0].scaling == [5, 5, 5]
        assert any("5x5x5" in c and "added" in c for c in changes)

    def test_previous_intent_not_mutated(self):
        previous = Intent.model_validate(_tio2_intent())
        snapshot = previous.model_dump(mode="json")
        _refine("make it 4x4x1", previous.model_dump(mode="json"))
        assert previous.model_dump(mode="json") == snapshot
        assert previous.operations[0].scaling == [3, 3, 1]


class TestVacancyRefinement:
    def test_add_vacancy_appends(self):
        previous = _tio2_intent(operations=[{"op": "supercell", "scaling": [3, 3, 1]}])
        intent, changes = _refine("add a sulfur vacancy", previous)
        ops = _ops_of(intent)
        vacancy = ops[-1]
        assert isinstance(vacancy, VacancyOp)
        assert vacancy.element == "S"
        assert vacancy.count == 1
        assert any("sulfur" in c.lower() or " S" in c for c in changes)

    def test_add_vacancy_default_is_oxygen_with_count(self):
        previous = _tio2_intent(operations=[{"op": "supercell", "scaling": [2, 2, 2]}])
        intent, changes = _refine("add two more vacancies", previous)
        vacancy = _ops_of(intent)[-1]
        assert isinstance(vacancy, VacancyOp)
        assert vacancy.element == "O"
        assert vacancy.count == 2

    def test_remove_vacancy_deletes_all(self):
        intent, changes = _refine("remove the vacancy", _tio2_intent())
        ops = _ops_of(intent)
        assert not any(isinstance(op, VacancyOp) for op in ops)
        assert any("removed" in c for c in changes)
        # the supercell survives
        assert isinstance(ops[0], SupercellOp)

    def test_remove_vacancy_matches_element(self):
        previous = _tio2_intent(
            operations=[
                {"op": "supercell", "scaling": [3, 3, 1]},
                {"op": "vacancy", "element": "O", "count": 1},
                {"op": "vacancy", "element": "S", "count": 1},
            ]
        )
        intent, changes = _refine("remove the sulfur vacancy", previous)
        ops = _ops_of(intent)
        remaining = [op for op in ops if isinstance(op, VacancyOp)]
        assert len(remaining) == 1
        assert remaining[0].element == "O"
        assert any("S" in c for c in changes)

    def test_remove_missing_vacancy_is_clarifying_not_silent(self):
        previous = _tio2_intent(operations=[{"op": "supercell", "scaling": [3, 3, 1]}])
        intent, changes = _refine("remove the vacancy", previous)
        # nothing was deleted: refuse to pretend instead of returning a no-op
        assert intent.clarifying_question is not None
        assert intent.confidence < 0.6
        assert changes == []


class TestStrainRefinement:
    def test_strain_appended_then_replaced(self):
        previous = _tio2_intent()
        intent, changes = _refine("strain it 2% biaxial", previous)
        strains = [op for op in _ops_of(intent) if isinstance(op, StrainOp)]
        assert len(strains) == 1
        assert strains[0].percent == [2.0, 2.0, 0.0]
        assert any("added" in c for c in changes)

        # refine the refined intent: the new strain REPLACES the old one
        refined_previous = {
            **_tio2_intent(),
            "operations": [op.model_dump() for op in intent.operations],
        }
        intent2, changes2 = _refine("strain it 3% hydrostatic", refined_previous)
        strains2 = [op for op in _ops_of(intent2) if isinstance(op, StrainOp)]
        assert len(strains2) == 1
        assert strains2[0].percent == [3.0, 3.0, 3.0]
        assert any("replaces" in c for c in changes2)

    def test_strain_along_c(self):
        intent, _ = _refine("apply 2% strain along c", _tio2_intent())
        strains = [op for op in _ops_of(intent) if isinstance(op, StrainOp)]
        assert strains[0].percent == [0.0, 0.0, 2.0]


class TestSlabRefinement:
    def test_slab_added_with_defaults(self):
        intent, changes = _refine("make it a slab", _tio2_intent(operations=[]))
        slabs = [op for op in _ops_of(intent) if isinstance(op, SlabOp)]
        assert len(slabs) == 1
        assert any("slab" in c for c in changes)

    def test_slab_replacement_keeps_unspecified_params(self):
        previous = {
            "source": {
                "kind": "formula",
                "value": "TiO2",
                "polymorph_hint": "rutile",
                "selection": "lowest_ehull_matching_hint",
            },
            "cell": "as_is",
            "operations": [
                {
                    "op": "slab",
                    "miller": [1, 1, 0],
                    "min_thickness_ang": 12.0,
                    "vacuum_ang": 20.0,
                }
            ],
            "confidence": 0.9,
        }
        intent, changes = _refine("add 25 angstrom vacuum to the slab", previous)
        slabs = [op for op in _ops_of(intent) if isinstance(op, SlabOp)]
        assert len(slabs) == 1
        assert slabs[0].vacuum_ang == 25.0
        # unspecified parameters are kept, not reset
        assert slabs[0].miller == [1, 1, 0]
        assert slabs[0].min_thickness_ang == 12.0


class TestOtherDefectRefinements:
    def test_add_interstitial_appends(self):
        intent, changes = _refine(
            "add a lithium interstitial",
            _tio2_intent(operations=[{"op": "supercell", "scaling": [2, 2, 2]}]),
        )
        interstitial = _ops_of(intent)[-1]
        assert isinstance(interstitial, InterstitialOp)
        assert interstitial.element == "Li" and interstitial.count == 1
        assert any("interstitial" in c for c in changes)

    def test_add_substitute_best_effort(self):
        intent, changes = _refine(
            "replace one Ti with Nb",
            _tio2_intent(operations=[{"op": "supercell", "scaling": [2, 2, 2]}]),
        )
        subs = [op for op in _ops_of(intent) if isinstance(op, SubstituteOp)]
        assert len(subs) == 1
        assert (subs[0].from_el, subs[0].to_el) == ("Ti", "Nb")
        assert subs[0].count == 1
        assert any("Ti" in c and "Nb" in c for c in changes)


class TestDifferentMaterialAndReroll:
    def test_switch_to_phrase_asks_for_new_chat(self):
        for text in ("switch to NaCl", "I want a different material", "a new material please"):
            intent, changes = _refine(text, _tio2_intent())
            assert intent.clarifying_question is not None
            assert "new chat" in intent.clarifying_question
            assert intent.confidence == 0.3
            assert changes == []

    def test_named_formula_differs_from_source_asks_for_new_chat(self):
        intent, changes = _refine("now build NaCl with a 2x2x2 supercell", _tio2_intent())
        assert intent.clarifying_question is not None
        assert "new chat" in intent.clarifying_question
        assert intent.confidence < 0.6
        assert changes == []

    def test_same_material_formula_is_not_a_new_material(self):
        # "TiO2" matches the previous source value: this is a refinement, not a switch
        intent, changes = _refine("make the TiO2 cell 4x4x1", _tio2_intent())
        assert intent.clarifying_question is None
        assert isinstance(_ops_of(intent)[0], SupercellOp)
        assert _ops_of(intent)[0].scaling == [4, 4, 1]

    def test_reroll_reports_note_without_changing_intent(self):
        previous = Intent.model_validate(_tio2_intent())
        intent, changes = _refine("reroll the defect placement", _tio2_intent())
        assert intent.operations == previous.operations
        assert intent.source == previous.source
        assert any("reroll" in c for c in changes)
        assert intent.confidence == 0.9
        assert intent.clarifying_question is None

    def test_unparseable_request_is_clarifying(self):
        intent, changes = _refine("make it nicer", _tio2_intent())
        assert intent.clarifying_question is not None
        assert "rephrase" in intent.clarifying_question
        assert intent.confidence < 0.6
        assert changes == []


class TestRefineFastPath:
    def test_refine_never_uses_the_fast_path(self):
        # A session is active: the previous intent is the context, so the
        # deterministic fast path must not short-circuit refinement.
        def _boom(text):
            raise AssertionError("fast path must not be used in refine()")

        original = llm._fast_path
        llm._fast_path = _boom
        try:
            intent, changes = llm.refine(
                "make it 4x4x1", Intent.model_validate(_tio2_intent())
            )
        finally:
            llm._fast_path = original
        assert _ops_of(intent)[0].scaling == [4, 4, 1]

    def test_interpret_fast_path_still_works(self):
        intent = llm.interpret("3x3x1 supercell of anatase TiO2 with one oxygen vacancy")
        assert isinstance(intent.operations[0], SupercellOp)


# --------------------------------------------------------------------------------------
# POST /api/refine — wire contract
# --------------------------------------------------------------------------------------


class TestRefineEndpoint:
    def test_refine_returns_intent_and_changes(self):
        r = client.post("/api/refine", json={"text": "make it 4x4x1", "previous_intent": _tio2_intent()})
        assert r.status_code == 200
        data = r.json()
        assert data["intent"]["operations"][0]["scaling"] == [4, 4, 1]
        assert data["intent"]["source"]["value"] == "TiO2"
        assert data["changes"]
        assert data["clarifying_question"] is None
        assert data["assumptions"] == data["intent"]["assumptions"]

    def test_refine_accepts_optional_seed(self):
        r = client.post(
            "/api/refine",
            json={"text": "make it 4x4x1", "previous_intent": _tio2_intent(), "seed": 12345},
        )
        assert r.status_code == 200

    def test_refine_different_material_returns_clarifying_not_error(self):
        # refine never builds: a clarifying result is a 200, not a 422
        r = client.post("/api/refine", json={"text": "switch to NaCl", "previous_intent": _tio2_intent()})
        assert r.status_code == 200
        data = r.json()
        assert data["clarifying_question"] is not None
        assert "new chat" in data["clarifying_question"]
        assert data["changes"] == []

    def test_refine_rejects_unknown_fields(self):
        r = client.post(
            "/api/refine",
            json={"text": "make it 4x4x1", "previous_intent": _tio2_intent(), "bogus": 1},
        )
        assert r.status_code == 422

    def test_refine_rejects_missing_previous_intent(self):
        r = client.post("/api/refine", json={"text": "make it 4x4x1"})
        assert r.status_code == 422

    def test_refine_rejects_invalid_previous_intent(self):
        body = {"text": "make it 4x4x1", "previous_intent": {"source": {"kind": "mp_id", "value": "not-an-id"}}}
        r = client.post("/api/refine", json=body)
        assert r.status_code == 422

    def test_refine_llm_error_maps_to_502(self, monkeypatch):
        def _raise(text, previous_intent):
            raise llm.LLMError("voyager unreachable")

        monkeypatch.setattr(llm, "refine", _raise)
        r = client.post("/api/refine", json={"text": "make it 4x4x1", "previous_intent": _tio2_intent()})
        assert r.status_code == 502

    def test_refined_intent_builds_with_same_seed(self):
        # End-to-end session flow: refine, then build the refined intent with the
        # session seed — defect placement stays reproducible because the client
        # reuses the seed from the previous BuildResult.
        r = client.post("/api/refine", json={"text": "make it 4x4x1", "previous_intent": _tio2_intent(), "seed": 42})
        assert r.status_code == 200
        refined = r.json()["intent"]
        b1 = client.post("/api/build", json={"intent": refined, "seed": 42})
        b2 = client.post("/api/build", json={"intent": refined, "seed": 42})
        assert b1.status_code == b2.status_code == 200
        assert b1.json()["poscar"] == b2.json()["poscar"]
        # 4x4x1 anatase conventional cell = 4*4*1 * 12 sites, minus one vacancy
        assert b1.json()["nsites"] == 191
