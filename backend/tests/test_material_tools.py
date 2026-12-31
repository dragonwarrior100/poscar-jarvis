"""Scripted Voyager turns with real geometry, eligibility and validation tools."""

from __future__ import annotations

import copy
import json
import threading

import pytest

from app import campaign_structures as cs
from app import material_tools as tools
from app import mp_client
from app import workflow_ai as ai
from app.intent import Intent, Source

NICKEL = {
    "tool": "build_crystal",
    "intent": {
        "source": {
            "kind": "prototype",
            "value": "fcc",
            "elements_for_prototype": {"A": "Ni"},
        },
        "cell": "conventional",
    },
}
DOUBLE = {
    "tool": "apply_operation",
    "operation": {"op": "supercell", "scaling": [2, 2, 2]},
}
MIX = {
    "tool": "enumerate_compositions",
    "host": "Ni",
    "elements": ["Fe", "Ni", "Zn", "Cr"],
    "replicas": 3,
}
SURFACE = {
    "tool": "build_surface",
    "surface": {
        "metal": "Ni",
        "facet": "fcc111",
        "size": [2, 2, 3],
        "fixed_bottom_layers": 1,
    },
}
UPLOAD = """This is a private upload
1.0
0 2.715 2.715
2.715 0 2.715
2.715 2.715 0
Si
2
Direct
0 0 0
0.25 0.25 0.25
"""


def run(monkeypatch, *replies, text="test", previous=None, uploads=(), base=None):
    events = []
    context = threading.Event()
    context.material_session = tools.Session(
        list(uploads), 73, lambda *a: events.append(a)
    )
    transcript = []

    def ask(system, payload, **kw):
        assert kw["abandoned"] is context
        assert "enumerate_compositions" in system
        assert UPLOAD.splitlines()[0] not in json.dumps(payload)
        transcript.append(copy.deepcopy(payload))
        return replies[len(transcript) - 1]

    monkeypatch.setattr(ai, "ask_json", ask)
    result = ai.plan(
        text,
        base,
        previous,
        [str(i) for i, _ in enumerate(uploads)],
        None,
        False,
        abandoned=context,
    )
    assert len(transcript) == len(replies)
    return result, context.material_session, transcript, events


def test_one_turn_exhaustive_lazy(monkeypatch):
    result, session, _, events = run(
        monkeypatch,
        {"calls": [NICKEL, DOUBLE, MIX]},
        text="I need all compositions with three replicas",
    )
    assert len(result.model_dump_json()) < 2000 and result.series[0].count() == 19635
    assert result.series[0].grid.sites == 32
    assert any(
        event[0] == "Enumerate compositions" and "6,545" in event[1] for event in events
    )
    factory = cs.Factory(result, [])
    factory.cache.update(session.cache)
    with monkeypatch.context() as guard:
        guard.setattr(
            cs.builder,
            "build",
            lambda *a, **k: pytest.fail("repeated source resolution"),
        )
        assert factory.build(next(cs.expand(result, 73)))["nsites"] == 32
    assert sum(1 for _ in cs.expand(result, 73)) == 19635
    revised, _, history, _ = run(
        monkeypatch,
        {
            "calls": [
                {"tool": "reuse_series", "number": 1},
                {"tool": "set_replicas", "replicas": 2},
            ]
        },
        text="two arrangements instead",
        previous=result,
    )
    assert len(json.dumps(history)) < 6000
    assert result.series[0].replicas == 3 and revised.series[0].count() == 13090


def test_inspect_eligibility_then_edit_and_adsorb(monkeypatch):
    mix = {
        **MIX,
        "elements": ["Ni", "Cu"],
        "top_layers": 1,
        "step_percent": 25,
        "replicas": 2,
    }
    guest = {
        "tool": "place_adsorbates",
        "adsorbates": [
            None,
            {"species": "CO", "anchor": "C", "height": 1.9, "site": "ontop"},
        ],
    }
    result, session, history, _ = run(
        monkeypatch,
        {"calls": [SURFACE, mix, {"tool": "inspect_structure"}]},
        {"calls": [guest]},
    )
    facts = history[1]["measured"][0]
    assert (
        facts["eligible_sites"] == 4
        and facts["parent_atoms"] == 12
        and facts["compositions"] == 5
    )
    assert result.series[0].count() == 20
    f = cs.Factory(result, [])
    f.cache.update(session.cache)
    it = cs.expand(result, 73)
    assert [f.build(next(it))["nsites"] for _ in range(2)] == [12, 14]


def test_grid_repair_is_transactional(monkeypatch):
    wrong = {**MIX, "step_percent": 10}
    result, _, history, events = run(
        monkeypatch,
        {"calls": [NICKEL], "finish": False},
        {"calls": [wrong]},
        {"calls": [{**MIX, "step_percent": 25}]},
    )
    assert "4 eligible" in history[-1]["validation_error"]
    assert "grid" not in history[-1]["draft"][0]
    assert len(result.series) == 1 and result.series[0].count() == 105
    assert any(e[2] == "retry" for e in events)


def test_mp_search_preview_reuse_and_vacancy(monkeypatch):
    assert mp_client.DEV_MOCK
    source = {
        "tool": "build_crystal",
        "intent": {"source": {"kind": "mp_id", "value": "mp-test-1"}},
    }
    vacancy = {
        "tool": "apply_operation",
        "operation": {"op": "vacancy", "element": "O", "count": 1},
    }
    result, _, history, _ = run(
        monkeypatch,
        {"calls": [{"tool": "search_materials_project", "query": "TiO2"}]},
        {"calls": [source], "finish": False},
        {"calls": [vacancy]},
    )
    assert {r["mp_id"] for r in history[1]["search_result"]["matches"]} == {
        "mp-test-1",
        "mp-test-2",
    }
    facts = history[2]["measured"][0]
    assert facts["parent_atoms"] == 12 and facts["composition"] == {"Ti": 4, "O": 8}
    assert cs.Factory(result, []).build(next(cs.expand(result, 73)))["nsites"] == 11


def test_uploaded_source_repair_no_coordinates_sent(monkeypatch):
    load = {"tool": "load_upload", "number": 1}
    mix = {
        "tool": "enumerate_compositions",
        "host": "Si",
        "compositions": [{"Si": 0.6, "Ge": 0.4}],
    }
    result, _, history, _ = run(
        monkeypatch,
        {"calls": [load], "finish": False},
        {"calls": [mix]},
        {"calls": [{**mix, "compositions": [{"Si": 0.5, "Ge": 0.5}]}]},
        uploads=[UPLOAD],
    )
    assert "2 Si sites" in history[2]["validation_error"]
    assert result.series[0].upload == 0 and result.series[0].count() == 1


def test_use_current_only_one_series_and_previous_summary(monkeypatch):
    intent = Intent(source=Source(kind="registry", value="WS2"))
    result, _, _, _ = run(
        monkeypatch,
        {"calls": [{"tool": "use_current"}, NICKEL, {**DOUBLE, "target": 2}]},
        base=intent,
    )
    assert result.series[0].intent == intent and len(result.series) == 2
    first = ai.Series(
        label="long",
        intent=NICKEL["intent"],
        compositions=[{"Ni": 1.0}] * 1000,
        host="Ni",
    )
    revised, _, history, _ = run(
        monkeypatch,
        {"calls": [{"tool": "reuse_series", "number": 1}]},
        previous=ai.Plan(series=[first]),
    )
    assert len(history[0]["previous"][0]["compositions"]) == 6
    assert revised.series[0].count() == 1000


@pytest.mark.parametrize(
    "bad",
    [
        {"tool": "run_shell", "command": "echo BAD"},
        {"tool": "build_crystal", "intent": NICKEL["intent"], "coordinates": [1, 2, 3]},
        {"tool": "search_materials_project", "query": "private study with TiO2"},
        {"tool": "load_upload", "number": 0},
        {"tool": "submit_job"},
    ],
)
def test_unknown_calls_fields_and_invalid_search_never_run(monkeypatch, bad):
    monkeypatch.setattr(
        mp_client, "search_materials", lambda *_: pytest.fail("invalid search escaped")
    )
    result, session, _, _ = run(monkeypatch, *[{"calls": [bad]}] * 3)
    assert result.question and not result.series and not session.cache


def test_cancel_before_tools(monkeypatch):
    cancel = threading.Event()

    def ask(*args, **kwargs):
        cancel.set()
        return {"calls": [NICKEL]}

    monkeypatch.setattr(ai, "ask_json", ask)
    monkeypatch.setattr(
        cs.builder, "build", lambda *a, **k: pytest.fail("cancelled session ran")
    )
    with pytest.raises(TimeoutError, match="cancelled"):
        ai.plan("some material", None, None, [], None, False, abandoned=cancel)


def test_clean_reference_does_not_mask_bad_adsorption_site(monkeypatch):
    bad = {"species": "CO", "height": 1.9, "index": 75}

    def place(which):
        return {"tool": "place_adsorbates", "adsorbates": [None, which]}

    result, _, history, _ = run(
        monkeypatch,
        {"calls": [SURFACE, place(bad)]},
        {"calls": [SURFACE, place({**bad, "index": 0})]},
    )
    assert "available ontop" in history[-1]["validation_error"]
    assert history[-1]["rolled_back"]["calls"][1]["adsorbates"][1]["index"] == 75
    assert result.series[0].count() == 2


def test_revision_preserves_eligible_sites_unless_explicitly_cleared(monkeypatch):
    initial, *_ = run(monkeypatch, {"calls": [SURFACE, {**MIX, "top_layers": 1}]})
    reuse = {"tool": "reuse_series", "number": 1}
    changed = {**MIX, "elements": ["Ni", "Cu"]}
    revised, *_ = run(monkeypatch, {"calls": [reuse, changed]}, previous=initial)
    cleared, *_ = run(
        monkeypatch,
        {"calls": [reuse, {**changed, "top_layers": None}]},
        previous=initial,
    )
    assert revised.series[0].grid.sites == 4
    assert cleared.series[0].grid.sites == 12


@pytest.mark.parametrize(
    "bad",
    ["private study", "secret", "TiO2 with data", "https://example.org", "Ni;foo", ""],
)
def test_no_free_text_mp_lookup_even_in_drafts(monkeypatch, bad):
    monkeypatch.setattr(
        mp_client, "get_structure", lambda *a: pytest.fail("query escaped")
    )
    call = {
        "tool": "build_crystal",
        "intent": {"source": {"kind": "formula", "value": bad}},
    }
    result, _, _, _ = run(monkeypatch, *[{"calls": [call], "finish": False}] * 3)
    assert result.question


def test_nested_sources_and_legacy_inputs():
    for formula in ["Ca(OH)2", "Ba0.5Sr0.5TiO3", "SiO2"]:
        tools._formula(formula)
    source = tools.interface_requests.local_intent("WS2 on alpha-quartz (001)")
    source.components[0].source = Source(kind="formula", value="private study")
    with pytest.raises(ValueError, match="chemical formula"):
        tools._sources(ai.Plan(series=[ai.Series(intent=source, label="test")]))
    with pytest.raises(ValueError, match="chemical formula"):
        tools._sources(
            ai.Plan(
                series=[
                    ai.Series(
                        intent=Intent(source=source.components[0].source), label="test"
                    )
                ]
            )
        )


def test_search_failure_does_not_echo_transport(monkeypatch):
    def fail(query):
        raise OSError("PRIVATE response body")

    monkeypatch.setattr(mp_client, "search_materials", fail)
    result, _, history, events = run(
        monkeypatch,
        {"calls": [{"tool": "search_materials_project", "query": "SiO2"}]},
        {"question": "Can you supply the substrate POSCAR?"},
    )
    assert result.question and "PRIVATE" not in str((history, events))
    assert "Materials Project search failed" in history[-1]["validation_error"]
