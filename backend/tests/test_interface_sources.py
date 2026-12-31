"""Integration tests for explicit faces, atom counts and uploaded crystal parents."""

import numpy as np
import pytest
from app import builder, campaign_structures, interface_requests, llm, workflow_ai
from app.intent import Intent, IntentV2, Source
from pymatgen.io.vasp import Poscar

REQUEST = (
    "can you make it O terminated and 99 atoms i believe works for this structure "
    "if you do a monolayer and 3x3x1 WS2 and 2x2x2 silica"
)
SAMPLE = (
    "Build a 3x3x1 WS2 monolayer on O-terminated 2x2x2 alpha-quartz (001) "
    "with shared strain matching, max strain 3%, exactly 99 atoms, 3.3 Å gap, 20 Å vacuum"
)


def verify_quartz(s):
    assert s.composition.as_dict() == {"O": 48, "Si": 24, "S": 18, "W": 9}
    labels = np.array([x.specie.symbol for x in s])
    sub = np.isin(labels, ["O", "Si"])
    z = s.cart_coords[:, 2]
    for face in (z[sub].min(), z[sub].max()):
        assert labels[np.isclose(z, face)].tolist() == ["O"] * 4


def test_exact_size_request_and_revision(monkeypatch):
    monkeypatch.setattr(llm, "DEV_MOCK", False)
    monkeypatch.setattr(
        llm, "_chat_completion", lambda *a, **kw: pytest.fail("unexpected LLM call")
    )
    fresh = llm.interpret(REQUEST)
    assert isinstance(fresh, IntentV2)
    assert fresh.stack.match.exact_atoms == 99
    verify_quartz(builder.build(fresh, seed=7).structure)
    previous = llm.interpret(
        "WS2 on alpha quartz (001) with shared strain matching, max strain 3%, 3.3 Å gap"
    )
    revised, _ = llm.refine(REQUEST, previous)
    assert revised.stack.match.strain_on == ["sub", "film"]
    assert revised.stack.interfaces[0].gap_A == 3.3
    assert revised.stack.match.exact_atoms == 99
    verify_quartz(builder.build(revised, seed=7).structure)
    assert previous.stack.match.exact_atoms is None


def test_impossible_atom_target():
    intent = interface_requests.local_intent(SAMPLE.replace("99 atoms", "100 atoms"))
    with pytest.raises(ValueError):
        builder.build(intent, seed=7)


def test_workflow_uploaded_parents():
    request = SAMPLE.replace("WS2 monolayer", "upload 2").replace(
        "alpha-quartz", "upload 1"
    )
    plan = workflow_ai.plan(request, None, None, ["substrate", "film"], None, False)
    quartz = llm.interpret("make bulk alpha quartz silica")
    film = Intent(source=Source(kind="registry", value="WS2"))
    uploads = [
        Poscar(builder.build(x, seed=8).structure).get_str() for x in (quartz, film)
    ]
    case = campaign_structures.Factory(plan, uploads).build(
        next(campaign_structures.expand(plan, 42))
    )
    verify_quartz(Poscar.from_str(case["poscar"]).structure)
    assert case["nsites"] == 99
    assert workflow_ai.plan(request, None, None, ["only one"], None, False).question


@pytest.mark.parametrize("wording", ["99 atoms total", "99 total atoms"])
def test_trailing_termination(wording):
    intent = interface_requests.local_intent(
        f"WS2 on upload 1 (001) with O termination, {wording}"
    )
    assert intent.stack.match.exact_atoms == 99
    assert intent.components[0].termination == "O termination"


@pytest.mark.parametrize("count", [1, 2])
def test_planner_cannot_replace_terminated_interface_with_slabs(monkeypatch, count):
    slab = interface_requests.local_intent("O-terminated alpha quartz (001)")
    assert isinstance(slab, Intent)
    response = {
        "series": [
            {"label": f"slab{i}", "intent": slab.model_dump()} for i in range(count)
        ]
    }
    monkeypatch.setattr(workflow_ai, "ask_json", lambda *a, **kw: response)
    result = workflow_ai.plan(
        "Build a beautiful WS2 on O-terminated silica with exactly 99 atoms",
        None,
        None,
        [],
        None,
        False,
    )
    assert result.question and not result.series


@pytest.mark.parametrize("exact", [True, False])
def test_guest_does_not_bypass_final_size_check(exact):
    intent = interface_requests.local_intent("WS2 on MoS2 with max 6 atoms")
    if exact:
        intent.stack.match.exact_atoms = 6
    guest = workflow_ai.Adsorbate(species="H", height=2)
    spec = workflow_ai.Series(label="guest", intent=intent, adsorbates=[guest])
    plan = workflow_ai.Plan(series=[spec])
    item = next(x for x in campaign_structures.expand(plan, 42) if x.guest)
    with pytest.raises(ValueError, match="Final structure has 7"):
        campaign_structures.Factory(plan, []).build(item)
