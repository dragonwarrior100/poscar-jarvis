"""Task 13 item 4: DEV_MOCK canned intents for the worked example prompts."""
import os

os.environ.setdefault("DEV_MOCK", "1")

import pytest

from app import llm
from app.intent import Intent


WORKED_EXAMPLE_PROMPTS = [
    "3x3x1 supercell of anatase TiO2 with one oxygen vacancy",
    "build mp-149 in its conventional cell",
    "a rutile TiO2 (110) surface, 12 angstrom thick slab, 20 angstrom vacuum",
    "replace one Ti atom with Nb in a 2x2x2 supercell of anatase TiO2",
    "dope rocksalt NaCl with 5 percent potassium",
    "a Li interstitial in Si, and only allow the top half of the atoms to move",
    "apply 2 percent biaxial strain to GaAs, then rattle the atoms a bit",
    "a diamond-structure carbon cell with a lattice constant of 0.3567 nm",
    "monolayer MoS2 with 20 angstroms of vacuum",
    "titanium dioxside anatase, primitive cell plz",
    "an isolated water molecule in a box",
    "a rocksalt crystal",
    "give me carbon",
    "simulate an amorphous silicon chunk",
]


def test_mock_interpret_returns_intent_for_worked_examples():
    for prompt in WORKED_EXAMPLE_PROMPTS:
        result = llm.interpret(prompt)
        assert isinstance(result, Intent), prompt
        assert result.confidence is not None


def test_mock_interpret_underspecified_requests_are_clarifying():
    for prompt in ("make it bigger", "change it", "like last time", "do the same as before"):
        result = llm.interpret(prompt)
        assert isinstance(result, Intent)
        assert result.confidence < 0.6
        assert result.clarifying_question is not None


def test_mock_interpret_unknown_prompt_raises_llm_error():
    with pytest.raises(llm.LLMError):
        llm.interpret("this is definitely not one of the canned prompts xyz123")
