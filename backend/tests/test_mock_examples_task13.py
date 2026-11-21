"""Mock examples tests for interpret function.

Run with DEV_MOCK=1. Tests that the mock interpreter returns non-None
for example prompts from interpret.md.
"""
import os
os.environ.setdefault("DEV_MOCK", "1")

from app import llm


# Example prompts from interpret.md (at least 12)
EXAMPLE_PROMPTS = [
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
]


def test_interpret_returns_non_none_for_examples():
    """Each example prompt from interpret.md returns a non-None Intent."""
    for prompt in EXAMPLE_PROMPTS:
        try:
            result = llm.interpret(prompt)
            assert result is not None, f"interpret('{prompt}') returned None"
            # Verify it's a valid Intent
            assert hasattr(result, "model_dump"), "Result is not an Intent model"
        except llm.LLMError as e:
            pytest.fail(f"interpret('{prompt}') raised LLMError: {e}")


def test_interpret_handles_underspecified_requests():
    """Underspecified requests get clarifying questions."""
    # These should return Intent with clarifying_question
    underspecified = [
        "make it bigger",
        "change it",
        "do the same as before",
        "like last time",
    ]

    for prompt in underspecified:
        result = llm.interpret(prompt)
        assert result is not None
        # Low confidence with clarifying question
        assert result.confidence < 0.6
        assert result.clarifying_question is not None
