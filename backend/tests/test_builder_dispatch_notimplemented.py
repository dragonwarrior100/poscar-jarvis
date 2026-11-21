"""Test builder.dispatch raises NotImplementedError for v2.

Run with DEV_MOCK=1. Tests that build() raises ValueError when given an IntentV2
or dict with schema_version=2 / components.
"""
import os
os.environ.setdefault("DEV_MOCK", "1")

import pytest

from app import builder
from app.intent import IntentV2


def test_build_raises_notimplemented_for_v2_intent():
    """build() raises ValueError with 'not implemented' for IntentV2."""
    v2_intent = IntentV2.model_validate({
        "schema_version": 2,
        "components": [
            {"id": "g", "kind": "layer", "source": {"kind": "formula", "value": "TiO2"}},
        ],
        "operations": [],
        "assumptions": [],
        "clarifying_question": None,
        "confidence": 0.9,
    })

    with pytest.raises(ValueError) as exc_info:
        builder.build(v2_intent)

    assert "not implemented" in str(exc_info.value).lower()


def test_build_raises_notimplemented_for_v2_dict():
    """build() raises ValueError with 'not implemented' for v2 dict."""
    v2_dict = {
        "schema_version": 2,
        "components": [
            {"id": "g", "kind": "layer", "source": {"kind": "formula", "value": "TiO2"}},
        ],
        "operations": [],
        "assumptions": [],
        "clarifying_question": None,
        "confidence": 0.9,
    }

    with pytest.raises(ValueError) as exc_info:
        builder.build(v2_dict)

    assert "not implemented" in str(exc_info.value).lower()


def test_build_raises_notimplemented_for_dict_with_components():
    """build() raises ValueError with 'not implemented' for dict with components."""
    dict_with_components = {
        "source": {"kind": "formula", "value": "TiO2"},
        "components": [
            {"id": "g", "kind": "layer", "source": {"kind": "formula", "value": "TiO2"}},
        ],
        "operations": [],
        "assumptions": [],
        "clarifying_question": None,
        "confidence": 0.9,
    }

    with pytest.raises(ValueError) as exc_info:
        builder.build(dict_with_components)

    assert "not implemented" in str(exc_info.value).lower()
