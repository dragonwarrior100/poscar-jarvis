"""Task 13 item 5: builder dispatch for v2 intents (NEW tests)."""
import os

os.environ.setdefault("DEV_MOCK", "1")

import pytest

from app import builder
from app.intent import IntentV2


def _v2_intent():
    return IntentV2.model_validate(
        {
            "schema_version": 2,
            "components": [
                {"id": "g", "kind": "layer", "source": {"kind": "formula", "value": "TiO2"}},
            ],
            "operations": [],
            "assumptions": [],
            "clarifying_question": None,
            "confidence": 0.9,
        }
    )


def test_build_raises_not_implemented_for_v2_intent():
    with pytest.raises(ValueError) as exc_info:
        builder.build(_v2_intent())
    message = str(exc_info.value).lower()
    assert "not implemented" in message
    assert "v2 component pipeline" in message


def test_build_raises_not_implemented_for_v2_dict_schema_version():
    with pytest.raises(ValueError) as exc_info:
        builder.build(
            {
                "schema_version": 2,
                "components": [{"id": "g", "kind": "layer", "source": {"kind": "formula", "value": "TiO2"}}],
                "operations": [],
                "assumptions": [],
                "clarifying_question": None,
                "confidence": 0.9,
            }
        )
    assert "not implemented" in str(exc_info.value).lower()


def test_build_raises_not_implemented_for_dict_with_components():
    with pytest.raises(ValueError) as exc_info:
        builder.build(
            {
                "source": {"kind": "formula", "value": "TiO2"},
                "components": [{"id": "g", "kind": "layer", "source": {"kind": "formula", "value": "TiO2"}}],
                "operations": [],
                "assumptions": [],
                "clarifying_question": None,
                "confidence": 0.9,
            }
        )
    assert "not implemented" in str(exc_info.value).lower()
