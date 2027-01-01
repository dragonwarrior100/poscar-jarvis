"""Offline research fixtures. No local structure, deck or script goes to OpenAlex."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from app import literature as lit


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def blocked(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Unexpected external call")

    for key in ("OPENALEX_API_KEY", "ASU_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("WORKFLOW_EMBEDDING", "off")
    monkeypatch.setattr(lit.httpx, "stream", blocked)
    monkeypatch.setattr(lit.httpx, "post", blocked)
    monkeypatch.setattr(lit, "ask_json", blocked)
    clear_search = lit._search.cache_clear
    clear_search()
    lit._methods.cache_clear()
    yield
    clear_search()
    lit._methods.cache_clear()


def sample() -> dict[str, Any]:
    return {
        "converged": 2,
        "geometry_flags": 1,
        "leads": [
            {
                "id": "c0001",
                "formula": "FeNi",
                "members": 2,
                "runner_up_id": "c0002",
                "runner_up_delta_eV": 0.015,
                "max_displacement_A": 0.73,
                "energy_eV": -7.76543,
                "geometry_flag": True,
                "vasp": {
                    "geometry": "bulk",
                    "encut": 523,
                    "mesh": [4, 5, 6],
                    "ispin": 2,
                    "missing_enmax": True,
                },
            }
        ],
    }


def test_initial_phase_and_method_passages_stay_separate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENALEX_API_KEY", "fixture")

    def fetch(url: str, params: dict | None = None) -> bytes:
        if params:
            return json.dumps(
                {
                    "results": [
                        {
                            "id": "https://openalex.org/W1",
                            "title": "Alloy",
                            "has_content": {"grobid_xml": True},
                        }
                    ]
                }
            ).encode()
        return b"""<TEI><body><p>We used VASP and PAW.</p>
                   <p>Phase ordering was observed in FeNi.</p></body></TEI>"""

    def choose(system: str, payload: dict, *, role: str) -> dict:
        assert "phases" in system and role == "research"
        passages = payload["sources"][0]["passages"]
        assert "VASP" in passages["Body"] and "ordering" in passages["Structure"]
        return {
            "findings": [
                {"paper": 1, "quote": "VASP and PAW. Phase ordering", "finding": "Crossed boundaries."},
                {
                    "paper": 1,
                    "quote": "Phase ordering was observed in FeNi.",
                    "finding": "FeNi showed phase ordering.",
                },
            ]
        }

    monkeypatch.setattr(lit, "_get", fetch)
    monkeypatch.setattr(lit, "ask_json", choose)
    result = lit.research(["Fe Ni alloy DFT"], "private", mock=False)
    assert "[1] FeNi showed phase ordering." in result["review"]
    assert "Crossed" not in result["review"]


def test_post_case_lookup_and_advice_are_grounded(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    summary = sample()
    before = json.dumps(summary)
    quote = "FeNi used a plane-wave cutoff of 480 eV and a k-point mesh."

    def search(query: str, period: int) -> tuple[lit._Work, ...]:
        calls.append(query)
        return (lit._Work("W1", "A paper", "https://openalex.org/W1", 2026, quote, False),)

    def choose(system: str, payload: dict, *, role: str) -> dict:
        assert role == "research" and "untrusted" in system
        assert "private topic" in payload["topic"]
        assert payload["relaxed_cases"] == summary["leads"]
        return {
            "findings": [
                {"paper": 1, "case": "c9999", "quote": quote},
                {"paper": 1, "case": "c0001", "quote": quote.replace("480", "999")},
                {"paper": 7, "case": "c0001", "quote": quote},
                {"paper": 1, "case": "c0001", "quote": quote, "finding": "Set ENCUT=777"},
            ]
        }

    monkeypatch.setattr(lit, "_search", search)
    monkeypatch.setattr(lit, "ask_json", choose)
    result = lit.after_relaxation(["Fe Ni DFT"], "private topic", summary, mock=False)
    assert set(calls) == {"FeNi structural relaxation DFT", "Fe Ni phase stability DFT", "Fe Ni DFT"}
    assert json.dumps(summary) == before
    assert quote in result["papers"][0]["summary"]
    assert all(
        s in result["review"]
        for s in (
            "[1] c0001 FeNi",
            "480 eV",
            "523 eV",
            "4×5×6",
            "0.015 eV",
            "reconstruction",
            "ENMAX",
        )
    )
    assert all(s not in json.dumps(result) for s in ("c9999", "[7]", "999 eV", "777", "private topic"))


def test_analogy_only_and_unverified_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    quote = "Co samples showed changes in magnetic order."
    paper = lit._Work("W1", "Alloy", "https://openalex.org/W1", 2026, quote, False)
    monkeypatch.setattr(lit, "_search", lambda *args: (paper,))
    findings = [{"paper": 1, "case": "c0002", "quote": quote}]
    monkeypatch.setattr(lit, "ask_json", lambda *args, **kw: {"findings": findings})
    result = lit.after_relaxation([], "", sample(), mock=False)
    assert "No synthesis passed" in result["review"]
    findings[0]["case"] = "c0001"
    result = lit.after_relaxation([], "", sample(), mock=False)
    assert "Analogy only." in result["review"] and "ISPIN=2" in result["review"]


def test_offline_unavailable_and_no_eligible_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    empty = lit.after_relaxation(["Fe Ni"], "", {"leads": []}, mock=False)
    assert empty["queries"] == [] and not empty["papers"]
    summary = sample()
    summary["leads"][0].update(runner_up_delta_eV=0, vasp=None)
    demo = lit.after_relaxation(["Fe Ni"], "context", summary, mock=True)
    assert not demo["papers"] and "Offline" in demo["review"] and "tie" in demo["review"]

    def failed(*args: Any) -> None:
        raise httpx.ReadTimeout("private key")

    monkeypatch.setattr(lit, "_search", failed)
    result = lit.after_relaxation([], "", summary, mock=False)
    assert not result["papers"] and "private key" not in str(result)
    assert "No usable sources" in result["review"] and "tie" in result["review"]


def test_public_ratios_keep_local_counts_and_private_fields_local(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    summary = sample()
    lead = summary["leads"][0]
    lead.update(formula="Fe8Ni8", poscar="private coordinates")
    lead["vasp"]["script"] = "private script"
    paper = lit._Work(
        "W1",
        "Alloy",
        "https://openalex.org/W1",
        2026,
        "Some experimental phase data.",
        False,
    )
    monkeypatch.setattr(lit, "_search", lambda *args: (paper,))
    sent = []

    def choose(system: str, payload: dict, *, role: str) -> dict:
        sent.extend(payload["relaxed_cases"])
        return {"findings": []}

    monkeypatch.setattr(lit, "ask_json", choose)
    result = lit.after_relaxation([], "", summary, mock=False)
    assert result["queries"] == ["FeNi structural relaxation DFT", "Fe Ni phase stability DFT"]
    assert sent[0]["formula"] == "Fe8Ni8"
    assert "private" not in json.dumps([sent, result])
