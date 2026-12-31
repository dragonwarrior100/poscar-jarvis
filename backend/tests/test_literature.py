"""OpenAlex, Voyager, and embeddings are never contacted by these tests."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx
import pytest
from app import literature as lit


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    def blocked(*args: Any, **kwargs: Any) -> None:
        pytest.fail("Unexpected live request")

    for key in ("OPENALEX_API_KEY", "ASU_API_KEY", "WORKFLOW_EMBEDDING"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(lit.httpx, "stream", blocked)
    monkeypatch.setattr(lit.httpx, "post", blocked)
    monkeypatch.setattr(lit, "ask_json", blocked)
    lit._search.cache_clear()
    lit._methods.cache_clear()
    lit._DOC_VECTORS.clear()
    yield
    lit._search.cache_clear()
    lit._methods.cache_clear()
    lit._DOC_VECTORS.clear()


def work(n: int, **extra: Any) -> dict:
    return {
        "id": f"https://openalex.org/W{n}",
        "title": f"Example alloy <sub>{n}</sub>",
        "publication_year": 2025,
        **extra,
    }


def test_offline_never_fabricates_citations() -> None:
    result = lit.research(["Ni Cu VASP"], "example", mock=True)
    assert result["papers"] == []
    assert "Offline" in result["review"]


def test_public_search_is_bounded_cached_and_cleans_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    @contextmanager
    def search(method: str, url: str, **kwargs: Any) -> Iterator[httpx.Response]:
        assert method == "GET" and url == "https://api.openalex.org/works"
        assert kwargs["headers"] == {}
        assert "secret" not in str(kwargs)
        calls.append(kwargs["params"]["search"])
        rows = [
            work(1, doi="https://doi.org/10.0000/unit"),
            work(2, doi="https://doi.org/10.0000/UNIT"),
            work(3, is_retracted=True),
            work(4, is_pulled=True),
            work(5, doi="javascript:alert(1)"),
            work(6, id="https://invalid.example/W5"),
        ]
        yield httpx.Response(200, json={"results": rows}, request=httpx.Request(method, url))

    monkeypatch.setattr(lit.httpx, "stream", search)
    monkeypatch.setenv("WORKFLOW_EMBEDDING", "off")
    for _ in range(2):
        result = lit.research(["Ni", "Ni ", "https://secret", "Cu", "W", "S", "Au"], "secret", mock=False)
        assert result["queries"] == ["Ni", "Cu", "W", "S"]
        assert [p["url"] for p in result["papers"]] == [
            "https://doi.org/10.0000/unit",
            "https://openalex.org/W5",
        ]
        assert result["papers"][0]["title"] == "Example alloy 1"
        assert result["papers"][0]["summary"].startswith("Title only")
    assert sorted(calls) == ["Cu", "Ni", "S", "W"]


def test_embedded_results_and_verified_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASU_API_KEY", "private-asu")
    monkeypatch.setenv("OPENALEX_API_KEY", "private-search")
    monkeypatch.setenv("VOYAGER_BASE_URL", "https://asu.example/v1/")
    hits = []

    @contextmanager
    def get(method: str, url: str, **kwargs: Any) -> Iterator[httpx.Response]:
        hits.append(url)
        assert kwargs["headers"] == {"Authorization": "Bearer private-search"}
        assert "private" not in str(kwargs["params"])
        assert not kwargs["follow_redirects"]
        if url == "https://api.openalex.org/works":
            body = json.dumps(
                {
                    "results": [
                        work(
                            1,
                            abstract_inverted_index={
                                "observed.": [4],
                                "Higher": [0],
                                "activity": [1],
                                "was": [2],
                                "not": [3],
                            },
                        ),
                        work(
                            2,
                            has_content={"grobid_xml": True},
                            content_urls={"grobid_xml": "https://invalid.example/"},
                        ),
                    ]
                }
            ).encode()
        else:
            assert url == "https://content.openalex.org/works/W2.grobid-xml"
            body = b"""<TEI xmlns="http://www.tei-c.org/ns/1.0"><text><body><div>
                <p>An irrelevant section.</p><p>We used VASP with a plane-wave cutoff of <hi>450</hi> eV and PBE.</p>
                </div></body><back><p>VASP VASP VASP VASP VASP</p></back></text></TEI>"""
        yield httpx.Response(200, content=body, request=httpx.Request(method, url))

    def embed(url: str, **kwargs: Any) -> httpx.Response:
        assert url == "https://asu.example/v1/embeddings"
        assert kwargs["headers"] == {"Authorization": "Bearer private-asu"}
        assert kwargs["json"]["model"] == "qwen3-embedding-8b"
        query, a, b = kwargs["json"]["input"]
        assert query.startswith("Instruct:") and "private" in query
        assert "Higher activity was not observed." in a and "alloy 2" in b
        rows = [
            {"index": 2, "embedding": [1, 0]},
            {"index": 0, "embedding": [2, 0]},
            {"index": 1, "embedding": [0, 1]},
        ]
        return httpx.Response(200, json={"data": rows}, request=httpx.Request("POST", url))

    def synthesize(system: str, payload: dict, *, role: str) -> dict:
        assert role == "research" and "untrusted" in system
        assert "VASP" in payload["sources"][0]["passages"]["Body"]
        return {
            "findings": [
                {
                    "paper": 9,
                    "quote": "We used VASP with a plane-wave cutoff of 450 eV",
                    "finding": "Invented ID",
                },
                {
                    "paper": 1,
                    "quote": "We used VASP with a plane-wave cutoff of 450 eV",
                    "finding": "A 450 eV cutoff was used.",
                },
                {
                    "paper": 2,
                    "quote": "Higher activity was not observed.",
                    "finding": "An unsupported 777 eV.",
                },
            ]
        }

    monkeypatch.setattr(lit.httpx, "stream", get)
    monkeypatch.setattr(lit.httpx, "post", embed)
    monkeypatch.setattr(lit, "ask_json", synthesize)
    result = lit.research(["Ni Cu"], "private concept", mock=False)
    assert [p["id"] for p in result["papers"]] == ["W2", "W1"]
    assert result["papers"][0]["summary"].startswith("Body")
    assert "[1] A 450 eV" in result["review"] and "Test ENCUT" in result["review"]
    assert "777" not in result["review"] and "Invented" not in result["review"]
    assert "private" not in json.dumps(result)
    assert len(hits) == 2


@pytest.mark.parametrize(
    "item",
    [
        {"quote": "nonexistent excerpt inside the paper", "finding": "False claim"},
        {"quote": "We used 450 eV in VASP", "finding": "Unsupported [8]"},
        {"quote": "We used 450 eV in VASP", "finding": "See https://example.com"},
        {"quote": "We used 450 eV in VASP", "finding": "Used 500 eV"},
        {"quote": "We used 450 eV in VASP", "finding": "Used 450 meV"},
        {"quote": "We used", "finding": "Insufficient context"},
    ],
)
def test_reject_unverified(item: dict) -> None:
    assert lit._verified(item, {"Abstract": "We used 450 eV in VASP."}) is None


def test_api_and_xml_failures_preserve_valid_results(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENALEX_API_KEY", "secret")
    monkeypatch.setenv("ASU_API_KEY", "secret")

    def fetch(url: str, params: dict | None = None) -> bytes:
        if not params:
            return b'<!DOCTYPE note SYSTEM "file:///data"><TEI/>'
        if params["search"] == "TiO2":
            raise httpx.ReadTimeout("secret")
        abstract = {"vacuum": [1], "The": [0]}
        return json.dumps(
            {
                "results": [
                    work(2, has_content={"grobid_xml": True}, abstract_inverted_index=abstract),
                    work(3),
                ]
            }
        ).encode()

    def post(*args: Any, **kwargs: Any) -> httpx.Response:
        return httpx.Response(200, json={"data": []}, request=httpx.Request("POST", "https://asu.example"))

    def synthesize(*args: Any, **kwargs: Any) -> dict:
        raise lit.LLMError("secret")

    monkeypatch.setattr(lit, "_get", fetch)
    monkeypatch.setattr(lit.httpx, "post", post)
    monkeypatch.setattr(lit, "ask_json", synthesize)
    result = lit.research(["TiO2", "Ni"], "private", mock=False)
    assert len(result["papers"]) == 2
    assert "vacuum" in result["review"]
    assert "secret" not in json.dumps(result)
    notes = " ".join(result["notes"])
    assert all(
        s in notes
        for s in (
            "search 1 failed",
            "embeddings unavailable",
            "full text unavailable",
            "synthesis unavailable",
        )
    )
    empty = lit.research(["TiO2"], "private", mock=False)
    assert empty["papers"] == [] and "No usable sources" in empty["review"]


def test_revisions_share_documents_but_not_private_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASU_API_KEY", "fixture")
    sent = []

    def post(url: str, **kwargs: Any) -> httpx.Response:
        batch = kwargs["json"]["input"]
        sent.append(batch)
        data = [{"index": i, "embedding": [1, 2]} for i in range(len(batch))]
        return httpx.Response(200, json={"data": data}, request=httpx.Request("POST", url))

    monkeypatch.setattr(lit.httpx, "post", post)
    lit._rank_vectors(("private 1", "a", "b"), "model")
    lit._rank_vectors(("private 2", "b", "c"), "model")
    lit._rank_vectors(("private 2", "b", "c"), "other-model")
    assert sent == [["private 1", "a", "b"], ["private 2", "c"], ["private 2", "b", "c"]]
    assert "private" not in repr(lit._DOC_VECTORS)
