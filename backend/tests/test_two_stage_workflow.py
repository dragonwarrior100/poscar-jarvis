"""Exercise both literature stages through persisted campaign and Studio ZIP paths."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest

from app import gaudi, literature, workflows

from .test_workflows import (
    OPTIONS,
    RAW,
    UPLOAD,
    get_zip,
    launch,
    studio_import,
    studio_zip,
    wait,
)


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(workflows, "ROOT", tmp_path)
    monkeypatch.setenv("DEV_MOCK", "1")
    monkeypatch.setattr(gaudi, "service", lambda: "http://studio.test")


def study_result(text: str, codes: list[str], query: str) -> dict:
    return {
        "review": text,
        "notes": [],
        "queries": [query],
        "papers": [
            {
                "id": code,
                "url": "https://openalex.org/" + code,
                "title": "Study " + code,
                "reference": i,
                "summary": "Abstract · Excerpt " + code,
            }
            for i, code in enumerate(codes, 1)
        ],
    }


def test_evidence_precedes_dispatch_and_follows_staging(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events = []

    def before(queries: list[str], context: str, *, mock: bool) -> dict:
        assert mock and queries and context == UPLOAD["text"]
        events.append("before")
        return study_result("Initial [1]", ["W1"], "Si DFT")

    def dispatch(
        cases: dict, options: dict, notify: gaudi.Notify, stop: gaudi.Stop
    ) -> bytes:
        disk = workflows._load(tmp_path / options["id"] / "status.json")
        assert disk["pre_review"] == "Initial [1]" and not disk["post_review"]
        events.append("studio")
        return studio_zip(final=RAW.replace("0.25 0.25", "0.251 0.25"))

    def after(queries: list[str], context: str, summary: dict, *, mock: bool) -> dict:
        assert mock and queries == ["Si DFT"] and context == UPLOAD["text"]
        assert summary["converged"] == 1 and "612" in json.dumps(summary)
        assert "Selective dynamics" not in json.dumps(summary)
        events.append("after")
        return study_result("After [1] compares [2]", ["W2", "W1"], "Si relaxation")

    monkeypatch.setattr(literature, "research", before)
    monkeypatch.setattr(gaudi, "run", dispatch)
    monkeypatch.setattr(literature, "after_relaxation", after)
    path = launch({**UPLOAD, **OPTIONS, "settings": {"encut": 612}})
    state = wait(path)
    assert state["status"] == "complete" and state["staged"] == 1, state["notes"]
    assert events == ["before", "studio", "after"]
    assert "After [2] compares [1]" in state["post_review"]
    assert state["post_summary"]["converged"] == 1
    assert state["queries"] == ["Si DFT", "Si relaxation"]
    assert [(p["reference"], p["id"]) for p in state["papers"]] == [
        (1, "W1"),
        (2, "W2"),
    ]
    with get_zip(path) as archive:
        review = archive.read("review.md").decode()
        assert "Initial [1]" in review and "After [2] compares [1]" in review
        assert "[2] Study W2" in review
        assert json.loads(archive.read("workflow.json"))["review"] == state["review"]
        assert b"ENCUT = 612" in archive.read("VASP/c0001/INCAR")


def test_import_and_restage_only_reuse_initial_research(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial = Mock(return_value=study_result("Initial [1]", ["W1"], "Si DFT"))
    post = Mock(
        side_effect=[
            study_result("Older comparison [1]", ["W2"], "old query"),
            study_result("Revised comparison [1]", ["W3"], "new query"),
        ]
    )
    monkeypatch.setattr(literature, "research", initial)
    monkeypatch.setattr(literature, "after_relaxation", post)
    path = launch(UPLOAD)
    original = wait(path)
    assert original["pre_review"] and not original["post_review"]
    post.assert_not_called()
    child = studio_import(path, studio_zip())
    first = wait(child)
    assert "Older comparison" in first["post_review"]
    restaged = wait(
        launch(
            {
                "parent_id": first["id"],
                "text": "Restage",
                "restage": True,
                "settings": {"encut": 590},
            }
        )
    )
    assert restaged["pre_review"] == original["pre_review"]
    assert "Revised comparison [2]" in restaged["post_review"]
    assert "Older comparison" not in restaged["review"]
    assert [p["id"] for p in restaged["papers"]] == ["W1", "W3"]
    assert restaged["queries"] == ["Si DFT", "new query"]
    assert "590" in json.dumps(restaged["post_summary"])
    invalid = wait(studio_import(child, studio_zip(source_sha256="invalid")))
    assert not invalid["post_review"] and "post_summary" not in invalid
    assert [p["id"] for p in invalid["papers"]] == ["W1"]
    rejected = wait(studio_import(child, studio_zip(converged=False)))
    assert rejected["post_summary"]["converged"] == 0
    assert "Older comparison" not in rejected["review"]
    initial.assert_called_once()
    assert post.call_count == 2


def test_no_research_leaves_studio_and_export_intact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    forbidden = Mock(side_effect=AssertionError("No research requested"))
    monkeypatch.setattr(literature, "research", forbidden)
    monkeypatch.setattr(literature, "after_relaxation", forbidden)
    monkeypatch.setattr(workflows.relaxation_review, "summarize", forbidden)
    monkeypatch.setattr(gaudi, "run", Mock(return_value=studio_zip()))
    state = wait(launch({**UPLOAD, **OPTIONS, "research": False}))
    assert state["status"] == "complete" and state["staged"] == 1
    forbidden.assert_not_called()


def test_service_failures_preserve_measurements_and_prepared_deck(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failure = Mock(side_effect=RuntimeError("private service response"))
    monkeypatch.setattr(literature, "research", failure)
    monkeypatch.setattr(literature, "after_relaxation", failure)
    monkeypatch.setattr(gaudi, "run", Mock(return_value=studio_zip()))
    path = launch({**UPLOAD, **OPTIONS})
    state = wait(path)
    assert failure.call_count == 2
    assert state["status"] == "partial" and state["staged"] == 1
    assert (
        "unavailable" in state["pre_review"] and "unavailable" in state["post_review"]
    )
    assert state["post_summary"]["converged"] == 1
    assert "private service response" not in json.dumps(state)
    with get_zip(path) as archive:
        assert archive.read("VASP/c0001/POSCAR").decode() == RAW


@pytest.mark.parametrize("stage", ["research", "after_relaxation"])
def test_cancelling_studies_discards_late_responses(
    stage: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waiting, release = threading.Event(), threading.Event()

    def block(*args: object, **kwargs: object) -> dict:
        waiting.set()
        assert release.wait(timeout=10)
        return study_result("Late response", ["W1"], "Si DFT")

    submit = Mock(return_value=studio_zip())
    monkeypatch.setattr(gaudi, "run", submit)
    monkeypatch.setattr(literature, stage, block)
    path = launch({**UPLOAD, **OPTIONS})
    try:
        assert waiting.wait(timeout=5)
        workflows.cancel(path.rsplit("/", 1)[1])
        result = wait(path)
        assert result["status"] == "cancelled"
    finally:
        release.set()
        workflows.RESEARCH.submit(lambda: None).result(timeout=5)
    assert submit.call_count == int(stage == "after_relaxation")
    assert wait(path) == result and "Late response" not in json.dumps(result)


@pytest.mark.parametrize("legacy", [False, True])
def test_recovery_keeps_pre_study_and_runs_post_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, legacy: bool
) -> None:
    class WorkerExit(BaseException):
        """Simulate process loss just after the accepted job was checkpointed."""

    def accept(
        cases: dict, options: dict, notify: gaudi.Notify, stop: gaudi.Stop
    ) -> bytes:
        notify("Gaudi · starting", "abcde12345678901")
        raise WorkerExit

    initial = Mock(wraps=literature.research)
    post = Mock(wraps=literature.after_relaxation)
    submit = Mock(side_effect=accept)
    resume = Mock(return_value=studio_zip())
    monkeypatch.setattr(literature, "research", initial)
    monkeypatch.setattr(literature, "after_relaxation", post)
    monkeypatch.setattr(gaudi, "run", submit)
    monkeypatch.setattr(gaudi, "resume", resume)
    path = launch({**UPLOAD, **OPTIONS})
    workflows.RUNS.submit(lambda: None).result(timeout=10)
    if legacy:
        disk = tmp_path / path.rsplit("/", 1)[1] / "status.json"
        old = workflows._load(disk)
        for key in ("pre_paper_count", "pre_review", "pre_queries", "post_review"):
            old.pop(key)
        workflows._save(disk, {**old, "review": ""})
        post.return_value = study_result("New comparison [1]", ["W1"], "Si DFT")
    state = wait(path)
    assert state["staged"] == 1
    assert state["pre_paper_count"] == 0
    if legacy:
        assert state["status"] == "partial" and not state["pre_review"]
        assert (
            "New comparison [1]" in state["post_review"] and len(state["papers"]) == 1
        )
        assert any("interrupted" in n for n in state["notes"])
    else:
        assert state["status"] == "complete"
        assert "Offline" in state["pre_review"] and "Offline" in state["post_review"]
        assert not any("interrupted" in n for n in state["notes"])
    for call in (submit, resume, initial, post):
        call.assert_called_once()
