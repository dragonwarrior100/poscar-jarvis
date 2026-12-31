"""Workflow progress through a proxy and safe, specific Studio errors."""

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app import gaudi, workflows
from app.main import app

from .test_workflows import API, OPTIONS, UPLOAD


def test_status_compresses_large_replies_but_not_zip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(workflows, "ROOT", tmp_path)
    uid = "af" * 16
    folder = tmp_path / uid
    folder.mkdir()
    state = {
        "id": uid,
        "status": "partial",
        "stage": "Studio results unavailable",
        "cases": [
            {
                "id": f"c{i:04}",
                "formula": "CrCo15",
                "status": "review",
                "selection": "awaiting Studio",
            }
            for i in range(1, 9691)
        ],
    }
    workflows._save(folder / "status.json", state)
    bundle = b"test data" * 6000
    (folder / "bundle.zip").write_bytes(bundle)
    client = TestClient(app)
    for url in (f"{API}/{uid}", f"{API}/status?uid={uid}&append_after=9690"):
        response = client.get(url, headers={"Accept-Encoding": "gzip"})
        assert response.json() == state
        assert response.headers["Content-Encoding"] == "gzip"
        assert int(response.headers["Content-Length"]) < len(response.content) // 4
        raw = client.get(url, headers={"Accept-Encoding": "identity"})
        assert raw.json() == state
        assert "Content-Encoding" not in raw.headers
    zipped = client.get(f"{API}/{uid}/bundle")
    assert zipped.content == bundle and "Content-Encoding" not in zipped.headers


@pytest.mark.parametrize("code", [400, 403, 404, 413, 502])
def test_studio_rejection_is_visible_and_does_not_discard_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    monkeypatch.setattr(workflows, "ROOT", tmp_path)
    monkeypatch.setenv("DEV_MOCK", "1")
    monkeypatch.setattr(gaudi, "service", lambda: "https://private.test")
    posts = []

    def reject(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            posts.append(request)
            return httpx.Response(code, text="do not display")
        return httpx.Response(200, text='const session = "example_session_1234";')

    monkeypatch.setattr(
        gaudi,
        "_client",
        lambda: httpx.Client(
            base_url="https://private.test", transport=httpx.MockTransport(reject)
        ),
    )
    uid = workflows.start(workflows.Request(**UPLOAD, **OPTIONS, research=False))["id"]
    workflows.RUNS.submit(lambda: None).result(timeout=20)
    client = TestClient(app)
    response = client.get(f"{API}/status?uid={uid}")
    assert response.status_code == 200
    state = response.json()
    assert len(posts) == 1 and state["status"] == "partial" and state["staged"] == 0
    assert state["cases"][0]["status"] == "review"
    issue = next(
        event for event in state["tool_activity"] if event["tool"] == "Gaudi Studio"
    )
    assert issue["status"] == "error"
    assert f"POST HTTP {code}" in issue["detail"] and issue["detail"] in state["notes"]
    assert not any(
        x in response.text
        for x in ("private.test", "example_session", "do not display")
    )
    assert client.get(f"{API}/{uid}/bundle").is_success
