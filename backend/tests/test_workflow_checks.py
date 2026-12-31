"""Workflow service probes use synthetic inputs and never launch a job."""

import json
import threading
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from app import workflow_checks as wc
from app.main import app
from app.storage import diagnostics as original_diagnostics

client = TestClient(app, headers={"X-Jarvis-Check": "1"})
API = "/api/workflows/checks"
SECRET = "test-secret-example-984"
STUDIO = "http://studio.invalid"


@pytest.fixture(autouse=True)
def offline(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    requests: list[httpx.Request] = []
    # Disable ambient SOCKS proxy discovery before installing the test transport.
    monkeypatch.setattr(httpx._client, "get_environment_proxies", dict)
    monkeypatch.setenv("DEV_MOCK", "0")
    for key in ("MP_API_KEY", "ASU_API_KEY", "OPENALEX_API_KEY", "S3_BUCKET"):
        monkeypatch.setenv(key, SECRET)
    monkeypatch.setenv("GAUDI_STUDIO_URL", STUDIO)
    monkeypatch.setenv("WORKFLOW_EMBEDDING", "test-vector")
    monkeypatch.setenv("VOYAGER_BASE_URL", "https://asu.invalid/v1")
    monkeypatch.setattr(wc.llm, "VOYAGER_BASE_URL", "https://asu.invalid/v1")
    monkeypatch.setattr(
        wc.storage, "diagnostics", Mock(return_value={"ok": True, "mode": "s3"})
    )

    def fake(_: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host == "studio.invalid":
            return httpx.Response(200, text=f'const session = "{SECRET}"')
        if request.url.host == "api.materialsproject.org":
            return httpx.Response(
                200, json={"data": [{"material_id": "mp-149", "formula_pretty": "Si"}]}
            )
        if request.url.host == "api.openalex.org":
            return httpx.Response(200, json={"results": [{"title": SECRET}]})
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(
                200, json={"data": [{"index": 0, "embedding": [0, 1]}]}
            )
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200, json={"choices": [{"message": {"content": SECRET}}]}
            )
        raise AssertionError("Unexpected endpoint")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fake)
    return requests


def test_mock_and_non_user_requests_never_spend(
    offline: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not client.get(API).is_success
    assert TestClient(app).post(API).status_code == 403
    assert client.post(API, headers={"Sec-Fetch-Site": "same-site"}).status_code == 403
    with wc._RUNNING:
        assert client.post(API).status_code == 409
    assert client.post(API, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    monkeypatch.setenv("DEV_MOCK", "1")
    body = client.post(API).json()
    assert body["mode"] == "mock"
    assert len(body["checks"]) == 10
    assert all(row["status"] == "skipped" for row in body["checks"])
    assert not offline
    wc.storage.diagnostics.assert_not_called()


def test_live_probes_use_fixed_inputs(offline: list[httpx.Request]) -> None:
    response = client.post(
        API, json={"text": "private-text", "studio": "http://other.invalid"}
    )
    assert SECRET not in response.text and STUDIO not in response.text
    body = response.json()
    assert body["mode"] == "live"
    assert all(row["status"] == "ok" for row in body["checks"]), body
    assert len(offline) == 7
    assert all(b"private-text" not in req.content for req in offline)
    assert [
        (r.method, str(r.url)) for r in offline if r.url.host == "studio.invalid"
    ] == [("GET", STUDIO + "/")]
    mp = next(r for r in offline if r.url.host == "api.materialsproject.org")
    assert mp.url.params["material_ids"] == "mp-149"
    assert mp.headers["x-api-key"] == SECRET
    chat = [
        json.loads(r.content)
        for r in offline
        if r.url.path.endswith("/chat/completions")
    ]
    assert sorted(req["model"] for req in chat) == sorted(
        [wc.llm.VOYAGER_MODEL, wc.workflow_ai.PLANNER, wc.workflow_ai.RESEARCH]
    )
    assert all(64 <= req["max_tokens"] <= 512 for req in chat)
    assert all(req["reasoning_effort"] == "none" for req in chat)
    assert all(req.extensions["timeout"]["read"] <= wc._BUDGET for req in offline)
    wc.storage.diagnostics.assert_called_once()


def test_missing_credentials_skip_dependent_services(
    offline: list, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in (
        "MP_API_KEY",
        "ASU_API_KEY",
        "GAUDI_STUDIO_URL",
        "S3_BUCKET",
        "AWS_ENDPOINT_URL",
        "AWS_ACCESS_KEY_ID",
    ):
        monkeypatch.delenv(key, raising=False)
    checks = client.post(API).json()["checks"]
    assert {r["name"] for r in checks if r["status"] == "error"} == {
        "MP_API_KEY",
        "ASU_API_KEY",
    }
    assert [r["name"] for r in checks if r["status"] == "ok"] == ["OpenAlex"]
    assert [r.url.host for r in offline] == ["api.openalex.org"]


def test_bad_service_data_and_cache_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.openalex.org":
            return httpx.Response(429, text=SECRET)
        if request.url.host == "api.materialsproject.org":
            return httpx.Response(
                200, json={"data": [{"material_id": "mp-1", "formula_pretty": "Si"}]}
            )
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(401, text=SECRET)
        raise RuntimeError(SECRET)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fail)
    monkeypatch.setattr(
        wc.storage, "diagnostics", lambda: {"ok": True, "mode": "memory"}
    )
    response = client.post(API)
    assert SECRET not in response.text
    assert "HTTP 429" in response.text
    assert response.text.count("HTTP 401") == 3
    assert sum(row["status"] == "error" for row in response.json()["checks"]) == 8


@pytest.mark.parametrize(
    ("kind", "detail"),
    [
        ("ReadTimeoutError", "network"),
        ("ClientError", "permissions"),
        (SECRET, "backup"),
    ],
)
def test_workspace_failure_guidance(
    monkeypatch: pytest.MonkeyPatch, kind: str, detail: str
) -> None:
    monkeypatch.setattr(wc.storage, "diagnostics", lambda: {"ok": False, "error": kind})
    result = wc._probe("S3", wc._s3)
    assert result["status"] == "error" and detail in result["detail"]
    assert "Download POSCAR" in result["detail"] and SECRET not in str(result)


def test_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()
    monkeypatch.setattr(wc, "_BUDGET", 0.05)
    monkeypatch.setattr(wc, "_probe", lambda *_: release.wait(10))
    try:
        checks = client.post(API).json()["checks"]
        assert sum("timed out" in row["detail"] for row in checks) == 8
    finally:
        release.set()


def test_partial_workspace_never_uses_default_aws(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import boto3

    monkeypatch.setenv("S3_REQUIRE_WORKSPACE", "1")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", SECRET)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET)
    monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)
    monkeypatch.setattr(wc.storage, "DEV_MOCK", False)
    monkeypatch.setattr(wc.storage, "_s3", object())
    make_client = Mock()
    monkeypatch.setattr(boto3, "client", make_client)
    wc.storage._init()
    make_client.assert_not_called()
    assert wc.storage._s3 is None


def test_temporary_object_cleanup_on_read_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sdk = Mock()
    sdk.get_object.side_effect = RuntimeError(SECRET)
    monkeypatch.setattr(wc.storage, "DEV_MOCK", False)
    monkeypatch.setattr(wc.storage, "_s3", sdk)
    result = original_diagnostics()
    assert not result["ok"] and SECRET not in str(result)
    assert (
        sdk.put_object.call_args.kwargs["Key"]
        == sdk.delete_object.call_args.kwargs["Key"]
    )


def test_pilot_keeps_gaudi_available_but_starts_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WORKFLOW_DEFAULT_MODE", "off")
    cfg = client.get("/api/workflows/config").json()
    assert cfg["gaudi"] and not cfg["auto_screen"]
    monkeypatch.delenv("WORKFLOW_DEFAULT_MODE")
    assert client.get("/api/workflows/config").json()["auto_screen"]
