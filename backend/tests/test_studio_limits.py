"""Surface actionable HTTP failures without exposing the private Studio session."""

import httpx
import pytest

from app import gaudi

from .test_workflows import OPTIONS, RAW


@pytest.mark.parametrize(
    ("phase", "method", "index", "code"),
    [
        ("session", "GET", 0, 403),
        ("upload", "POST", 1, 400),
        ("upload", "POST", 1, 502),
        ("poll", "GET", 2, 404),
        ("download", "GET", 3, 409),
    ],
)
def test_safe_http_failure(
    monkeypatch: pytest.MonkeyPatch, phase: str, method: str, index: int, code: int
) -> None:
    replies = [
        httpx.Response(200, text='const session = "secret_session_123456";'),
        httpx.Response(202, json={"id": "0123456789abcdef"}),
        httpx.Response(200, json={"state": "complete"}),
    ][:index]
    replies.append(httpx.Response(code, text="secret response"))
    calls = []

    def handle(req: httpx.Request) -> httpx.Response:
        calls.append(req.method)
        return replies.pop(0)

    monkeypatch.setattr(
        gaudi,
        "_client",
        lambda: httpx.Client(
            base_url="https://secret.test/", transport=httpx.MockTransport(handle)
        ),
    )
    cases = {"c0001": {"poscar": RAW, "family": "test"}}
    with pytest.raises(gaudi.StudioHTTPError) as exc:
        gaudi.run(cases, OPTIONS, lambda *_: None, lambda: None)
    message = str(exc.value)
    assert "secret" not in message and "https" not in message
    assert phase in message and f"{method} HTTP {code}" in message
    assert "Check" in message
    assert len(calls) == index + 1 and calls.count("POST") <= 1


def test_unknown_post_outcome_preserves_safety_and_explains_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def handle(req: httpx.Request) -> httpx.Response:
        calls.append(req.method)
        if req.method == "POST":
            raise httpx.ReadTimeout("secret transport error")
        return httpx.Response(200, text='const session = "secret_session_123456";')

    monkeypatch.setattr(
        gaudi,
        "_client",
        lambda: httpx.Client(
            base_url="https://secret.test/", transport=httpx.MockTransport(handle)
        ),
    )
    cases = {"c0001": {"poscar": RAW, "family": "test"}}
    with pytest.raises(gaudi.StudioTransportError) as exc:
        gaudi.run(cases, OPTIONS, lambda *_: None, lambda: None)
    assert "secret" not in str(exc.value)
    assert "Check Studio before resubmitting" in str(exc.value)
    assert calls == ["GET", "POST"]
