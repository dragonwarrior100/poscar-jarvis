"""Automatic tuning must negotiate before dispatch and preserve the calculation."""

import json

import httpx
import pytest

from app import gaudi

from .test_workflows import OPTIONS, RAW


@pytest.mark.parametrize(
    "requested,advertised", [(True, "1"), (True, ""), (False, "1")]
)
def test_auto_negotiate(
    monkeypatch: pytest.MonkeyPatch, requested: bool, advertised: str
) -> None:
    options = dict(OPTIONS, auto_batch=requested, batch=3)
    cases = {"c0001": {"family": "test", "poscar": RAW}}
    messages: list[str] = []
    uploads: list[dict] = []

    def handle(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/":
            return httpx.Response(
                200,
                text='const session = "offline_session_123456";',
                headers={"X-Studio-Auto-Batch": advertised},
            )
        if req.method == "POST":
            uploads.append(json.loads(req.content))
            return httpx.Response(202, json={"id": "0123456789abcdef"})
        if req.url.path.endswith("/download"):
            return httpx.Response(200, content=b"ZIP")
        return httpx.Response(200, json={"state": "complete"})

    monkeypatch.setattr(
        gaudi,
        "_client",
        lambda: httpx.Client(
            base_url="https://studio.test/", transport=httpx.MockTransport(handle)
        ),
    )
    assert (
        gaudi.run(cases, options, lambda text, job: messages.append(text), lambda: None)
        == b"ZIP"
    )
    assert len(uploads) == 1
    data = uploads[0]
    assert data.get("auto_batch", False) is (requested and advertised == "1")
    assert (
        data["steps"] == 1000 and data["batch"] == 3 and data["fmax"] == OPTIONS["fmax"]
    )
    assert ("older Studio" in messages[0]) == (requested and not advertised)
    size = len(gaudi._payload(cases, options))
    monkeypatch.setattr(gaudi, "MAX_ZIP", size - 1)
    with pytest.raises(ValueError, match="64 MiB"):
        gaudi.submissions(cases, options)


def test_validate_tuning_telemetry() -> None:
    item = {"worker": 1, "batch_size": 6, "best_size": 4, "splits": 1, "batches": 7}
    assert gaudi._tuning([{**item, "untrusted": "text"}], 1) == [item]
    assert gaudi._tuning([dict(item, best_size=True)], 1) == []
    assert gaudi._tuning([dict(item, batch_size=1024)], 1) == []
    assert gaudi._tuning([item], 2) == []
    assert (
        gaudi._workers([dict(item, completed=1, auto_batch=True)]) == "Batch 6 (auto)"
    )
