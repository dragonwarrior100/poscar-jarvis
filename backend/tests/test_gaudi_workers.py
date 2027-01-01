"""Choose available chips per upload, preserving the single-chip protocol."""

import json
from pathlib import Path

import httpx
import pytest
import yaml

from app import gaudi

from .test_workflows import OPTIONS, RAW


@pytest.mark.parametrize(
    ("capacity", "size", "expected"),
    [
        (None, 10, 1),
        ("bad", 4, 1),
        ("4", 1, 1),
        ("4", 3, 3),
        ("4", 100, 4),
        ("2", 7, 2),
    ],
)
def test_negotiate_before_upload(
    monkeypatch: pytest.MonkeyPatch, capacity: str | None, size: int, expected: int
) -> None:
    posts, messages = [], []
    cases = {f"c{i:04}": {"family": "s", "poscar": RAW} for i in range(size)}
    workers = [
        {"worker": i, "completed": 2, "total": 25, "step": 20 * i, "max_force": 0.1}
        for i in range(1, expected + 1)
    ]
    progress = {"stage": "Relaxing", "completed": 8, "workers": workers}
    states = iter([{"state": "running", "progress": progress}, {"state": "complete"}])

    def handle(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/":
            return httpx.Response(
                200,
                text='const session = "offline_session_123456";',
                headers={"X-Studio-HPUs": capacity} if capacity else {},
            )
        if req.method == "POST":
            posts.append(json.loads(req.content))
            return httpx.Response(202, json={"id": "0123456789abcdef"})
        if req.url.path.endswith("/download"):
            return httpx.Response(200, content=b"ZIP")
        return httpx.Response(200, json=next(states))

    monkeypatch.setattr(
        gaudi,
        "_client",
        lambda: httpx.Client(
            base_url="https://studio.test/", transport=httpx.MockTransport(handle)
        ),
    )
    monkeypatch.setattr(gaudi, "_wait", lambda *args: None)
    result = gaudi.run(
        cases, OPTIONS, lambda msg, _: messages.append(msg), lambda: None
    )
    assert result == b"ZIP"
    assert len(posts) == 1
    assert posts[0]["chips"] == expected
    assert posts[0]["files"] == gaudi.files_for(cases, OPTIONS["cell"])
    assert posts[0]["steps"] == 1000
    if expected == 4:
        assert "8/100 processed" in messages[1]
        assert "4 HPUs" in messages[1]
        assert "W4 2/25 FIRE 80 (0.1 eV/Å)" in messages[1]


def test_bad_worker_telemetry_is_ignored() -> None:
    assert not gaudi._workers([{}, "anything"])
    assert not gaudi._workers([{"worker": 1, "completed": "bad"}] * 2)
    assert not gaudi._workers([{"worker": 1, "completed": 1}] * 5)


@pytest.mark.parametrize("kind", ["Voyager", "Persistent"])
def test_jarvis_cpu_allocation(kind: str) -> None:
    path = Path(__file__).resolve().parents[2] / "k8s" / "preview"
    docs = yaml.safe_load_all((path / f"POSCAR-JARVIS-{kind}.yaml").read_text())
    app = next(doc for doc in docs if doc["kind"] == "Deployment")
    resources = app["spec"]["template"]["spec"]["containers"][0]["resources"]
    assert resources["requests"] == resources["limits"] == {"cpu": "4", "memory": "2Gi"}
