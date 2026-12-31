"""Studio polling, submission and recovery with no live services or wall time."""

import hashlib
import io
import json
import zipfile
from collections.abc import Iterator

import httpx
import pytest

from app import gaudi

JOB = "0123456789abcdef"
PATH = f"/studio/runs/{JOB}"
OPTIONS = {
    "mode": "relax",
    "model": "test",
    "cell": "fixed",
    "batch": 1,
    "keep": 1,
    "fmax": 0.03,
}


class Studio:
    def __init__(self) -> None:
        self.replies: list[httpx.Response | Exception] = []
        self.requests: list[tuple[str, str]] = []
        self.updates: list[tuple[str, str | None]] = []
        self.seconds = 0
        self.clock_rate = 1

    def sleep(self, seconds: int) -> None:
        self.seconds += seconds * self.clock_rate

    def monotonic(self) -> int:
        return self.seconds

    def handle(self, req: httpx.Request) -> httpx.Response:
        self.requests.append((req.method, req.url.path))
        assert req.extensions["timeout"]["read"] == 50
        if req.url.path == "/studio/":
            return httpx.Response(200, text='const session = "fake_session_123456";')
        if req.method == "POST":
            assert req.url.path == "/studio/runs"
            assert req.headers["Content-Type"] == "application/json"
            assert json.loads(req.content)["steps"] == 1000
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def notify(self, stage: str, job: str | None) -> None:
        self.updates.append((stage, job))

    def run(self, stop: gaudi.Stop = lambda: None) -> bytes:
        cases = {"c001": {"poscar": "mock", "family": "test"}}
        return gaudi.run(cases, OPTIONS, self.notify, stop)


@pytest.fixture
def studio(monkeypatch: pytest.MonkeyPatch) -> Studio:
    fake = Studio()
    client = httpx.Client
    monkeypatch.setattr(gaudi, "service", lambda: "https://studio.test/studio")
    monkeypatch.setattr(gaudi, "time", fake)
    monkeypatch.setattr(
        gaudi.httpx,
        "Client",
        lambda **kw: client(transport=httpx.MockTransport(fake.handle), **kw),
    )
    return fake


def test_waiting_and_running_can_each_cross_six_hours(studio: Studio) -> None:
    studio.replies = [
        httpx.Response(409, text="Already running"),
        httpx.Response(409, text="Already running"),
        httpx.Response(200, json={"id": JOB}),
        httpx.Response(200, json={"state": "running"}),
        httpx.Response(200, json={"state": "complete"}),
        httpx.Response(200, content=b"ZIP"),
    ]

    # Compress both the busy slot and subsequent running polls into virtual time.
    studio.clock_rate = 7 * 3600
    assert studio.run() == b"ZIP"
    assert studio.seconds > 2 * 6 * 3600
    assert studio.requests.count(("POST", "/studio/runs")) == 3
    assert studio.requests[-3:] == [
        ("GET", PATH),
        ("GET", PATH),
        ("GET", PATH + "/download"),
    ]


class Interrupted(httpx.SyncByteStream):
    def __iter__(self) -> Iterator[bytes]:
        yield b"partial"
        raise httpx.ReadError("disconnected")


def test_long_outage_and_interrupted_download_never_resubmit(studio: Studio) -> None:
    studio.replies = [
        httpx.Response(200, json={"id": JOB}),
        *(httpx.ReadTimeout("lost") for _ in range(5)),
        httpx.Response(503),
        httpx.Response(200, json={"state": "complete"}),
        httpx.Response(502),
        httpx.Response(200, stream=Interrupted()),
        httpx.Response(200, content=b"ZIP"),
    ]
    assert studio.run() == b"ZIP"
    assert studio.requests.count(("POST", "/studio/runs")) == 1
    assert studio.requests[-3:] == [("GET", PATH + "/download")] * 3
    assert all(job == JOB for _, job in studio.updates)
    assert any("reconnecting" in stage for stage, _ in studio.updates)
    assert studio.seconds == 3 + 6 + 12 + 24 + 30 + 30 + 3 + 6


def test_resume_only_reads_known_job(studio: Studio) -> None:
    studio.replies = [
        httpx.Response(
            200, json={"state": "running", "progress": {"step": 25, "done": 3}}
        ),
        httpx.Response(200, json={"state": "complete"}),
        httpx.Response(200, content=b"ZIP"),
    ]
    assert (
        gaudi.resume(JOB, studio.notify, lambda: None, total=12, target=0.03) == b"ZIP"
    )
    assert studio.requests == [
        ("GET", PATH),
        ("GET", PATH),
        ("GET", PATH + "/download"),
    ]
    assert "3/12 processed · FIRE 25/1000 · Target 0.03" in studio.updates[0][0]


def test_resume_validates_id_before_network(studio: Studio) -> None:
    with pytest.raises(ValueError, match="run ID"):
        gaudi.resume("../runs", studio.notify, lambda: None)
    assert studio.requests == []


@pytest.mark.parametrize("busy", [True, False])
def test_cancel_during_wait_or_outage(studio: Studio, busy: bool) -> None:
    studio.replies = (
        [httpx.Response(409, text="Already running")]
        if busy
        else [httpx.Response(200, json={"id": JOB}), httpx.Response(503)]
    )

    def stop() -> None:
        if studio.seconds:
            raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        studio.run(stop)
    assert studio.seconds == 1
    assert studio.updates[-1][1] == (None if busy else JOB)


@pytest.mark.parametrize(
    "reply",
    [
        httpx.ReadTimeout("lost"),
        httpx.Response(503),
        httpx.Response(409, text="Conflict"),
    ],
)
def test_unknown_post_outcome_never_replayed(
    studio: Studio, reply: httpx.Response | Exception
) -> None:
    studio.replies = [reply]
    with pytest.raises(httpx.HTTPError):
        studio.run()
    assert studio.requests == [("GET", "/studio/"), ("POST", "/studio/runs")]


@pytest.mark.parametrize(
    "reply",
    [
        httpx.Response(404),
        httpx.Response(403),
        httpx.Response(200, json={"state": "failed"}),
    ],
)
def test_definite_studio_failures_stop_immediately(
    studio: Studio, reply: httpx.Response
) -> None:
    studio.replies = [reply]
    with pytest.raises((httpx.HTTPStatusError, ValueError)):
        gaudi.resume(JOB, studio.notify, lambda: None)
    assert studio.requests == [("GET", PATH)]
    assert studio.seconds == 0


def test_oversize_download_is_terminal(
    studio: Studio, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gaudi, "MAX_ZIP", 2)
    studio.replies = [
        httpx.Response(200, json={"state": "complete"}),
        httpx.Response(200, content=b"ZIP"),
    ]
    with pytest.raises(ValueError, match="exceeds"):
        gaudi.resume(JOB, studio.notify, lambda: None)
    assert studio.requests == [("GET", PATH), ("GET", PATH + "/download")]
    assert studio.seconds == 0


def test_explicit_busy_responses_back_off(studio: Studio) -> None:
    studio.replies = [
        *(httpx.Response(409, text="Already running") for _ in range(5)),
        httpx.Response(200, json={"id": JOB}),
        httpx.Response(200, json={"state": "complete"}),
        httpx.Response(200, content=b"ZIP"),
    ]
    assert studio.run() == b"ZIP"
    assert studio.seconds == 4 + 8 + 16 + 30 + 30


def test_many_studio_files_bounded_by_local_batch() -> None:
    cases = {}
    rows = []
    blob = io.BytesIO()
    options = {**OPTIONS, "model": "matpes"}
    with zipfile.ZipFile(blob, "w") as archive:
        archive.writestr(
            "plan.json", json.dumps({"options": options, "model": "matpes"})
        )
        for i in range(2001):
            name = f"c{i:04}"
            source = name.encode()
            cases[name] = {"sha": hashlib.sha256(source).hexdigest()}
            # Even failed cases can contain more than just the input.
            rows.append(
                {"case": name, "id": name, "selection": "error", "status": "ERROR"}
            )
            archive.writestr(f"all/{name}/POSCAR.original", source)
            archive.writestr(f"all/{name}/log", "")
            archive.writestr(f"all/{name}/case.json", "{}")
        archive.writestr(
            "results.json",
            json.dumps(
                {
                    "results": rows,
                    "summary": {"staged": 0, "inputs": len(cases), "mode": "relax"},
                }
            ),
        )
    out, _ = gaudi.read_results(blob.getvalue(), cases, options)
    assert len(out) == 2001 and all(r["selection"] == "error" for r in out.values())
    with pytest.raises(ValueError, match="Too many Studio ZIP entries"):
        gaudi.read_results(blob.getvalue(), {"c0000": cases["c0000"]}, options)
