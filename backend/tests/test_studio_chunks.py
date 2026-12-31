"""Wire-size accounting and all-or-none Studio screening groups."""

import hashlib
import io
import json
import zipfile
from collections.abc import Iterator, Mapping
from unittest.mock import patch

import httpx
import pytest

from app import alloy_sweep, gaudi

from .test_workflows import OPTIONS, RAW

RELAX = {**OPTIONS, "mode": "relax"}


def _case(symbols: str = "Si", counts: str = "2", family: str = "series-1") -> dict:
    return {
        "family": family,
        "poscar": RAW.replace("Si diamond", 'α "test" \\ β').replace(
            "\nSi\n2\n", f"\n{symbols}\n{counts}\n"
        ),
    }


def test_exact_json_bytes_include_unicode_and_escaped_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = {f"c{i:04}": _case(family='α"β\\γ') for i in range(3)}
    body = {
        **{k: RELAX[k] for k in ("mode", "cell", "model", "batch", "fmax", "keep")},
        "files": gaudi.files_for(cases, "fixed"),
        "steps": 1000,
        "chips": 1,
    }
    original = json.dumps(body, separators=(",", ":"), ensure_ascii=False).encode()
    assert gaudi._payload(cases, RELAX) == original
    monkeypatch.setattr(gaudi, "MAX_ZIP", len(original))
    assert gaudi.submissions(cases, RELAX) == [list(cases)]
    monkeypatch.setattr(gaudi, "MAX_ZIP", len(original) - 1)
    uploads = gaudi.submissions(cases, RELAX)
    assert uploads == [["c0000", "c0001"], ["c0002"]]
    for ids in uploads:
        subgroup = {cid: cases[cid] for cid in ids}
        assert len(gaudi._payload(subgroup, RELAX)) <= gaudi.MAX_ZIP


def test_disjoint_orderings_of_same_composition_stay_in_one_shortlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = {
        "a": _case("Cu Ni", "1 1"),
        "b": _case("Fe Co", "1 1"),
        "c": _case("Ni Cu", "1 1"),
        "d": _case("Ni Cu", "1 1", family="series-2"),
        "e": _case("Fe Co", "1 1"),
    }
    assert gaudi.submissions(cases, OPTIONS) == [list(cases)]
    pair = {k: cases[k] for k in ("a", "b")}
    monkeypatch.setattr(gaudi, "_TARGET_BYTES", len(gaudi._payload(pair, OPTIONS)))
    expected = [["a", "c"], ["b", "e"], ["d"]]
    assert gaudi.submissions(cases, OPTIONS) == expected
    assert gaudi.submissions(cases, OPTIONS) == expected
    assert gaudi.submissions(cases, RELAX) == [["a", "b"], ["c", "d"], ["e"]]


def test_indivisible_screening_group_only_exceeds_soft_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = {"a": _case(), "b": _case("Si Si", "1 1"), "c": _case("Zn")}
    monkeypatch.setattr(gaudi, "_TARGET_BYTES", 1)
    assert gaudi.submissions(cases, OPTIONS) == [["a", "b"], ["c"]]
    size = len(gaudi._payload({k: cases[k] for k in ("a", "b")}, OPTIONS))
    monkeypatch.setattr(gaudi, "MAX_ZIP", size - 1)
    with patch.object(gaudi, "_client") as client:
        with pytest.raises(ValueError, match="screening family"):
            gaudi.submissions(cases, OPTIONS)
        assert gaudi.submissions(cases, RELAX) == [["a"], ["b"], ["c"]]
        monkeypatch.setattr(gaudi, "MAX_ZIP", 1)
        with pytest.raises(ValueError, match="One input"):
            gaudi.submissions(cases, RELAX)
        client.assert_not_called()


class _DiskCases(Mapping[str, dict]):
    def __init__(self) -> None:
        self.reads = 0

    def __getitem__(self, key: str) -> dict:
        self.reads += 1
        return _case(family=key)

    def __iter__(self) -> Iterator[str]:
        return (f"c{i:04}" for i in range(len(self)))

    def __len__(self) -> int:
        return 10000


@pytest.mark.parametrize("options", [RELAX, OPTIONS])
def test_lazy_mapping_and_byte_target(
    options: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    cases = _DiskCases()
    monkeypatch.setattr(gaudi, "_TARGET_BYTES", 128 * 1024)
    batches = gaudi.submissions(cases, options)
    assert len(batches) > 1
    for batch in batches:
        upload = {cid: _case(family=cid) for cid in batch}
        assert len(gaudi._payload(upload, options)) <= gaudi._TARGET_BYTES
    assert [cid for batch in batches for cid in batch] == list(cases)
    assert cases.reads == len(cases)


def test_cancel_before_loading_the_whole_batch() -> None:
    cases = _DiskCases()

    def stop() -> None:
        if cases.reads >= 3:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        gaudi.submissions(cases, OPTIONS, stop)
    assert cases.reads == 3


@pytest.mark.parametrize("options", [RELAX, OPTIONS])
def test_16_site_quinary_upload_in_one_request(options: dict) -> None:
    # Transport reads the species/count headers. Include both orderings
    # except for the pure endpoints, whose duplicate never reaches Studio.
    cases = {}
    rows = alloy_sweep.composition_rows(("Fe", "Ni", "Zn", "Cr", "Co"), 16)
    for i, fractions in enumerate(rows):
        case = _case(
            " ".join(fractions),
            " ".join(str(int(f * 16)) for f in fractions.values()),
        )
        cases[f"c{2 * i + 1:04}"] = case
        if len(fractions) > 1:
            cases[f"c{2 * i + 2:04}"] = case
    assert len(cases) == 9_685
    assert gaudi.submissions(cases, options) == [list(cases)]
    payload = gaudi._payload(cases, options)
    files = json.loads(payload)["files"]
    assert len(payload) < gaudi._TARGET_BYTES
    assert len(files) == 19_370
    assert all(
        f"{cid}/POSCAR" in files and f"{cid}/case.json" in files for cid in cases
    )


def test_large_comparison_group_remains_intact_across_byte_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = {f"c{i:04}": _case() for i in range(3_001)}
    payload = gaudi._payload(cases, OPTIONS)
    assert len(json.loads(payload)["files"]) == 6_002
    monkeypatch.setattr(gaudi, "_TARGET_BYTES", len(gaudi._payload(cases, RELAX)) - 1)
    assert gaudi.submissions(cases, OPTIONS) == [list(cases)]
    assert [len(part) for part in gaudi.submissions(cases, RELAX)] == [3000, 1]


def test_legacy_studio_rejection_suggests_updating_without_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    methods = []

    def handle(request: httpx.Request) -> httpx.Response:
        methods.append(request.method)
        if request.method == "GET":
            return httpx.Response(200, text='const session = "stub_session_123456";')
        return httpx.Response(
            400, json={"error": "Select a folder containing POSCAR files."}
        )

    monkeypatch.setattr(
        gaudi,
        "_client",
        lambda: httpx.Client(
            base_url="https://studio.test/", transport=httpx.MockTransport(handle)
        ),
    )
    with pytest.raises(gaudi.StudioHTTPError, match="Studio YAML"):
        gaudi.run({"c0001": _case()}, OPTIONS, lambda *_: None, lambda: None)
    assert methods == ["GET", "POST"]


def test_result_metadata_scales_with_locally_known_inputs() -> None:
    cases = {}
    rows = []
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for i in range(10_000):
            cid = f"c{i:04}"
            source = cid.encode()
            cases[cid] = {"sha": hashlib.sha256(source).hexdigest()}
            z.writestr(f"all/{cid}/POSCAR.original", source)
            rows.append(
                {
                    "case": cid,
                    "id": cid,
                    "status": "ERROR",
                    "selection": "error",
                    "notes": "x" * 810,
                }
            )
        plan = {
            "options": RELAX,
            "model": "matpes",
            "shards": [[{"path": "p" * 400}] * len(rows)],
        }
        summary = {"inputs": len(rows), "staged": 0, "mode": "relax"}
        z.writestr("plan.json", json.dumps(plan))
        z.writestr("results.json", json.dumps({"results": rows, "summary": summary}))
        assert z.getinfo("plan.json").file_size > 4_000_000
        assert z.getinfo("results.json").file_size > 8_000_000
    results, _ = gaudi.read_results(buf.getvalue(), cases, RELAX)
    assert results.keys() == cases.keys()
    with pytest.raises(ValueError, match="oversized Studio file plan.json"):
        gaudi.read_results(buf.getvalue(), dict(list(cases.items())[:2_000]), RELAX)
