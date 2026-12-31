"""Wire-size accounting and all-or-none Studio screening groups."""

import json
from collections.abc import Iterator, Mapping
from unittest.mock import patch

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
    monkeypatch.setattr(gaudi, "_TARGET_CASES", 2)
    expected = [["a", "c"], ["b", "e"], ["d"]]
    assert gaudi.submissions(cases, OPTIONS) == expected
    assert gaudi.submissions(cases, OPTIONS) == expected
    assert gaudi.submissions(cases, RELAX) == [["a", "b"], ["c", "d"], ["e"]]


def test_indivisible_screening_group_only_exceeds_soft_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = {"a": _case(), "b": _case("Si Si", "1 1"), "c": _case("Zn")}
    monkeypatch.setattr(gaudi, "_TARGET_CASES", 1)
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
def test_lazy_mapping_and_estimated_metadata_budget(options: dict) -> None:
    cases = _DiskCases()
    batches = gaudi.submissions(cases, options)
    assert len(batches) > 1
    assert all(len(batch) <= gaudi._TARGET_CASES for batch in batches)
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


def test_16_site_quinary_screening_respects_studio_file_limit() -> None:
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
    parts = gaudi.submissions(cases, OPTIONS)
    assert len(parts) == 4
    assert [cid for part in parts for cid in part] == list(cases)
    owners = {}
    for n, part in enumerate(parts):
        payload = gaudi._payload({cid: cases[cid] for cid in part}, OPTIONS)
        assert len(json.loads(payload)["files"]) == 2 * len(part) <= 6_000
        for cid in part:
            group = (int(cid[1:]) - 1) // 2
            assert owners.setdefault(group, n) == n
    assert len(owners) == 4_845


def test_hard_file_boundary_includes_case_json_and_single_groups() -> None:
    cases = {f"c{i:04}": _case() for i in range(3000)}
    assert gaudi.submissions(cases, OPTIONS) == [list(cases)]
    assert len(json.loads(gaudi._payload(cases, OPTIONS))["files"]) == 6000
    cases["extra"] = _case()
    with patch.object(gaudi, "_client") as client:
        with pytest.raises(ValueError, match="screening family.*6,002.*6,000"):
            gaudi.submissions(cases, OPTIONS)
        assert [len(p) for p in gaudi.submissions(cases, RELAX)] == [3000, 1]
        with pytest.raises(ValueError, match="6,002.*6,000"):
            gaudi.run(cases, RELAX, lambda *_: None, lambda: None)
        client.assert_not_called()


def test_count_real_files_independently_of_soft_case_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cases = {str(i): _case(family=str(i)) for i in range(4)}
    monkeypatch.setattr(gaudi, "_MAX_INPUT_FILES", 7)
    assert gaudi.submissions(cases, OPTIONS) == [["0", "1", "2"], ["3"]]
