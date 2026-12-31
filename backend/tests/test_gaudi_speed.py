"""Studio reconciliation must retain input identity and screen-only rankings."""

import hashlib
import io
import json
import zipfile
from unittest.mock import patch

import pytest

from app import gaudi

from .test_workflows import OPTIONS, RAW, studio_zip


def _case(original: str = RAW, family: str = "control") -> dict:
    return {
        "sha": hashlib.sha256(original.encode()).hexdigest(),
        "poscar": original,
        "family": family,
    }


def _screen(*inputs: tuple[str, str, float]) -> bytes:
    blob = io.BytesIO()
    rows = []
    with zipfile.ZipFile(blob, "w") as z:
        for i, (name, original, energy) in enumerate(inputs):
            uid = f"trial{i}"
            z.writestr(f"all/{uid}/POSCAR.original", original)
            z.writestr(f"all/{uid}/POSCAR", original)
            rows.append(
                {
                    "id": uid,
                    "case": name,
                    "status": "READY",
                    "selection": "reserve",
                    "cell": "fixed",
                    "group": "Si",
                    "energy_eV": energy,
                    "final_force_eV_A": 0.01,
                    "converged": True,
                    "steps": 10,
                }
            )
        z.writestr("plan.json", json.dumps({"model": "matpes", "options": OPTIONS}))
        z.writestr(
            "results.json",
            json.dumps(
                {
                    "results": rows,
                    "summary": {"inputs": len(rows), "staged": 0, "mode": "screen"},
                }
            ),
        )
    return blob.getvalue()


@pytest.mark.parametrize("mode", ["screen", "relax"])
@pytest.mark.parametrize("changed", [True, False])
def test_parse_each_geometry_once_and_always_check(mode: str, changed: bool) -> None:
    final = RAW.replace("0.25 0.25", "0.26 0.25") if changed else RAW
    selection = "relaxed" if mode == "relax" else "low energy"
    archive = studio_zip(
        final=final, options={**OPTIONS, "mode": mode}, selection=selection
    )
    with (
        patch.object(gaudi, "parse_poscar", wraps=gaudi.parse_poscar) as parse,
        patch.object(gaudi, "flags", wraps=gaudi.flags) as flags,
        patch.object(gaudi, "checked", wraps=gaudi.checked) as check,
    ):
        out, _ = gaudi.read_results(archive, {"c0001": _case()})
    assert [c.args[0] for c in parse.call_args_list] == (
        [RAW, final] if changed else [RAW]
    )
    assert flags.call_count == parse.call_count
    check.assert_called_once()
    assert out["c0001"]["poscar"] == final
    assert out["c0001"]["selection"] == selection
    assert ("delta_eV" in out["c0001"]) == (mode == "screen")


def test_duplicate_mapping_and_screen_deltas() -> None:
    archive = _screen(("path/c1", RAW, -8), ("?", RAW, -10), ("?", RAW, -9))
    out, _ = gaudi.read_results(archive, {k: _case() for k in ("c1", "c2", "c3")})
    assert list(out) == ["c1", "c3", "c2"]
    assert [item["delta_eV"] for item in out.values()] == [2, 0, 1]


def test_duplicates_across_families_still_need_folders_and_distinct_groups() -> None:
    cases = {"c1": _case(), "c2": _case(family="other")}
    with pytest.raises(ValueError, match="original case folders"):
        gaudi.read_results(_screen(("?", RAW, -8), ("?", RAW, -9)), cases)
    with pytest.raises(ValueError, match="mixed comparison"):
        gaudi.read_results(_screen(("c1", RAW, -8), ("c2", RAW, -9)), cases)


def test_screen_still_checks_frozen_coordinates_and_shortlist() -> None:
    other = RAW.replace("0 0 0 F", "0 0 0.01 F")
    cases = {"c1": _case(), "c2": _case(other)}
    with pytest.raises(ValueError, match="mixed comparison"):
        gaudi.read_results(_screen(("c1", RAW, -8), ("c2", other, -9)), cases)
    with pytest.raises(ValueError, match="changed frozen coordinates"):
        gaudi.read_results(studio_zip(final=other), {"c0001": _case()})
    corrupt = io.BytesIO()
    with (
        zipfile.ZipFile(io.BytesIO(studio_zip())) as original,
        zipfile.ZipFile(corrupt, "w") as archive,
    ):
        for path in original.namelist():
            data = original.read(path)
            archive.writestr(
                path, data + b" " if path.startswith("for-vasp/") else data
            )
    with pytest.raises(ValueError, match="Shortlisted geometry differs"):
        gaudi.read_results(corrupt.getvalue(), {"c0001": _case()})
    with pytest.raises(ValueError, match="Bulk relaxation cannot have constraints"):
        gaudi.read_results(
            studio_zip(options={**OPTIONS, "cell": "bulk"}), {"c0001": _case()}
        )
