"""Verify reuse preserves independent geometry, validation and staging."""

import json
import zipfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pytest
from pymatgen.io.vasp import Poscar

from app import campaign_structures as cs
from app import vasp_prep, workflows
from app.workflow_ai import Plan


def test_fixed_surface_orderings_reuse_only_their_own_round_trip() -> None:
    plan = Plan.model_validate(
        {
            "series": [
                {
                    "surface": {
                        "metal": "Ni",
                        "facet": "fcc111",
                        "size": [2, 2, 3],
                        "fixed_bottom_layers": 1,
                    },
                    "label": "NiCuZn",
                    "host": "Ni",
                    "site_ids": [8, 9, 10, 11],
                    "compositions": [{"Ni": 0.25, "Cu": 0.5, "Zn": 0.25}],
                    "replicas": 4,
                }
            ]
        }
    )
    factory = cs.Factory(plan, [])
    items = list(cs.expand(plan, 18))
    parent = factory.source(plan.series[0], items[0]).structure
    pristine = parent.copy()
    for item in items:
        record, verified = factory.build_verified(item)
        text = record["poscar"]
        assert verified.text == text
        assert sum(~cs.flags(verified.parsed.structure)[:, 0]) == 4
        # A reused round trip must produce the same deck as a fresh parse.
        with patch.object(
            Poscar, "from_str", side_effect=AssertionError("extra parse")
        ):
            direct = vasp_prep.prepare(verified, {}, [])
        assert direct == vasp_prep.prepare(text, {}, [])
        assert record == cs.Factory(plan, []).build(item)
        assert parent == pristine
    # Editing the selector in place must invalidate the previous template.
    plan.series[0].site_ids.clear()
    with pytest.raises(ValueError, match="eligible"):
        factory.build(items[0])


def _request() -> workflows.Request:
    return workflows.Request(
        text="Build a 1x1x1 Ni FCC alloy with all compositions of FeNi, 3 orderings each.",
        seed=42,
        research=False,
        mode="off",
    )


def test_direct_build_writes_each_staged_case_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(workflows, "ROOT", tmp_path)
    with patch.object(workflows, "_save", wraps=workflows._save) as save:
        uid = workflows.start(_request())["id"]
        workflows.RUNS.submit(lambda: None).result(timeout=20)
    state = workflows.status(uid)
    assert state["status"] == "complete" and state["staged"] == 11
    ids = [row["id"] for row in state["cases"] if row["status"] == "ready"]
    assert len(ids) == 11
    calls = Counter(
        call.args[0].stem for call in save.call_args_list if call.args[0].stem in ids
    )
    assert calls == Counter(ids)
    with zipfile.ZipFile(tmp_path / uid / "bundle.zip") as z:
        for cid in ids:
            record = json.loads((tmp_path / uid / f"{cid}.json").read_text())
            assert record["stage"]
            assert record["original"] == record["poscar"]
            deck = vasp_prep.prepare(record["poscar"], {}, [])
            assert deck == record["vasp"]
            for filename, expected in [
                ("POSCAR", record["poscar"]),
                ("INCAR", deck["incar"]),
                ("KPOINTS", deck["kpoints"]),
            ]:
                assert z.read(f"VASP/{cid}/{filename}") == expected.encode()


def test_bad_case_write_does_not_claim_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(workflows, "ROOT", tmp_path)
    save = workflows._save

    def fail_one(path: Path, data: dict) -> None:
        if path.name == "c0001.json":
            raise OSError("simulated write failure")
        save(path, data)

    monkeypatch.setattr(workflows, "_save", fail_one)
    uid = workflows.start(_request())["id"]
    workflows.RUNS.submit(lambda: None).result(timeout=20)
    state = workflows.status(uid)
    row = state["cases"][0]
    assert row["status"] == "error"
    assert "profile" not in row and "selection" not in row
    assert state["staged"] > 0
    with zipfile.ZipFile(tmp_path / uid / "bundle.zip") as z:
        assert "VASP/c0001/POSCAR" not in z.namelist()


def test_studio_bulk_preflight_parses_once_and_rejects_vacuum_and_constraints(
    tmp_path: Path,
) -> None:
    req = workflows.Request(
        text="relax bulk", mode="relax", cell="bulk", research=False
    )
    campaign = workflows.Campaign(tmp_path, req, {})
    text = "Ni\n1\n3.5 0 0\n0 3.5 0\n0 0 3.5\nNi\n1\nDirect\n0 0 0\n"
    campaign.cases = {"c0001": {"poscar": text}}
    with patch.object(
        workflows.gaudi, "run", side_effect=RuntimeError("reached Studio")
    ) as dispatch:
        with patch.object(Poscar, "from_str", wraps=Poscar.from_str) as parse:
            with pytest.raises(RuntimeError, match="reached Studio"):
                campaign.collect()
            parse.assert_called_once()
        for invalid in (
            text.replace("0 0 3.5", "0 0 25"),
            text.replace("Direct\n0 0 0", "Selective dynamics\nDirect\n0 0 0 F F F"),
        ):
            campaign.cases["c0001"]["poscar"] = invalid
            with pytest.raises(ValueError, match="unconstrained bulk"):
                campaign.collect()
        dispatch.assert_called_once()
