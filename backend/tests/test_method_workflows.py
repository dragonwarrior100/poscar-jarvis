"""Published methods are inputs to each deck, independent of the relaxation backend."""

from __future__ import annotations

import io
import json
import zipfile
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest

from app import gaudi, literature, workflows

from .test_monitor_resume import JOB, WorkerExit
from .test_studio_sequence import PROMPT, _Studio
from .test_two_stage_workflow import study_result
from .test_workflows import (
    OPTIONS,
    PROFILE,
    RAW,
    SCRIPT,
    UPLOAD,
    client,
    get_zip,
    launch,
    studio_import,
    studio_zip,
    wait,
)

BASE = {**UPLOAD, "research_mode": "vasp", "auto_batch": True}


def _evidence() -> dict:
    response = study_result("Reported setting [1]", ["W1"], "Si VASP")
    response["settings_evidence"] = [
        {
            "reference": 1,
            "tag": "ENCUT",
            "value": 555,
            "material": "Si",
            "scope": "formula",
            "geometry": "bulk",
            "section": "Body",
            "quote": "Bulk Si used VASP with a cutoff energy of 555 eV.",
        }
    ]
    return response


@pytest.fixture
def methods(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Mock]:
    monkeypatch.setattr(workflows, "ROOT", tmp_path)
    monkeypatch.setenv("DEV_MOCK", "1")
    monkeypatch.setattr(gaudi, "service", lambda: "http://studio.test")
    search = Mock(return_value=_evidence())
    monkeypatch.setattr(literature, "vasp_research", search)
    old = Mock(side_effect=RuntimeError("legacy research should not run"))
    monkeypatch.setattr(literature, "research", old)
    monkeypatch.setattr(literature, "after_relaxation", old)
    yield search
    old.assert_not_called()


def test_full_text_to_reciprocal_mesh_and_deck(
    methods: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Exercise the real review, excerpt parser and deck writer. Only retrieval
    # and the model are replaced at the boundary. No network access.
    paper = literature._Work(
        "PMC123",
        "Study of bulk Si",
        "https://europepmc.org/articles/PMC123",
        2024,
        "",
        True,
    )
    passage = (
        "Bulk Si was modeled with VASP and PBE. The plane-wave energy cutoff was 585 eV. "
        "KSPACING = 0.18. Atomic forces were below 0.01 eV/Å."
    )
    monkeypatch.setattr(literature, "_pmc", Mock(return_value=(paper,)))
    monkeypatch.setattr(literature, "_search", Mock(return_value=()))
    monkeypatch.setattr(literature, "_methods", Mock(return_value={"Body": passage}))
    monkeypatch.setattr(literature, "ask_json", Mock(return_value={"findings": []}))
    methods.side_effect = lambda q, c, *, mock: literature._review(
        q, c, mock=False, vasp=True
    )
    path = launch(BASE)
    state = wait(path)
    assert state["applied_count"] == 1, state["review"]
    with get_zip(path) as z:
        vasp = json.loads(z.read("all/c0001/recommendation.json"))
        assert vasp["applied"] == {"ENCUT": 1, "KSPACING": 1, "EDIFFG": 1}
        assert b"ENCUT = 585" in z.read("VASP/c0001/INCAR")
        assert b"EDIFFG = -0.01" in z.read("VASP/c0001/INCAR")
        assert z.read("VASP/c0001/KPOINTS").splitlines()[3] == b"12 12 12"
        assert "585 eV" in z.read("review.md").decode()


@pytest.mark.parametrize("on_disk", [True, False])
def test_no_studio_prepares_per_material_decks_and_provenance(
    methods: Mock, monkeypatch: pytest.MonkeyPatch, on_disk: bool
) -> None:
    if on_disk:
        monkeypatch.setattr(workflows, "DISK_CASES", 1)
    raw = RAW.replace("Si", "Ge")
    path = launch(
        {
            **BASE,
            "profiles": [],
            "settings": {"generate_submit": True},
            "inputs": [*UPLOAD["inputs"], {"name": "private upload", "poscar": raw}],
        }
    )
    state = wait(path)
    assert state["status"] == "complete" and state["staged"] == 2, state["notes"]
    assert state["applied_count"] == 1
    assert state["settings_evidence"] == methods.return_value["settings_evidence"]
    methods.assert_called_once()
    assert set(methods.call_args.args[0]) == {"Ge VASP", "Si VASP"}
    assert client.get(path + "/cases/c0001").json()["vasp"]["applied"] == {"ENCUT": 1}
    with get_zip(path) as z:
        assert (
            json.loads(z.read("workflow.json"))["settings_evidence"]
            == state["settings_evidence"]
        )
        for cid, poscar, target in [("c0001", RAW, 555), ("c0002", raw, 500)]:
            root = f"VASP/{cid}/"
            assert z.read(root + "POSCAR").decode() == poscar
            assert z.read(root + "KPOINTS").splitlines()[2] == b"Gamma"
            assert f"ENCUT = {target}" in z.read(root + "INCAR").decode()
            assert b"#SBATCH" in z.read(root + "submit.sh")
            assert root + "POTCAR" not in z.namelist()
            assert (
                json.loads(z.read(f"all/{cid}/recommendation.json"))["encut"] == target
            )
        assert "[1] Study W1" in z.read("review.md").decode()


def test_import_and_restage_keep_sources_and_select_scripts_after_cutoff(
    methods: Mock,
) -> None:
    second = SCRIPT.replace("-N 1", "-N 2")
    profiles = [
        {**PROFILE, "max_encut": 510},
        {**PROFILE, "name": "large", "max_encut": 600, "script": second},
    ]
    initial = launch({**BASE, "profiles": profiles})
    assert wait(initial)["cases"][0]["profile"] == "large"
    final = RAW.replace("0.25 0.25", "0.251 0.25")
    child = studio_import(initial, studio_zip(final=final))
    state = wait(child)
    assert state["applied_count"] == 1 and not state["post_review"]
    with get_zip(child) as z:
        assert z.read("VASP/c0001/POSCAR").decode() == final
        assert z.read("VASP/c0001/submit.sh").decode() == second
    restaged = launch(
        {
            "parent_id": state["id"],
            "text": "Restage",
            "restage": True,
            "profiles": profiles,
            "research_mode": "vasp",
            "settings": {"encut": 507},
        }
    )
    revised = wait(restaged)
    assert revised["applied_count"] == 0 and revised["cases"][0]["profile"] == "small"
    assert revised["settings_evidence"] == state["settings_evidence"]
    with get_zip(restaged) as z:
        assert z.read("VASP/c0001/submit.sh").decode() == SCRIPT
        assert b"ENCUT = 507" in z.read("VASP/c0001/INCAR")
    methods.assert_called_once()


def test_recovery_reuses_method_settings_without_resubmission(
    methods: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def crash(
        cases: dict, options: dict, notify: gaudi.Notify, stop: gaudi.Stop
    ) -> bytes:
        notify("Gaudi · running", JOB)
        raise WorkerExit

    submit = Mock(side_effect=crash)
    monitor = Mock(return_value=studio_zip())
    monkeypatch.setattr(gaudi, "run", submit)
    monkeypatch.setattr(gaudi, "resume", monitor)
    path = launch({**BASE, **OPTIONS})
    workflows.RUNS.submit(lambda: None).result(timeout=10)
    state = wait(path)
    assert state["status"] == "complete" and state["applied_count"] == 1
    assert submit.call_args.args[1]["auto_batch"] is True
    assert any("fixed batch" in note for note in state["notes"])
    for method in (methods, submit, monitor):
        method.assert_called_once()


@pytest.mark.parametrize("studio", [False, True])
def test_family_method_is_shared_across_alloy_compositions(
    methods: Mock,
    monkeypatch: pytest.MonkeyPatch,
    studio: bool,
) -> None:
    stub = _Studio()
    monkeypatch.setattr(gaudi, "run", stub.run)
    monkeypatch.setattr(gaudi, "_TARGET_BYTES", 1500)
    monkeypatch.setattr(workflows, "DISK_CASES", 1)
    record = methods.return_value["settings_evidence"][0]
    record.update(
        material="Fe-Ni",
        scope="family",
        quote="Bulk Fe-Ni alloys used a 555 eV cutoff.",
    )
    methods.return_value["settings_evidence"].append(
        {
            **record,
            "material": "Fe",
            "scope": "formula",
            "value": 700,
            "quote": "Bulk Fe used a 700 eV cutoff.",
        }
    )
    path = launch(
        {
            "text": PROMPT,
            "research_mode": "vasp",
            "auto_batch": True,
            "mode": "screen" if studio else "off",
            "seed": 42,
        }
    )
    state = wait(path)
    assert state["staged"] == state["applied_count"] == 8, state["notes"]
    assert state["series_elements"] == ["Fe", "Ni"]
    assert methods.call_args.args[0][0] == "Fe Ni alloy VASP"
    methods.assert_called_once()
    if studio:
        assert len(stub.jobs) > 1
        assert [b["job"] for b in state["studio"]["batches"]] == list(stub.jobs)
    with get_zip(path) as z:
        decks = [n for n in z.namelist() if n.endswith("/INCAR")]
        assert len(decks) == 8
        assert all(b"ENCUT = 555" in z.read(n) for n in decks)


def test_research_service_failure_still_exports_safe_defaults(methods: Mock) -> None:
    methods.side_effect = RuntimeError("hidden service response")
    path = launch(BASE)
    state = wait(path)
    assert state["status"] == "partial" and state["staged"] == 1
    assert state["settings_evidence"] == [] and "hidden" not in json.dumps(state)
    with get_zip(path) as z:
        assert b"ENCUT = 500" in z.read("VASP/c0001/INCAR")


def test_per_job_tuning_survives_split_archive_validation(
    methods: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub = _Studio()

    def tuned(
        cases: dict, options: dict, notify: gaudi.Notify, stop: gaudi.Stop
    ) -> bytes:
        assert options["auto_batch"] is True
        data = stub.run(cases, options, notify, stop)
        buf = io.BytesIO()
        with (
            zipfile.ZipFile(io.BytesIO(data)) as source,
            zipfile.ZipFile(buf, "w") as out,
        ):
            for name in source.namelist():
                value = source.read(name)
                if name == "plan.json":
                    plan = json.loads(value)
                    plan["options"].update(auto_batch=True, workers=1)
                    value = json.dumps(plan).encode()
                elif name == "results.json":
                    result = json.loads(value)
                    result["summary"]["batch_tuning"] = [
                        {
                            "worker": 1,
                            "batch_size": 1,
                            "best_size": len(cases),
                            "splits": 0,
                            "batches": 1,
                        }
                    ]
                    value = json.dumps(result).encode()
                out.writestr(name, value)
        return buf.getvalue()

    monkeypatch.setattr(gaudi, "run", tuned)
    monkeypatch.setattr(gaudi, "_TARGET_BYTES", 1500)
    state = wait(
        launch(
            {
                "text": PROMPT,
                "research_mode": "vasp",
                "auto_batch": True,
                "mode": "screen",
                "seed": 42,
            }
        )
    )
    assert state["staged"] == 8
    info = state["studio"]
    assert "batch_tuning" not in info
    assert [b["batch_tuning"][0]["best_size"] for b in info["batches"]] == [
        1,
        2,
        2,
        2,
        1,
    ]
    assert not any("fixed batch" in n for n in state["notes"])


def test_mixed_systems_keep_later_studies_and_citations_after_partial_failure(
    methods: Mock,
) -> None:
    names = ("Si", "Ge", "C", "Sn", "Al", "Cu", "Si")
    inputs = [
        {"name": f"private-{i}", "poscar": RAW.replace("Si", symbol)}
        for i, symbol in enumerate(names)
    ]
    first = _evidence()
    later = study_result("Later [1] cites [2]", ["W2", "W1"], "Al VASP")
    later["settings_evidence"] = [
        {
            **first["settings_evidence"][0],
            "material": "Al",
            "value": 605,
            "quote": "Bulk Al used VASP with a cutoff energy of 605 eV.",
        }
    ]
    methods.side_effect = [first, RuntimeError("private response"), later]
    path = launch({**BASE, "inputs": inputs})
    state = wait(path)
    assert state["status"] == "partial" and state["staged"] == len(inputs)
    assert state["applied_count"] == 3
    assert methods.call_count == 3
    assert state["pre_research_partial"] is True
    assert {q for call in methods.call_args_list for q in call.args[0]} == {
        f"{symbol} VASP" for symbol in names
    }
    assert "Later [2] cites [1]" in state["review"]
    assert "private response" not in state["review"]
    assert [p["id"] for p in state["papers"]] == ["W1", "W2"]
    assert [r["reference"] for r in state["settings_evidence"]] == [1, 2]
    with get_zip(path) as z:
        assert b"ENCUT = 555" in z.read("VASP/c0001/INCAR")
        assert b"ENCUT = 500" in z.read("VASP/c0003/INCAR")
        assert b"ENCUT = 605" in z.read("VASP/c0005/INCAR")
        assert json.loads(z.read("all/c0005/recommendation.json"))["applied"] == {
            "ENCUT": 2
        }
        assert b"Later [2] cites [1]" in z.read("review.md")


def test_restage_from_legacy_requests_fresh_methods_and_reuses_studio(
    methods: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy = Mock(return_value=study_result("Old review [1]", ["W99"], "Si DFT"))
    monkeypatch.setattr(literature, "research", legacy)
    monkeypatch.setattr(literature, "after_relaxation", legacy)
    submit = Mock(return_value=studio_zip())
    monkeypatch.setattr(gaudi, "run", submit)
    old = wait(launch({**UPLOAD, **OPTIONS}))
    assert old["status"] == "complete" and old["papers"][0]["id"] == "W99"
    methods.assert_not_called()
    new = wait(
        launch(
            {
                "text": "Restage",
                "restage": True,
                "parent_id": old["id"],
                "research_mode": "vasp",
            }
        )
    )
    assert new["applied_count"] == 1
    assert [p["id"] for p in new["papers"]] == ["W1"]
    assert "Old review" not in new["review"]
    submit.assert_called_once()
    methods.assert_called_once()
