"""Golden reciprocal meshes, profile boundaries and offline Slurm staging."""

import json
import runpy
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from app.vasp_prep import Profile, Settings, prepare
from pymatgen.io.vasp.inputs import Incar, Kpoints

STAGE = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "scripts/jarvis_stage.py")
)["stage"]
POSCAR = """NiO test
1
4 0 0
0 4 0
0 0 4
Ni O
1 1
Direct
0 0 0
0.5 0.5 0.5
"""
SCRIPT = "#!/bin/bash\n#SBATCH --nodes=1\nmodule load vasp\nsrun vasp_std\n"
RULE = {"name": "cpu", "script": SCRIPT}


def test_batch_cutoff_order_and_static() -> None:
    settings = Settings(
        task="static",
        enmax={"O": 400, "Ni": 365, "W": 450},
        potentials={"Ni": "Ni_pv"},
        spin=False,
    )
    result = prepare(POSCAR, settings, [])
    # 2π / (4 × 0.22) ≈ 7.14, rounded up. W is absent but controls the batch cutoff.
    assert result["mesh"] == [8, 8, 8] and result["full_kpoints"] == 512
    assert result["potentials"] == ["Ni_pv", "O"] and result["missing_enmax"] == []
    tags = Incar.from_str(result["incar"])
    assert tags["ENCUT"] == 585 and tags["NSW"] == 0 and tags["ISPIN"] == 1
    assert tags["LCHARG"] and "MAGMOM" not in tags
    assert result["script"] is result["profile"] is None
    assert list(Kpoints.from_str(result["kpoints"]).kpts[0]) == [8] * 3
    json.dumps(result, allow_nan=False)


def test_relax_spin_and_sampling_overrides() -> None:
    data = prepare(POSCAR, {}, [])
    tags = Incar.from_str(data["incar"])
    assert tags["ISPIN"] == 2 and tags["MAGMOM"] == [1, 1]
    assert tags["ISIF"] == 2 and tags["NSW"] > 0 and tags["EDIFFG"] == -0.03
    assert tags["ENCUT"] == 500 and data["missing_enmax"] == ["Ni", "O"]
    assert data["work"] == 2 * 512 * data["plane_waves"] * 2
    assert prepare(POSCAR, {"geometry": "molecule"}, [])["mesh"] == [1, 1, 1]
    assert prepare(POSCAR, {"geometry": "slab"}, [])["mesh"] == [8, 8, 1]


def test_periodic_gaps_in_skew_cell() -> None:
    # Vacuum across a cell boundary, surface normal parallel to c*, not c.
    skew = POSCAR.replace("0 0 4", "8 0 20").replace("0.5 0.5 0.5", "0.5 0.5 0.9")
    deck = prepare(skew, {}, [])
    assert deck["geometry"] == "slab"
    assert deck["gaps"][2] == pytest.approx(18)
    assert deck["mesh"] == [8, 8, 1]
    assert prepare(skew, {"geometry": "bulk"}, [])["mesh"] == [8, 8, 2]
    other_axis = POSCAR.replace("0 4 0", "0 20 0")
    assert prepare(other_axis, {}, [])["mesh"] == [8, 1, 8]


def test_selector_uses_inclusive_bounds() -> None:
    work = prepare(POSCAR, {}, [])["work"]
    matching = dict(
        RULE, min_atoms=2, max_atoms=2, max_encut=500, max_kpoints=512, max_work=work
    )
    larger = {
        "name": "large",
        "script": SCRIPT.replace("nodes=1", "nodes=2"),
        "max_atoms": 100,
    }
    choice = prepare(POSCAR, {}, [larger, matching])
    assert choice["profile"] == "cpu" and choice["script"] == SCRIPT
    assert prepare(POSCAR, {"encut": 501}, [matching, larger])["profile"] == "large"
    for criterion in (
        {"max_atoms": 1, "min_atoms": None},
        {"min_atoms": 3, "max_atoms": 4},
        {"max_encut": 499},
        {"max_kpoints": 511},
        {"max_work": work - 1},
    ):
        deck = prepare(POSCAR, {}, [matching | criterion])
        assert deck["profile"] is None and deck["script"] is None
    with pytest.raises(ValueError, match="unique"):
        prepare(POSCAR, {}, [RULE, RULE])


@pytest.mark.parametrize(
    "settings",
    [
        {"spacing": 0},
        {"spacing": float("nan")},
        {"spin": "no"},
        {"task": "MD"},
        {"encut": 410, "enmax": {"O": 435}},
        {"enmax": {"O": float("inf")}},
        {"potentials": {"Ni": "../Ni"}},
        {"potentials": {"Ni": "N"}},
        {"potentials": {"Xx": "Xx"}},
    ],
)
def test_bad_settings(settings: dict) -> None:
    with pytest.raises(ValueError):
        prepare(POSCAR, settings, [])


@pytest.mark.parametrize(
    "change",
    [
        {"script": "srun vasp"},
        {"script": SCRIPT.replace("--nodes", "--array")},
        {"script": SCRIPT.replace("--nodes", "-D")},
        {"script": SCRIPT.replace("\n", "\r\n")},
        {"max_kpoints": 0},
        {"min_atoms": 5, "max_atoms": 4},
    ],
)
def test_bad_profile(change: dict) -> None:
    with pytest.raises(ValueError):
        Profile.model_validate(RULE | change)


@pytest.fixture()
def exported(tmp_path: Path) -> tuple[Path, Path, Path]:
    cases, paw, trust = (tmp_path / x for x in ["cases", "licensed", "trusted"])
    trust.mkdir()
    (trust / "cpu.sbatch").write_text(SCRIPT)
    deck = prepare(POSCAR, {"potentials": {"Ni": "Ni_pv"}}, [RULE])
    for i in ("01", "02"):
        folder = cases / i
        folder.mkdir(parents=True)
        for name, data in {
            "POSCAR": POSCAR,
            "POTCAR.spec": "\n".join(deck["potentials"]) + "\n",
            "INCAR": deck["incar"],
            "KPOINTS": deck["kpoints"],
            "submit.sh": deck["script"],
        }.items():
            (folder / name).write_text(data)
    for label in deck["potentials"]:
        (paw / label).mkdir(parents=True)
        (paw / label / "POTCAR").write_text(
            f" TITEL  = PAW_PBE {label} TEST\n ENMAX = 400.0; ENMIN = 300;\n End of Dataset\n"
        )
    return cases, paw, trust


def test_local_staging(
    exported: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    cases, paw, trust = exported
    mock = MagicMock(
        return_value=subprocess.CompletedProcess([], 0, stdout=b"1234;testing\n")
    )
    monkeypatch.setattr(subprocess, "run", mock)
    STAGE(cases, paw, check=True)
    assert not (cases / "01/POTCAR").exists()
    STAGE(cases, paw)
    assert not mock.called
    assert (cases / "01/POTCAR").read_bytes() == (paw / "Ni_pv/POTCAR").read_bytes() + (
        paw / "O/POTCAR"
    ).read_bytes()
    STAGE(cases, paw, submit=True, trusted=trust)
    assert mock.call_count == 2 and mock.call_args.args == (["sbatch", "--parsable"],)
    assert mock.call_args.kwargs["input"] == SCRIPT.encode()
    assert "1234;testing" in (cases / "02/.jarvis-sbatch").read_text()
    with pytest.raises(ValueError, match="earlier submission"):
        STAGE(cases, paw, submit=True, trusted=trust)
    assert mock.call_count == 2


@pytest.mark.parametrize(
    "bad,text",
    [
        ("POTCAR.spec", "O\nNi_pv"),
        ("POTCAR.spec", "../Ni_pv\nO"),
        ("POTCAR.spec", "Ni_pv"),
        ("INCAR", "ENCUT = 399"),
        ("INCAR", "ENCUT = 500; ENCUT = 300"),
        ("KPOINTS", ""),
        ("submit.sh", SCRIPT + "echo changed"),
        ("POTCAR", "stale"),
        ("OUTCAR", "stale"),
    ],
)
def test_batch_preflight(
    exported: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    bad: str,
    text: str,
) -> None:
    cases, paw, trust = exported
    mock = MagicMock()
    monkeypatch.setattr(subprocess, "run", mock)
    (cases / "02" / bad).write_text(text)
    with pytest.raises(ValueError):
        STAGE(cases, paw, submit=True, trusted=trust)
    assert not mock.called and not (cases / "01/POTCAR").exists()


def test_block_unsafe_paths_and_paw(exported: tuple[Path, Path, Path]) -> None:
    cases, paw, _ = exported
    with pytest.raises(ValueError, match="trusted"):
        STAGE(cases, paw, submit=True)
    with pytest.raises(ValueError, match="outside"):
        STAGE(cases, paw, submit=True, trusted=cases / "01")
    (cases / "01/POTCAR").symlink_to(cases / "unwritten")
    with pytest.raises(ValueError, match="symlink"):
        STAGE(cases, paw)
    (cases / "01/POTCAR").unlink()
    (paw / "O/POTCAR").write_bytes((paw / "Ni_pv/POTCAR").read_bytes())
    with pytest.raises(ValueError, match="TITEL"):
        STAGE(cases, paw)


def test_interrupted_submission(
    exported: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    cases, paw, trust = exported
    mock = MagicMock(side_effect=subprocess.TimeoutExpired(["sbatch"], 60))
    monkeypatch.setattr(subprocess, "run", mock)
    with pytest.raises(subprocess.TimeoutExpired):
        STAGE(cases, paw, submit=True, trusted=trust)
    with pytest.raises(ValueError, match="earlier submission"):
        STAGE(cases, paw, submit=True, trusted=trust)
    assert mock.call_count == 1


def test_single_point_binary_filter() -> None:
    gamma = {"name": "gamma", "script": SCRIPT.replace("vasp_std", "vasp_gam.oneapi")}
    normal = {"name": "normal", "script": SCRIPT + "# vasp_gam is a different binary\n"}
    data = prepare(POSCAR, {}, [gamma, normal])
    assert data["profile"] == "normal"
    assert "vasp_gam" in " ".join(data["reasons"])
    assert prepare(POSCAR, {}, [gamma])["profile"] is None
    assert (
        prepare(POSCAR, {"geometry": "molecule"}, [normal, gamma])["profile"] == "gamma"
    )


def test_check_with_trust_never_submits(
    exported: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    cases, paw, trust = exported
    mock = MagicMock()
    monkeypatch.setattr(subprocess, "run", mock)
    STAGE(cases, paw, trusted=trust, check=True)
    assert not (cases / "01/POTCAR").exists()
    STAGE(cases, paw, trusted=trust)
    assert (cases / "01/POTCAR").exists()
    assert not mock.called
    (trust / "cpu.sbatch").write_text(SCRIPT + "# changed")
    with pytest.raises(ValueError, match="trusted local script"):
        STAGE(cases, paw, trusted=trust, check=True)
