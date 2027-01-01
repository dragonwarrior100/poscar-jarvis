"""Exercise the evidence → recommendation → Slurm boundary without live services."""

import subprocess
from pathlib import Path

import pytest
from pymatgen.io.vasp.inputs import Incar, Kpoints

from app.vasp_prep import Profile, prepare
from app.vasp_recipe import phoenix_draft
from tests.test_vasp_prep import POSCAR, RULE, STAGE


def cited(tag: str = "ENCUT", value: object = 600, **kw: object) -> dict:
    return {
        "tag": tag,
        "value": value,
        "reference": 1,
        "material": "NiO",
        "scope": "formula",
        "geometry": "bulk",
        "quote": "A verified passage from the method section.",
        "section": "Body",
        **kw,
    }


def test_exact_match_recalculates_work_and_script() -> None:
    profiles = [
        RULE | {"max_encut": 590},
        RULE | {"name": "max-mesh", "max_kpoints": 512},
        RULE | {"name": "high", "max_kpoints": 4096},
    ]
    baseline = prepare(POSCAR, {}, profiles)
    assert baseline["profile"] != "high"
    deck = prepare(
        POSCAR,
        {"generate_submit": True},
        profiles,
        evidence=[
            cited(material="O-Ni", scope="family", value=700, reference=3),
            cited(material="O2Ni2", value=580),
            cited(material="O0.5Ni0.5", reference=2),
            cited("EDIFF", 1e-8),
            cited("EDIFFG", -0.01),
            cited("KSPACING", 0.1),
            cited("MESH", [3, 3, 3]),
        ],
    )
    assert deck["applied"] == {"ENCUT": 2, "EDIFF": 1, "EDIFFG": 1, "KSPACING": 1}
    tags = Incar.from_str(deck["incar"])
    assert tags["ENCUT"] == 600
    assert tags["EDIFF"] == 1e-8 and tags["EDIFFG"] == -0.01
    assert "KSPACING" not in tags
    assert list(Kpoints.from_str(deck["kpoints"]).kpts[0]) == [16, 16, 16]
    assert deck["plane_waves"] > baseline["plane_waves"]
    assert deck["work"] > 8 * baseline["work"]
    assert deck["profile"] == "high" and not deck["generated_submit"]
    assert deck["script"] == RULE["script"]
    assert "[2]" in " ".join(deck["reasons"])


@pytest.mark.parametrize(
    "item",
    [
        cited(value="600\nLDAU=.TRUE."),
        cited(value=1e30),
        cited(value=float("nan")),
        cited(value=490),
        cited("EDIFF", 1e-3),
        cited("EDIFFG", 0.02),
        cited("EDIFFG", -0.05),
        cited("EDIFFG", -0.001, geometry="unknown"),
        cited("KSPACING", 0.002),
        cited("KSPACING", 0.12, geometry="unknown"),
        cited("MESH", [30, 30, 30]),
        cited("LDAU", True),
        cited(material="Ni-O-Fe", scope="family"),
        cited(material="NiOO"),
        cited(material="NiO0"),
        cited(material="NiO; echo unsafe"),
        cited(geometry="slab"),
        cited(reference=True),
        cited(reference=-1),
        {},
    ],
)
def test_unrelated_or_unsafe_evidence_cannot_change_files(item: dict) -> None:
    settings = {"generate_submit": True}
    base = prepare(POSCAR, settings, [])
    deck = prepare(POSCAR, settings, [], evidence=[item])
    assert not deck["applied"]
    for key in ("incar", "kpoints", "script", "work"):
        assert deck[key] == base[key]


def test_family_sweep_has_one_policy_including_endpoints() -> None:
    a = POSCAR.replace("Ni O", "Ni Fe")
    b = a.replace("Ni Fe\n1 1", "Ni\n2")
    facts = [
        cited(material="Ni", value=670),
        cited(material="FeNi", value=640),
        cited(material="Fe-Ni", scope="family", value=580),
    ]
    for poscar in (a, b):
        deck = prepare(poscar, {}, [], evidence=facts, series_elements=("Ni", "Fe"))
        assert deck["encut"] == 580 and deck["applied"] == {"ENCUT": 1}
    assert prepare(b, {}, [], evidence=facts)["encut"] == 670


def test_user_choices_static_and_batch_enmax_win() -> None:
    facts = [cited(), cited("EDIFFG", -0.02), cited("KSPACING", 0.1)]
    for params in ({"spacing": 0.30}, {"spacing_locked": True}):
        deck = prepare(
            POSCAR, {**params, "encut": 520, "task": "static"}, [], evidence=facts
        )
        assert deck["spacing"] == params.get("spacing", 0.22)
        assert deck["encut"] == 520 and deck["applied"] == {}
        assert "EDIFFG" not in deck["incar"]
    deck = prepare(POSCAR, {"enmax": {"W": 500}}, [], evidence=facts)
    assert deck["encut"] == 650 and "ENCUT" not in deck["applied"]


def test_slab_vacuum_and_automatic_mesh() -> None:
    thin = POSCAR.replace("0 0 4", "0 0 30")
    facts = [cited("KSPACING", 0.15, geometry="slab"), cited()]
    deck = prepare(thin, {}, [], evidence=facts)
    assert deck["applied"] == {"KSPACING": 1}
    assert deck["mesh"] == [11, 11, 1] and deck["encut"] == 500
    larger = prepare(thin.replace("4 0 0", "8 0 0"), {}, [], evidence=facts)
    assert larger["mesh"] == [6, 11, 1]


def test_no_script_fallback_when_profile_excludes_case() -> None:
    deck = prepare(
        POSCAR,
        {"generate_submit": True},
        [RULE | {"max_encut": 550}],
        evidence=[cited()],
    )
    assert not deck["generated_submit"] and deck["script"] is None


def test_draft_matches_stager_and_respects_approval(tmp_path: Path) -> None:
    cases, paw, trusted = (tmp_path / path for path in ("VASP", "licensed", "reviewed"))
    cases.mkdir()
    trusted.mkdir()
    deck = prepare(POSCAR, {"generate_submit": True}, [], evidence=[cited()])
    assert deck["generated_submit"]
    Profile(name=deck["profile"], script=deck["script"])
    for key, data in {
        "POSCAR": POSCAR,
        "INCAR": deck["incar"],
        "KPOINTS": deck["kpoints"],
        "POTCAR.spec": "Ni\nO\n",
        "submit.sh": deck["script"],
    }.items():
        (cases / key).write_text(data)
    for label in ("Ni", "O"):
        (paw / label).mkdir(parents=True)
        (paw / label / "POTCAR").write_text(
            f"TITEL = PAW_PBE {label} TEST\n ENMAX = 400;\n End of Dataset\n"
        )
    with pytest.raises(ValueError, match="trusted local"):
        STAGE(cases, paw, check=True, trusted=trusted)
    (trusted / "approved.sh").write_text(deck["script"])
    STAGE(cases, paw, check=True, trusted=trusted)
    assert not (cases / "POTCAR").exists()


@pytest.mark.parametrize(
    ("atoms", "work", "nodes"),
    [(5, 1, 1), (90, 1, 2), (30, 300_000_000, 4), (321, 1, 8)],
)
def test_draft_shell_with_fake_mpi(
    atoms: int, work: int, nodes: int, tmp_path: Path
) -> None:
    _, script = phoenix_draft(atoms, work)
    assert f"#SBATCH --nodes={nodes}\n" in script
    assert f"#SBATCH --ntasks={nodes * 28}\n" in script
    assert "sbatch" not in script
    for name, body in {
        "module": "exit 0",
        "vasp_std.oneapi_test_cpu_omp": "exit 1",
        "mpiexec.hydra": 'echo "$@"',
    }.items():
        cmd = tmp_path / name
        cmd.write_text("#!/bin/bash\n" + body + "\n")
        cmd.chmod(0o700)
    for name in ("POSCAR", "KPOINTS", "INCAR"):
        (tmp_path / name).write_text("test")

    def fake() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", "-s"],
            input=script,
            check=False,
            cwd=tmp_path,
            env={
                "PATH": f"{tmp_path}:/usr/bin:/bin",
                "SLURM_JOB_ID": "1",
                "SLURM_NTASKS": str(nodes * 28),
            },
            capture_output=True,
            text=True,
        )

    assert "Missing POTCAR" in fake().stderr
    (tmp_path / "POTCAR").write_text("fake")
    result = fake()
    assert result.returncode == 0, result.stderr
    assert (
        result.stdout.strip()
        == f"-genvall -np {nodes * 28} {tmp_path}/vasp_std.oneapi_test_cpu_omp"
    )
    (tmp_path / "OUTCAR").touch()
    assert "Previous run" in fake().stderr
