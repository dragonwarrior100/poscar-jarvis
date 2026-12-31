"""Stage a JARVIS export on a licensed cluster using only the Python stdlib.

  python3 jarvis_stage.py CASES --potentials /path/to/potpaw_PBE --check --trusted ~/my-scripts
  python3 jarvis_stage.py CASES --potentials /path/to/potpaw_PBE
  python3 jarvis_stage.py CASES --potentials /path/to/potpaw_PBE --submit --trusted ~/my-scripts

CASES is the extracted VASP subtree. The potential layout is LABEL/POTCAR.
A trusted directory, outside CASES, contains your own previously reviewed
standalone .sh/.sbatch/.slurm scripts. The bytes must match exactly. Use
--check with --trusted to verify script matches before submission. Stage in
private scratch. Never send the assembled POTCARs back to JARVIS or Git.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
from pathlib import Path


def _regular(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or unsafe regular file: {path}")
    return path.read_bytes()


def _read_paw(root: Path, label: str) -> tuple[bytes, float]:
    path = (root / label / "POTCAR").resolve(strict=True)
    if root not in path.parents:
        raise ValueError(f"PAW file outside the potential directory for {label}")
    raw = _regular(path)
    text = raw.decode("latin-1")
    titles = re.findall(r"(?m)^\s*TITEL\s*=\s*([^\n]+)", text)
    if len(titles) != 1 or titles[0].split()[:2] != ["PAW_PBE", label]:
        raise ValueError(f"Expected one PAW_PBE {label} TITEL")
    if (
        text.count("End of Dataset") != 1
        or not text.rstrip().endswith("End of Dataset")
        or not raw.endswith(b"\n")
    ):
        raise ValueError(f"Incomplete or multiple datasets for {label}")
    matches = re.findall(r"\bENMAX\s*=\s*([^;\s]+)", text)
    if len(matches) != 1:
        raise ValueError(f"Expected one ENMAX for {label}")
    value = float(matches[0].replace("D", "E"))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid ENMAX for {label}")
    return raw, value


def _cutoff(folder: Path) -> float:
    lines = _regular(folder / "INCAR").decode().splitlines()
    active = "\n".join(re.split(r"[!#]", line)[0] for line in lines)
    entries = re.findall(r"(?i)\bENCUT\s*=\s*([^;\s]+)", active)
    if len(entries) != 1:
        raise ValueError(f"Expected exactly one ENCUT in {folder}")
    value = float(entries[0])
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid ENCUT in {folder}")
    return value


def _labels(folder: Path) -> list[str]:
    lines = _regular(folder / "POSCAR").decode().splitlines()
    labels = _regular(folder / "POTCAR.spec").decode().splitlines()
    if len(lines) < 9 or not labels or len(labels) != len(lines[5].split()):
        raise ValueError(f"POSCAR and POTCAR.spec disagree in {folder}")
    counts = [int(n) for n in lines[6].split()]
    start = 9 if lines[7].lstrip().lower().startswith("s") else 8
    if (
        len(counts) != len(labels)
        or min(counts) < 1
        or len(lines) < start + sum(counts)
    ):
        raise ValueError(f"Invalid POSCAR counts in {folder}")
    for symbol, label in zip(lines[5].split(), labels):
        match = re.fullmatch(r"([A-Z][a-z]?)(?:_[A-Za-z0-9_]+|\d*\.\d+)?", label)
        if not match or match[1] != symbol:
            raise ValueError(f"Wrong potential label or order in {folder}")
    k = _regular(folder / "KPOINTS").decode().splitlines()
    if (
        len(k) < 5
        or k[1].strip() != "0"
        or k[2].strip().lower() != "gamma"
        or len(k[3].split()) != 3
        or min(map(int, k[3].split())) < 1
        or list(map(float, k[4].split())) != [0, 0, 0]
    ):
        raise ValueError(f"Expected an automatic Gamma mesh in {folder}")
    return labels


def _submit(folder: Path, script: bytes) -> None:
    # Create the claim before contacting Slurm. A timeout may hide an accepted
    # job. Leave an unresolved claim until the operator checks the scheduler.
    receipt = folder / ".jarvis-sbatch"
    with receipt.open("x", encoding="ascii") as file:
        file.write(
            "Attempted submission. Verify with squeue or sacct before any retry.\n"
        )
        file.flush()
        os.fsync(file.fileno())
        result = subprocess.run(
            ["sbatch", "--parsable"],
            cwd=folder,
            input=script,
            stdout=subprocess.PIPE,
            check=True,
            timeout=60,
        )
        answer = result.stdout.decode("ascii").strip()
        if not re.fullmatch(r"\d+(;[A-Za-z0-9_.-]+)?", answer):
            raise ValueError(
                f"Unrecognized job receipt in {folder}. Check sacct before retrying."
            )
        file.write(f"Job {answer}\n")
    print(f"{folder}: submitted job {answer}")


def stage(
    cases: Path,
    potentials: Path,
    *,
    submit: bool = False,
    trusted: Path | None = None,
    check: bool = False,
) -> None:
    root = cases.resolve(strict=True)
    source = potentials.resolve(strict=True)
    if not root.is_dir() or not source.is_dir() or source.is_relative_to(root):
        raise ValueError("Use a separate licensed potential directory outside CASES")
    allow: set[bytes] = set()
    if submit and (trusted is None or check):
        raise ValueError(
            "--submit requires --trusted and cannot be combined with --check"
        )
    if trusted is not None:
        trust = trusted.resolve(strict=True)
        if trust.is_relative_to(root):
            raise ValueError(
                "Trusted scripts must be stored outside the extracted cases"
            )
        allow = {
            _regular(path)
            for path in trust.iterdir()
            if path.suffix in {".sh", ".sbatch", ".slurm"}
        }
    # Check the entire batch before writing POTCAR or contacting Slurm. Cache
    # each dataset once per element/variant, even across many compositions.
    data: dict[str, tuple[bytes, float]] = {}
    plans: list[tuple[Path, list[str], bytes | None]] = []
    for spec in sorted(root.rglob("POTCAR.spec")):
        folder = spec.parent
        if folder.resolve() != folder or (folder / ".jarvis-sbatch").exists():
            raise ValueError(
                f"Unsafe directory or earlier submission in {folder}. Check sacct."
            )
        labels = _labels(folder)
        cutoff = _cutoff(folder)
        for label in labels:
            if label not in data:
                data[label] = _read_paw(source, label)
        required = max(data[label][1] for label in labels)
        if cutoff < required:
            raise ValueError(f"{folder}: ENCUT {cutoff:g} below ENMAX {required:g} eV")
        target = folder / "POTCAR"
        if target.exists() and _regular(target) != b"".join(
            data[label][0] for label in labels
        ):
            raise ValueError(f"Refusing to overwrite a different {target}")
        if target.is_symlink():
            raise ValueError(f"Unsafe symlink: {target}")
        script = None
        if trusted is not None:
            if any(
                (folder / f).exists()
                for f in ("OUTCAR", "WAVECAR", "CHGCAR", "CONTCAR")
            ):
                raise ValueError(f"Previous VASP data in {folder}. Use a fresh export.")
            script = _regular(folder / "submit.sh")
            if not script.startswith(b"#!") or script not in allow:
                raise ValueError(
                    f"{folder}/submit.sh does not exactly match a trusted local script"
                )
        plans.append((folder, labels, script if submit else None))
        print(
            f"{folder}: {' '.join(labels)}, max ENMAX {required:g} eV, ENCUT {cutoff:g} eV"
        )
    if not plans:
        raise ValueError("No POTCAR.spec files found below CASES")
    if check:
        print(f"Checked {len(plans)} cases. No files written or jobs submitted.")
        return
    for folder, labels, _ in plans:
        target = folder / "POTCAR"
        if not target.exists():
            with open(
                target, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)
            ) as out:
                for label in labels:
                    out.write(data[label][0])
    print(f"Staged {len(plans)} cases. Keep the licensed POTCARs private.")
    for folder, _, script in plans:
        if script is not None:
            _submit(folder, script)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("cases", type=Path)
    parser.add_argument("--potentials", type=Path, required=True)
    parser.add_argument(
        "--check", action="store_true", help="Validate inputs without writing POTCARs"
    )
    parser.add_argument(
        "--submit", action="store_true", help="Submit each prepared case to Slurm"
    )
    parser.add_argument(
        "--trusted", type=Path, help="Directory of previously reviewed local scripts"
    )
    args = parser.parse_args()
    try:
        stage(
            args.cases,
            args.potentials,
            submit=args.submit,
            trusted=args.trusted,
            check=args.check,
        )
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Stopped: {exc}\n")


if __name__ == "__main__":
    main()
