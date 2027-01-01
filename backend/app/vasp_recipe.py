"""Apply numeric methods evidence to conservative VASP starting values.

Only the extractor supplies evidence. Treat its records as untrusted anyway.
No source strings enter INCAR, KPOINTS or a shell script.
"""

from __future__ import annotations

import re
from fractions import Fraction
from functools import lru_cache

# Sanity limits for automatic transfer only. More extreme reported values
# remain visible in Papers. Explicit user settings use Settings validation.
_LIMITS = {
    "ENCUT": (500.0, 1500.0),
    "EDIFF": (1e-10, 1e-6),
    "EDIFFG": (-0.03, -0.001),
    "KSPACING": (0.05, 0.22),
}


@lru_cache(maxsize=512)
def _formula(text: str) -> dict[str, Fraction]:
    """Canonical elemental fractions for simple, positive stoichiometries."""
    if not re.fullmatch(r"(?:[A-Z][a-z]?(?:[0-9]+(?:\.[0-9]+)?)?)+", text):
        return {}
    parts: dict[str, Fraction] = {}
    for symbol, amount in re.findall(r"([A-Z][a-z]?)([0-9.]*)", text):
        n = Fraction(amount or "1")
        if not n:
            return {}
        parts[symbol] = parts.get(symbol, Fraction()) + n
    total = sum(parts.values())
    return {symbol: n / total for symbol, n in parts.items()}


def choose(
    evidence: list[dict],
    counts: dict[str, int],
    series_elements: tuple[str, ...],
    geometry: str,
    defaults: dict[str, float],
    locked: set[str],
    reasons: list[str],
    warnings: list[str],
) -> tuple[dict[str, float], dict[str, int]]:
    """Pick per-tag matches, then tighten only. A sweep shares one family policy."""
    total = sum(counts.values())
    fractions = {symbol: Fraction(n, total) for symbol, n in counts.items()}
    family = set(series_elements or counts)
    candidates: dict[str, list[tuple[bool, float, int]]] = {}
    values = defaults.copy()
    applied: dict[str, int] = {}
    for item in evidence:
        if not isinstance(item, dict):
            continue
        ref, tag = item.get("reference"), item.get("tag")
        material, scope = item.get("material"), item.get("scope")
        source, value = item.get("geometry"), item.get("value")
        if (
            type(ref) is not int
            or ref <= 0
            or not isinstance(material, str)
            or not 0 < len(material) <= 128
            or not isinstance(tag, str)
            or tag not in _LIMITS
            or tag not in defaults
            or type(value) not in (float, int)
            or not _LIMITS[tag][0] <= value <= _LIMITS[tag][1]
            or source not in (geometry, "unknown")
            or (source == "unknown" and tag in ("EDIFFG", "KSPACING"))
            or (geometry == "molecule" and tag == "KSPACING")
        ):
            continue
        if scope == "formula":
            if series_elements or _formula(material) != fractions:
                continue
        elif scope == "family":
            symbols = material.split("-")
            if (
                len(symbols) < 2
                or set(symbols) != family
                or not family.issuperset(counts)
                or len(symbols) != len(family)
            ):
                continue
        else:
            continue
        # Prefer formula over chemical system. Among equal scopes prefer
        # stricter values, then earlier citations for reproducibility.
        score = -value if tag in ("ENCUT", "EDIFFG") else value
        candidates.setdefault(tag, []).append((scope == "family", score, ref))

    for tag, options in candidates.items():
        by_family, score, ref = min(options)
        value = float(-score if tag in ("ENCUT", "EDIFFG") else score)
        source = "series" if series_elements else "family" if by_family else "formula"
        if tag in locked:
            reasons.append(f"Kept your {tag} setting over [{ref}] ({value:g}).")
        elif (tag in ("ENCUT", "EDIFFG") and value < defaults[tag]) or (
            tag in ("EDIFF", "KSPACING") and value > defaults[tag]
        ):
            reasons.append(f"Kept stricter {tag} over [{ref}] ({value:g}).")
        else:
            values[tag] = value
            applied[tag] = ref
            reasons.append(f"{tag} = {value:g} from [{ref}] ({source} match).")
    if applied:
        warnings.append(
            "Check each cited method for phase, functional, PAW and task compatibility. "
            "Matching stoichiometry or elements alone cannot establish convergence."
        )
    elif evidence:
        reasons.append(
            "No transferable paper settings. Using your overrides and VASP defaults."
        )
    return values, applied


def phoenix_draft(natoms: int, work: int) -> tuple[str, str]:
    """Heuristic size classes, no walltime/memory guarantee. No user interpolation."""
    for nodes, atom_limit, work_limit in (
        (1, 80, 64_000_000),
        (2, 160, 256_000_000),
        (4, 320, 1_024_000_000),
    ):
        if natoms <= atom_limit and work <= work_limit:
            break
    else:
        nodes = 8
    return f"Phoenix CPU draft · {nodes * 28} ranks", _script(nodes)


@lru_cache(maxsize=4)
def _script(nodes: int) -> str:
    # https://docs.rc.asu.edu/vasp/ and https://docs.rc.asu.edu/mpi/
    # A small number of byte-identical variants keeps local review practical.
    return (
        f"""#!/bin/bash -l
#SBATCH --job-name=jarvis-vasp
#SBATCH --constraint=broadwell&opa
#SBATCH --nodes={nodes}
#SBATCH --ntasks={nodes * 28}
#SBATCH --ntasks-per-node=28
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00

"""
        + r"""# ASU Phoenix CPU draft. Review resources, module and account before use.
# Stage licensed PAW files with jarvis_stage.py before submitting from this case.
set -eo pipefail
: "${SLURM_JOB_ID:?Use Slurm}" "${SLURM_NTASKS:?Missing task count}"
for file in POSCAR INCAR KPOINTS POTCAR; do
    [[ -s "$file" ]] || { echo "Missing $file" >&2; exit 1; }
done
for file in OUTCAR CONTCAR WAVECAR CHGCAR; do
    [[ ! -e "$file" ]] || { echo "Previous run found ($file)" >&2; exit 1; }
done

module purge
module load vasp/oneapi-6.5.1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset FI_PROVIDER
if [[ -e /sys/class/infiniband/mlx5_0 ]]; then
    export FI_PROVIDER=verbs
fi
export HYDRA_LAUNCHER_EXTRA_ARGS="--export=ALL"

# Set this to a specific standard binary if your module lists more than one.
binary=""
if [[ -z "$binary" ]]; then
    mapfile -t bins < <(compgen -c vasp_std.oneapi_ | grep -E '^vasp_std\.oneapi_[[:alnum:]_]+_cpu_omp$' | sort -u)
    if (( ${#bins[@]} == 1 )); then
        binary="${bins[0]}"
    elif (( ${#bins[@]} == 0 )) && type -P vasp_std >/dev/null; then
        binary=vasp_std
    else
        echo "Check the module and set binary in submit.sh" >&2
        exit 1
    fi
fi
exe=$(type -P "$binary")
mpiexec.hydra -genvall -np "$SLURM_NTASKS" "$exe"
"""
    )
