"""Local measurements for the post-Studio review. Never send structures or scripts."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
from ase.geometry.geometry import general_find_mic
from pymatgen.core import Structure

from app.campaign_structures import flags, parse_poscar

# These are inspection prompts, not convergence criteria or phase classifiers.
_MOVE_A = 0.5
_STRAIN_PCT = 5.0
_VOLUME_PCT = 10.0
_EXAMPLES = 6


def geometry_change(original: Structure, final: Structure) -> dict:
    """Compare matched atom indices after mapping the original into the final cell."""
    a, b = original.lattice.matrix, final.lattice.matrix
    strain = volume = shift = 0.0
    if not np.array_equal(a, b):
        deformation = np.linalg.solve(a, b)
        # Singular values exclude rigid cell rotation and capture shear too.
        stretches = np.linalg.svd(deformation, compute_uv=False)
        strain = 100 * float(np.abs(stretches - 1).max())
        volume = 100 * float(np.linalg.det(deformation) - 1)
    if original is not final:
        delta = final.frac_coords - original.frac_coords
        displacement = (delta - np.rint(delta)) @ b
        shift = float(np.linalg.norm(displacement, axis=1).max())
        # Nearest fractional wrapping is exact in a diagonal cell. In a skew
        # cell a vector shorter than half the least interplanar spacing is
        # also guaranteed minimal. Reduce the lattice for everything else.
        if np.count_nonzero(b) != 3:
            heights_inv = np.linalg.norm(final.lattice.inv_matrix, axis=0)
            if 2 * shift * heights_inv.max() >= 1:
                _, lengths = general_find_mic(displacement, b, pbc=(True, True, True))
                shift = float(lengths.max())
    return {
        "max_displacement_A": shift,
        "cell_strain_pct": strain,
        "volume_change_pct": volume,
        "geometry_flag": shift >= _MOVE_A
        or strain >= _STRAIN_PCT
        or abs(volume) >= _VOLUME_PCT,
    }


def _comparison(case: dict, group: str) -> tuple[bytes, str]:
    """Further partition Studio groups using the validated *input*, even in relax mode."""
    text = case["poscar"]
    rows = text.strip().splitlines()
    # Preserve the original scale, lattice, species order and absolute atom
    # counts. Different numeric spellings can conservatively split a group.
    header = tuple(line.split() for line in rows[1:7])
    key = (group, case["family"], case.get("slab"), case.get("molecule"), header)
    signature = hashlib.sha256(repr(key).encode())
    if rows[7].strip().lower().startswith("s"):
        structure = parse_poscar(text)
        free = flags(structure)
        signature.update(free.tobytes())
        signature.update(structure.frac_coords[~free].tobytes())
    counts: dict[str, int] = {}
    for el, n in zip(header[4], header[5], strict=True):
        counts[el] = counts.get(el, 0) + int(n)
    formula = "".join(el + (str(n) if n > 1 else "") for el, n in counts.items())
    return signature.digest(), formula


@dataclass(slots=True)
class _Group:
    formula: str
    members: int = 0
    winner: str = ""
    runner_up: str | None = None
    low: float = math.inf
    second: float = math.inf
    high: float = -math.inf

    def add(self, cid: str, energy: float) -> None:
        self.members += 1
        self.high = max(self.high, energy)
        if energy < self.low:
            self.runner_up, self.second = self.winner, self.low
            self.winner, self.low = cid, energy
        elif energy < self.second:
            self.runner_up, self.second = cid, energy


def _settings(deck: dict | None) -> dict | None:
    if not deck:
        return None
    spin = re.search(r"(?m)^ISPIN\s*=\s*([12])\s*$", deck["incar"])
    return {
        "encut": deck["encut"],
        "mesh": deck["mesh"],
        "ispin": int(spin[1]) if spin else None,
        "geometry": deck["geometry"],
        "missing_enmax": bool(deck["missing_enmax"]),
    }


def _metrics(cases: Mapping[str, dict], cid: str, result: dict) -> dict:
    # Older archives saved before geometry tracking can still be restaged.
    return result.get("geometry_change") or geometry_change(
        parse_poscar(cases[cid]["poscar"]), parse_poscar(result["poscar"])
    )


def summarize(
    cases: Mapping[str, dict],
    results: Mapping[str, dict],
    rows: list[dict],
    *,
    details: Mapping[str, dict] | None = None,
    stop: Callable[[], None] | None = None,
) -> dict:
    """Summarize one campaign's verified gaudi.read_results, including partial runs.

    Studio selection already encodes convergence, geometry and force checks.
    Keep only scalar group statistics and re-read just the representative
    winners from the disk-backed indexes. Never rank by a reduced formula.
    """
    groups: dict[bytes, _Group] = {}
    eligible = flagged = changed = 0
    examples: list[str] = []
    flagged_examples: list[str] = []
    for row in rows:
        if stop:
            stop()
        cid = row["id"]
        result = results.get(cid)
        if not result:
            continue
        if result.get("changed_pairs"):
            changed += 1
            if len(examples) < _EXAMPLES:
                examples.append(cid)
            continue
        if result["selection"] not in {"low energy", "diversity", "reserve", "relaxed"}:
            continue
        case = cases[cid]
        energy = result["energy_eV"]
        if not math.isfinite(energy) or not result.get("group"):
            continue
        key, formula = _comparison(case, result["group"])
        if key not in groups:
            groups[key] = _Group(formula)
        groups[key].add(cid, energy)
        eligible += 1
        if _metrics(cases, cid, result)["geometry_flag"]:
            flagged += 1
            if len(flagged_examples) < _EXAMPLES:
                flagged_examples.append(cid)

    compared = sum(g.members > 1 for g in groups.values())
    leads: list[dict] = []
    # Sample evenly in request order, prioritizing groups with alternatives.
    # No cross-group energy score participates in choosing examples.
    for multiple, size in ((True, compared), (False, len(groups) - compared)):
        take = min(_EXAMPLES - len(leads), size)
        if not take:
            continue
        indices = {((2 * i + 1) * size) // (2 * take) for i in range(take)}
        pool = (g for g in groups.values() if (g.members > 1) == multiple)
        for i, g in enumerate(pool):
            if i not in indices:
                continue
            cid = g.winner
            result = results[cid]
            deck = details[cid].get("vasp") if details is not None else None
            leads.append(
                {
                    "id": cid,
                    "formula": g.formula,
                    "members": g.members,
                    "energy_eV": g.low,
                    "spread_eV": g.high - g.low if multiple else None,
                    "runner_up_id": g.runner_up if multiple else None,
                    "runner_up_delta_eV": g.second - g.low if multiple else None,
                    "force_eV_A": result["force"],
                    **_metrics(cases, cid, result),
                    "vasp": _settings(deck),
                }
            )
    return {
        "converged": eligible,
        "excluded": len(rows) - eligible,
        "groups": len(groups),
        "compared_groups": compared,
        "geometry_flags": flagged,
        "geometry_flag_examples": flagged_examples,
        "changed_pairs_cases": changed,
        "changed_pairs_examples": examples,
        "leads": leads,
    }


def render(summary: dict) -> str:
    """Report actual measurements independently of model or search availability."""
    lines = [
        (
            f"Eligible converged results · {summary['converged']:,}\n"
            f"Groups · {summary['groups']:,} total, {summary['compared_groups']:,} with alternatives\n"
            f"Excluded · {summary['excluded']:,} (duplicates, failures, missing or flagged results)"
        ),
        (
            "Compare MLIP energies only within a matching Studio group, family, "
            "input cell, species counts and constraints. These are energies per simulation cell. "
            "They cannot establish formation stability or catalytic activity."
        ),
        (
            f"Flagged for possible reconstruction · {summary['geometry_flags']:,} "
            f"(motion ≥{_MOVE_A:g} Å, absolute principal strain ≥{_STRAIN_PCT:g}% "
            f"or absolute volume change ≥{_VOLUME_PCT:g}%). Motion measures the largest periodic "
            "site displacement after uniform cell deformation. Rigid drift can contribute. "
            "These thresholds are screening hints only."
        ),
    ]
    if summary["geometry_flags"]:
        lines.append(
            f"Inspect motion and strain in {', '.join(summary['geometry_flag_examples'])}."
        )
    if summary["changed_pairs_cases"]:
        lines.append(
            f"Excluded for connectivity changes · {summary['changed_pairs_cases']:,}. "
            f"Inspect {', '.join(summary['changed_pairs_examples'])} before interpreting them."
        )
    if summary["leads"]:
        lines.append(
            "Examples in request order, prioritizing groups with alternatives."
        )
    for lead in summary["leads"]:
        comparison = (
            f"lowest of {lead['members']}, next {lead['runner_up_id']} "
            f"at +{lead['runner_up_delta_eV']:.6g} eV, "
            f"full spread {lead['spread_eV']:.6g} eV"
            if lead["members"] > 1
            else "single result, no comparison"
        )
        text = (
            f"- {lead['id']} · {lead['formula']} · {comparison}. "
            f"E = {lead['energy_eV']:.8g} eV, max force {lead['force_eV_A']:.4g} eV/Å, "
            f"max motion {lead['max_displacement_A']:.4g} Å, "
            f"max absolute strain {lead['cell_strain_pct']:.3g}%, "
            f"volume change {lead['volume_change_pct']:+.3g}%."
        )
        if lead["geometry_flag"]:
            text += " Inspect geometry."
        if deck := lead["vasp"]:
            mesh = "×".join(map(str, deck["mesh"]))
            text += f" Staged ENCUT {deck['encut']:g} eV, mesh {mesh}, ISPIN {deck['ispin']}."
            if deck["missing_enmax"]:
                text += " Verify missing PAW ENMAX values."
        else:
            text += " No VASP deck staged."
        lines.append(text)
    return "\n".join(lines)
