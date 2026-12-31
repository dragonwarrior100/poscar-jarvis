"""Select and check a stoichiometric cleavage by the exposed atomic planes."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from pymatgen.core import Element, Structure
from pymatgen.core.surface import Slab, SlabGenerator

# Treat numerical noise as coplanar. Do not combine adjacent physical planes.
_PLANE_TOL_A = 1e-4
_NAMES = {element.long_name.lower(): element.symbol for element in Element}


def _formula(symbols: Counter[str]) -> str:
    """Compare planes by reduced integer counts, independent of tiling and order."""
    divisor = math.gcd(*symbols.values())
    return "".join(
        element + (str(count // divisor) if count > divisor else "")
        for element, count in sorted(
            symbols.items(),
            key=lambda item: (Element(item[0]).data.get("X", 100), item[0]),
        )
    )


@dataclass(frozen=True)
class Termination:
    side: str
    formula: str

    def accepts(self, top: str, bottom: str) -> bool:
        if self.side == "bottom":
            return bottom == self.formula
        if self.side == "both":
            return top == bottom == self.formula
        return top == self.formula


def termination_request(hint: str | None) -> Termination | None:
    if hint is None or hint.strip().lower() in {"auto", "automatic"}:
        return None
    text = hint.strip().replace("‑", "-")
    text = re.sub(
        r"[- ]+(?:terminated|termination)(?: (?:face|surface))?$",
        "",
        text,
        flags=re.IGNORECASE,
    )
    match = re.fullmatch(
        r"(?:(top|bottom|both)(?:\s*:\s*|\s+))?(\w+)", text, re.IGNORECASE
    )
    if not match:
        raise ValueError(
            "Specify the termination as O, bottom:Si, both:O or a plane formula such as SrO."
        )
    name = match[2]
    formula = _NAMES.get(name.lower(), name)
    if not re.fullmatch(r"(?:[A-Z][a-z]?[0-9]*)+", formula):
        if Element.is_valid_symbol(formula.capitalize()):
            formula = formula.capitalize()
        else:
            raise ValueError(
                "Use an element symbol, element name or atomic plane formula for the termination."
            )
    counts = Counter()
    for token, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        if not Element.is_valid_symbol(token) or (n and (len(n) > 5 or int(n) == 0)):
            raise ValueError("Invalid element or count in surface termination.")
        counts[token] += int(n or 1)
    return Termination((match[1] or "top").lower(), _formula(counts))


def _faces(z: np.ndarray, symbols: list[str]) -> tuple[str, str]:
    return tuple(
        _formula(
            Counter(
                symbols[i] for i in np.flatnonzero(np.abs(z - height) <= _PLANE_TOL_A)
            )
        )
        for height in (z.max(), z.min())
    )


def verify_faces(
    z: np.ndarray, symbols: list[str], request: Termination
) -> tuple[str, str]:
    """Check the measured outer planes again after strain, repeats and stacking."""
    top, bottom = _faces(z, symbols)
    if not request.accepts(top, bottom):
        raise ValueError(
            f"Requested {request.side} termination {request.formula}. "
            f"Measured top {top}, bottom {bottom}."
        )
    return top, bottom


def plane_heights(s: Structure) -> np.ndarray:
    a, b = s.lattice.matrix[:2]
    return s.frac_coords[:, 2] * (s.volume / np.linalg.norm(np.cross(a, b)))


def cleavage_note(slab: Slab) -> str:
    top, bottom = _faces(plane_heights(slab), [site.specie.symbol for site in slab])
    return (
        f"Cleavage at fractional shift {slab.shift:.6f} exposes top {top}, bottom {bottom}. "
        "Unpassivated starting surfaces. Check reconstruction and converge slab thickness before DFT."
    )


def select_slab(
    generator: SlabGenerator,
    request: Termination,
    *,
    symmetric: bool = False,
) -> Slab:
    """Cut between successive bulk planes, retaining whole oriented unit cells.

    Prefer identical exposed plane compositions, then the widest matching gap,
    then the smallest fractional shift. These are geometric choices only.
    """
    cell = generator.oriented_unit_cell
    if not cell.is_ordered:
        raise ValueError(
            "Order partial occupancies before choosing a surface termination."
        )
    a, b = cell.lattice.matrix[:2]
    height = cell.volume / np.linalg.norm(np.cross(a, b))
    coords = cell.frac_coords[:, 2] % 1
    symbols = [site.specie.symbol for site in cell]
    planes = np.sort(coords)
    gaps = np.diff(planes, append=planes[0] + 1)
    candidates = []
    available = set()
    for index in np.flatnonzero(gaps * height > _PLANE_TOL_A):
        shift = float((planes[index] + gaps[index] / 2) % 1)
        top, bottom = _faces(((coords - shift) % 1) * height, symbols)
        available.add(f"{top}/{bottom}")
        if request.accepts(top, bottom):
            candidates.append((top != bottom, -round(float(gaps[index]), 10), shift))
    n = math.ceil(generator.min_slab_size / height)
    for _, _, shift in sorted(candidates):
        slab = generator.get_slab(shift=shift)
        if slab.composition != cell.composition * n:
            raise ValueError(
                "Cleavage changed the composition of the requested oriented repeats."
            )
        if symmetric and not slab.is_symmetric():
            continue
        verify_faces(
            plane_heights(slab), [site.specie.symbol for site in slab], request
        )
        return slab
    options = ", ".join(sorted(available)[:16])
    symmetry_hint = (
        " Try symmetric=false if asymmetric surfaces are acceptable."
        if symmetric
        else ""
    )
    raise ValueError(
        f"No {'symmetric ' if symmetric else ''}stoichiometric cleavage for "
        f"{request.side} termination {request.formula} on {tuple(map(int, generator.miller_index))}. "
        f"Available top/bottom planes before symmetry filtering include {options}. "
        f"Choose another termination or Miller face.{symmetry_hint}"
    )
