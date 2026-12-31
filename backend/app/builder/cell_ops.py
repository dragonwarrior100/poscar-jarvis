"""Cell-setting conversion and deterministic cell operations.

Moved verbatim from ``app.builder`` (task 11c pure refactor): the cell
helpers (``conventional`` / ``primitive`` / ``as_is`` conversion) and the
deterministic cell operations supercell / strain / perturb. Every operation
is a pure function ``(Structure, OpSpec, rng) -> Structure`` that never
mutates its input.
"""

from __future__ import annotations

import logging
import random

import numpy as np
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from app.intent import PerturbOp, StrainOp, SupercellOp

log = logging.getLogger(__name__)


#: Valid cell settings (mirrors the ``Cell`` literal in :mod:`app.intent`).
_CELLS: tuple[str, ...] = ("conventional", "primitive", "as_is")


def _coerce_cell(cell: str) -> str:
    if cell not in _CELLS:
        raise ValueError(f"cell must be one of {_CELLS}, got {cell!r}")
    return cell


def _convert_cell(structure: Structure, cell: str) -> Structure:
    """Convert a structure to the requested cell setting via spglib.

    ``as_is`` returns the input untouched. Used for prototype-built structures;
    Materials Project structures are converted inside :mod:`app.mp_client`
    (which owns the fetch), so this helper is only for sources built locally.
    """
    _coerce_cell(cell)
    if cell == "as_is":
        return structure
    analyzer = SpacegroupAnalyzer(structure, symprec=0.01)
    if cell == "conventional":
        return analyzer.get_conventional_standard_structure()
    return analyzer.get_primitive_standard_structure()


def _apply_supercell(structure: Structure, op: SupercellOp) -> Structure:
    """Apply a supercell scaling (3-vector of repeats or full 3x3 matrix).

    ``Structure.make_supercell`` accepts both shapes directly; the intent
    validator guarantees integers and a positive determinant. The input is
    copied so the operation stays pure.
    """
    matrix = np.array(op.scaling)
    if matrix.ndim == 1:
        matrix = np.diag(matrix)
    if np.max(np.abs(matrix)) > 50 or len(structure) * round(np.linalg.det(matrix)) > 2000:
        raise ValueError("Reduce the supercell to at most 2000 atoms and matrix entries to ±50")
    result = structure.copy()
    result.make_supercell(op.scaling)
    log.info(
        "supercell %s: %d -> %d sites",
        op.scaling,
        structure.num_sites,
        result.num_sites,
    )
    return result


def _apply_strain(structure: Structure, op: StrainOp) -> Structure:
    """Scale each lattice vector by ``1 + percent/100``, keeping fractional
    coordinates fixed.

    The intent schema bounds each component to -50..50, so factors stay in
    0.5..1.5 and a lattice vector can never reach zero here; shrinking one
    below the validator's 1 Å floor is the validator's problem to report, not
    this op's. ``Structure.apply_strain`` mutates in place, so it runs on a
    copy. Purely deterministic: no ``rng`` draws.
    """
    result = structure.copy()
    strain = [component / 100.0 for component in op.percent]
    result.apply_strain(strain)
    log.info(
        "strain %s%%: a,b,c = %.3f, %.3f, %.3f Å (was %.3f, %.3f, %.3f)",
        op.percent,
        result.lattice.a,
        result.lattice.b,
        result.lattice.c,
        structure.lattice.a,
        structure.lattice.b,
        structure.lattice.c,
    )
    return result


def _apply_perturb(
    structure: Structure, op: PerturbOp, rng: random.Random
) -> Structure:
    """Jitter every atom by a random Cartesian displacement per axis.

    Each of the 3N Cartesian components draws ``rng.uniform(-max, +max)``
    independently, walking sites in order, so the perturbation is fully
    reproducible from the build seed (AGENTS.md §4). The cell is untouched;
    only coordinates move. Fractional coordinates are *not* wrapped into
    [0, 1): a value like -0.02 is an equally valid periodic position to
    pymatgen and to the POSCAR writer, so atoms nudged across a cell face
    keep their small negative coordinate instead of jumping.
    """
    max_disp = op.max_disp_ang
    disp = np.array(
        [
            [rng.uniform(-max_disp, max_disp) for _ in range(3)]
            for _ in range(structure.num_sites)
        ]
    )
    if disp.size == 0:  # pragma: no cover - empty structures cannot be built
        disp = disp.reshape(0, 3)
    new_frac = structure.lattice.get_fractional_coords(
        structure.cart_coords + disp
    )
    result = structure.copy()
    result.frac_coords = new_frac
    log.info(
        "perturb: displaced %d sites by up to %g Å per Cartesian axis",
        structure.num_sites,
        max_disp,
    )
    return result
