"""Molecule re-boxing (the ``box_molecule`` operation).

Moved verbatim from ``app.builder`` (task 11c pure refactor). Pure and
deterministic: no ``rng`` draws.
"""

from __future__ import annotations

import copy
import logging

from pymatgen.core import Lattice, Structure

from app.intent import BoxMoleculeOp

log = logging.getLogger(__name__)


def _apply_box_molecule(structure: Structure, op: BoxMoleculeOp) -> Structure:
    """Re-box the structure in an orthorhombic cell: per axis, the cell length
    is the Cartesian bounding-box extent plus ``2 * padding``, and the
    molecule is translated so its bounding-box centre sits at the cell centre
    (fractional 0.5, 0.5, 0.5).

    The new cell is aligned with the Cartesian axes regardless of the input
    lattice orientation, so an axis with zero molecular extent (linear or
    planar molecule) still gets a positive length of ``2 * padding``.
    Deterministic: no ``rng`` draws. Bonds are not rebuilt — only the cell
    and the atom positions change.
    """
    cart = structure.cart_coords
    mins = cart.min(axis=0)
    maxs = cart.max(axis=0)
    lengths = (maxs - mins) + 2.0 * op.padding_ang
    lattice = Lattice.orthorhombic(*lengths)
    center_shift = lengths / 2.0 - (mins + maxs) / 2.0
    new_frac = lattice.get_fractional_coords(cart + center_shift)
    result = Structure(
        lattice,
        [site.specie for site in structure],
        new_frac,
        # Deep copy: ``Structure.site_properties`` builds a fresh dict but
        # reuses the per-site value objects (which may themselves be lists,
        # e.g. magmom vectors), so sharing them would let a mutation of the
        # result bleed back into the input structure.
        site_properties=copy.deepcopy(structure.site_properties),
    )
    log.info(
        "box_molecule: %.3f Å padding, cell lengths %.3f x %.3f x %.3f Å "
        "(volume %.1f -> %.1f Å³)",
        op.padding_ang,
        lattice.a,
        lattice.b,
        lattice.c,
        structure.lattice.volume,
        result.lattice.volume,
    )
    return result
