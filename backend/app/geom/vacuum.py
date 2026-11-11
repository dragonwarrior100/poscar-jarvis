"""Vacuum and periodic-image separation (SPEC_STRUCTURES_V2 section 3).

``measure_vacuum`` projects atoms onto an arbitrary unit normal and treats
the axis as *periodic* with period ``h`` — the height of the cell along that
normal — so the returned gap includes the wrap-around gap and can never
exceed ``h``. This fixes the deployed bug where the vacuum was computed as
``c - (max_z - min_z)`` in Cartesian z and could exceed the cell height
along the true normal (SPEC section 0).

``image_distances`` measures the smallest atom-to-periodic-image distance
along displacements that cross a *non-periodic* direction — the
spurious-interaction check that will back checker code E002 (task 12).

Failure modes
-------------
* ``TypeError`` for anything that is not a pymatgen ``Structure``.
* ``ValueError`` from :func:`measure_vacuum` for an empty structure or a
  normal that is not parallel to any reciprocal-lattice vector (no rational
  period exists, so a periodic gap is undefined).
* ``AssertionError`` from :func:`measure_vacuum` if the computed gap ever
  exceeds the cell height — a violated internal invariant, never a normal
  result. The largest possible gap is the full period (one lone atom).
* :func:`image_distances` returns ``math.inf`` when every direction is
  periodic (a bulk crystal has no image interactions to measure) and
  ``ValueError`` for an empty structure or malformed ``periodic`` flags.
* Image displacements are searched within +-2 cells per non-periodic
  direction; the result is exact whenever the true nearest image is within
  that range, which holds for every separation this app cares about
  (vacuum gaps of a few to a few tens of angstroms).
"""

from __future__ import annotations

import logging
import math
from itertools import product
from typing import Sequence

import numpy as np
from pymatgen.core import Lattice, Structure
from scipy.spatial import cKDTree

from app.geom.bonding import _canonical_unit

log = logging.getLogger(__name__)

#: Search range for the integer Miller index of a normal direction.
_MILLER_SEARCH_RANGE = 12

#: Cached ``(h, k, l)`` grids per search range, built once and reused for
#: every call (25**3 = 15625 rows for the default range; the vectorised
#: search over them costs a few ms where the old per-row Python loop cost
#: about 200 ms — the single largest fixed cost in every build).
_HKL_GRID_CACHE: dict[int, np.ndarray] = {}


def _hkl_grid(search_range: int) -> np.ndarray:
    """All non-zero integer triples in ``[-r, r]**3`` as an ``(N, 3)`` array."""
    grid = _HKL_GRID_CACHE.get(search_range)
    if grid is None:
        axes = np.arange(-search_range, search_range + 1)
        h, k, l = np.meshgrid(axes, axes, axes, indexing="ij")
        grid = np.stack((h.ravel(), k.ravel(), l.ravel()), axis=1)
        grid = grid[np.any(grid != 0, axis=1)]
        _HKL_GRID_CACHE[search_range] = grid
    return grid

#: Parallelism tolerance: |g x n| <= tol * |g| with n a unit vector.
_PARALLEL_TOLERANCE = 1e-6

#: Invariant slack: a measured gap may exceed the cell height by no more
#: than this fraction of floating-point noise.
_HEIGHT_SLACK = 1e-9

#: Image offsets per non-periodic direction run over ``-2..2`` (see module
#: docstring): 3^k - 1 candidate displacements for k non-periodic axes.
_IMAGE_OFFSET_RANGE = 2


def c_star_normal(lattice: Lattice) -> tuple[float, float, float]:
    """Unit Cartesian normal along the reciprocal c axis (the ``c*`` direction).

    For every slab this app's v1 builder cuts, the surface normal is along
    ``c*`` (the in-plane lattice vectors span the surface plane), so this is
    the direction along which slab vacuum must be measured — *not* Cartesian
    z, which is wrong for non-orthogonal slab cells.
    """
    return _canonical_unit(lattice.inv_matrix[:, 2])


def period_along_normal(lattice: Lattice, normal: Sequence[float]) -> float:
    """Cell height (Å) along ``normal``: the period of projections onto it.

    For a lattice-rational normal (parallel to some ``h*b1 + k*b2 + l*b3``)
    the projections of all periodic images repeat with period
    ``h = 1 / |g_primitive|``. For a hexagonal c-normal this reduces to the
    SPEC's ``V / |a x b|``: ``|c*| = 1/c`` so ``h = c``.

    The primitive (smallest ``|g|``, i.e. largest period) reciprocal vector
    parallel to ``normal`` is found by an exhaustive integer search over
    Miller indices, so supercell settings (e.g. ``(0 0 2)`` in a doubled
    cell) are handled correctly. The search is vectorised over the full
    ``(2r + 1)**3`` grid in one batch (a few ms) rather than looping over
    candidate rows in Python (about 200 ms for the default range).

    Raises:
        ValueError: no reciprocal-lattice vector within the search range is
            parallel to ``normal`` (irrational direction: undefined period).
    """
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    hkl = _hkl_grid(_MILLER_SEARCH_RANGE)
    # Row i of ``hkl @ inv_matrix.T`` equals ``inv_matrix @ hkl_i``.
    g = hkl @ np.asarray(lattice.inv_matrix, dtype=float).T
    g_norm = np.linalg.norm(g, axis=1)
    cross_norm = np.linalg.norm(np.cross(g, n), axis=1)
    parallel = (g_norm > 0.0) & (cross_norm <= _PARALLEL_TOLERANCE * g_norm)
    if not bool(np.any(parallel)):
        raise ValueError(
            "normal "
            f"({n[0]:.6f}, {n[1]:.6f}, {n[2]:.6f}) is not parallel to any "
            f"reciprocal-lattice vector within Miller index range "
            f"+-{_MILLER_SEARCH_RANGE}; cannot determine the cell period, "
            "so no periodic vacuum gap is defined"
        )
    return 1.0 / float(np.min(g_norm[parallel]))


def measure_vacuum(structure: Structure, normal: Sequence[float]) -> float:
    """Largest empty gap (Å) along ``normal``, including the wrap-around gap.

    Atoms are projected onto the unit normal; the axis is periodic with
    period ``h`` = :func:`period_along_normal`; the vacuum is the largest
    gap between consecutive projections *modulo h*, wrap-around included.
    The result is therefore always ``<= h`` (asserted) — it can never exceed
    the cell height along the normal, the failure mode of the old
    Cartesian-z code.

    Args:
        structure: pymatgen ``Structure`` (never mutated).
        normal: direction to measure along; normalised internally. For a
            layer, pass its :func:`~app.geom.bonding.layer_normal`.

    Returns:
        The largest gap in Å. A single-atom cell returns the full period
        ``h`` (everything else is vacuum).

    Raises:
        TypeError: ``structure`` is not a pymatgen ``Structure``.
        ValueError: empty structure, or a normal with no rational period.
        AssertionError: internal invariant violated (gap > cell height).
    """
    if not isinstance(structure, Structure):
        raise TypeError(
            f"expected a pymatgen Structure, got {type(structure).__name__}"
        )
    if structure.num_sites == 0:
        raise ValueError("cannot measure vacuum in a structure with no sites")
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    height = period_along_normal(structure.lattice, n)

    projections = structure.cart_coords @ n
    folded = np.sort(np.mod(projections, height))
    gaps = np.diff(folded)
    wrap_gap = folded[0] + height - folded[-1]
    vacuum = float(max(gaps.max(), wrap_gap))

    if vacuum > height * (1.0 + _HEIGHT_SLACK):
        raise AssertionError(
            f"measured vacuum {vacuum:.6f} Å exceeds the cell height "
            f"{height:.6f} Å along the normal — impossible periodic geometry"
        )
    return vacuum


def image_distances(
    structure: Structure, periodic: Sequence[bool]
) -> float:
    """Smallest atom-to-periodic-image distance across non-periodic directions.

    For every lattice vector flagged non-periodic in ``periodic`` (one flag
    per lattice vector ``a1, a2, a3``), atoms are compared against images
    displaced by integer multiples of that vector (and combinations of
    non-periodic vectors), offsets within +-2 cells. Displacements along
    *periodic* directions are ignored: a bulk crystal's self-interaction
    along a truly periodic axis is physical, not spurious.

    This is the spurious-interaction check: a monolayer with 3 Å of vacuum
    reports ~3 Å (its own image is a near neighbour); with 20 Å it reports
    ~20 Å.

    Args:
        structure: pymatgen ``Structure`` (never mutated).
        periodic: three flags, ``[a1_periodic, a2_periodic, a3_periodic]``.

    Returns:
        The smallest distance in Å, or ``math.inf`` when every direction is
        periodic (nothing to check).

    Raises:
        TypeError: ``structure`` is not a pymatgen ``Structure``.
        ValueError: empty structure, or ``periodic`` is not three flags.
    """
    if not isinstance(structure, Structure):
        raise TypeError(
            f"expected a pymatgen Structure, got {type(structure).__name__}"
        )
    if structure.num_sites == 0:
        raise ValueError("cannot measure image distances with no sites")
    flags = [bool(p) for p in periodic]
    if len(flags) != 3:
        raise ValueError(
            f"periodic must hold three flags (a1, a2, a3), got {len(flags)}"
        )
    nonperiodic = [i for i, flag in enumerate(flags) if not flag]
    if not nonperiodic:
        return math.inf

    coords = structure.cart_coords
    tree = cKDTree(coords)
    best = math.inf
    offsets = range(-_IMAGE_OFFSET_RANGE, _IMAGE_OFFSET_RANGE + 1)
    for combo in product(offsets, repeat=len(nonperiodic)):
        if not any(combo):
            continue
        displacement = np.asarray(combo, dtype=float) @ structure.lattice.matrix[
            nonperiodic
        ]
        shifted = coords + displacement
        distances, _ = tree.query(shifted, k=1)
        best = min(best, float(np.min(distances)))
    return best


__all__ = [
    "c_star_normal",
    "image_distances",
    "measure_vacuum",
    "period_along_normal",
]
