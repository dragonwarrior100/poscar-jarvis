"""Layer statistics measured from bonding (SPEC_STRUCTURES_V2 section 3).

:func:`layer_stats` finds the 2D bonded components of a structure and
measures, for each, its thickness *unwrapped through the periodic axis*
(the complement of the largest internal gap along the layer normal), plus
the interlayer gaps between consecutive layers — plane to plane and nearest
atom to atom. Every number is measured from the final structure; nothing is
copied from an intent or a template.

Failure modes
-------------
* ``TypeError`` for anything that is not a pymatgen ``Structure``.
* A structure with no 2D components (bulk crystal, isolated molecule)
  returns ``n_layers == 0`` with empty layers/gaps and ``normal is None`` —
  it is a measurement result, not an error.
* All 2D components are measured against the *first* component's normal.
  Components that are parallel (stacked layers, twisted bilayers) are exact;
  a hypothetical structure holding two non-parallel 2D components would
  report bands projected onto the first normal, which is meaningless for
  the second — nothing in tasks 10..22 builds such a cell.
* Plane-to-plane gaps are clamped at 0: two laterally side-by-side layers
  (not stacked) overlap in projection, and a negative "gap" would be
  nonsense rather than a measurement.
* Layer thickness of a flat single-plane layer (graphene) is exactly 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from pymatgen.core import Structure

from app.geom.bonding import bonded_components
from app.geom.vacuum import period_along_normal


@dataclass(frozen=True)
class LayerInfo:
    """One measured 2D layer.

    Attributes:
        site_ids: member site indices in the input structure.
        thickness_A: layer thickness in Å, unwrapped through the periodic
            axis (the complement of the largest internal gap along the
            normal). Flat single-plane layers measure 0.
    """

    site_ids: tuple[int, ...]
    thickness_A: float


@dataclass(frozen=True)
class LayerStats:
    """Measured layer geometry of a structure.

    Attributes:
        n_layers: number of 2D bonded components (0 for bulk/molecules).
        normal: unit Cartesian layer normal, or ``None`` when ``n_layers``
            is 0. Need NOT be along c (black phosphorus stacks along b).
        cell_height_A: cell height along the normal (the projection period),
            or ``None`` when ``n_layers`` is 0.
        layers: measured layers ordered along the normal.
        gaps_plane_A: plane-to-plane gaps (Å) between consecutive layers in
            cyclic order (including the wrap-around pair); empty when
            ``n_layers < 2``.
        gaps_atom_A: nearest atom-to-atom distances (Å) for the same
            consecutive pairs, minimum-image; empty when ``n_layers < 2``.
    """

    n_layers: int
    normal: Optional[tuple[float, float, float]]
    cell_height_A: Optional[float]
    layers: tuple[LayerInfo, ...]
    gaps_plane_A: tuple[float, ...]
    gaps_atom_A: tuple[float, ...]


def layer_stats(structure: Structure) -> LayerStats:
    """Measure the 2D layers of ``structure`` (never mutated).

    Layers are the 2D connected components of the periodic bond graph —
    never a clustering of atom heights. Thickness is unwrapped along the
    periodic projection axis, so a layer split across the cell boundary
    still measures its true thickness.

    Raises:
        TypeError: ``structure`` is not a pymatgen ``Structure``.
        ValueError: propagated from :func:`period_along_normal` if the
            layer normal has no rational period (cannot happen for a
            measured component normal, which is lattice-rational by
            construction).
    """
    if not isinstance(structure, Structure):
        raise TypeError(
            f"expected a pymatgen Structure, got {type(structure).__name__}"
        )
    two_d = [
        c
        for c in bonded_components(structure)
        if c.dimensionality == 2
    ]
    if not two_d:
        return LayerStats(0, None, None, (), (), ())

    normal = np.asarray(two_d[0].normal, dtype=float)
    normal /= np.linalg.norm(normal)
    height = period_along_normal(structure.lattice, normal)

    # Per-layer bands along the normal: [start, end] in unwrapped axis
    # coordinates. Unwrapping uses the layer's own largest internal gap,
    # which is exactly "unwrapped through the bond graph" for a connected
    # layer: the band is the complement of that gap.
    bands: list[tuple[float, float, tuple[int, ...], float]] = []
    for component in two_d:
        site_ids = tuple(int(i) for i in component.site_ids)
        projections = structure.cart_coords[list(site_ids)] @ normal
        folded = np.sort(np.mod(projections, height))
        if folded.size == 1:
            start = end = float(folded[0])
        else:
            interior = np.diff(folded)
            wrap_gap = folded[0] + height - folded[-1]
            k = int(np.argmax(np.append(interior, wrap_gap)))
            if k < folded.size - 1:
                start = float(folded[k + 1])
                end = float(folded[k]) + height
            else:  # largest gap is the wrap-around: band spans [q0, q_last]
                start = float(folded[0])
                end = float(folded[-1])
        bands.append((start, end, site_ids, end - start))

    # Order layers along the normal (stable, deterministic).
    order = sorted(range(len(bands)), key=lambda i: (bands[i][0], bands[i][1]))
    bands = [bands[i] for i in order]

    layers = tuple(
        LayerInfo(site_ids=site_ids, thickness_A=thickness)
        for _start, _end, site_ids, thickness in bands
    )

    gaps_plane: list[float] = []
    gaps_atom: list[float] = []
    if len(bands) >= 2:
        frac = structure.frac_coords
        for i in range(len(bands)):
            j = (i + 1) % len(bands)
            next_start = bands[j][0] + (height if j == 0 else 0.0)
            gaps_plane.append(max(next_start - bands[i][1], 0.0))
            # Minimum-image nearest atom-atom distance: exact for interlayer
            # separations (well inside one cell) and wrap-aware.
            distances = structure.lattice.get_all_distances(
                frac[list(bands[i][2])], frac[list(bands[j][2])]
            )
            gaps_atom.append(float(distances.min()))

    return LayerStats(
        n_layers=len(layers),
        normal=(float(normal[0]), float(normal[1]), float(normal[2])),
        cell_height_A=height,
        layers=layers,
        gaps_plane_A=tuple(gaps_plane),
        gaps_atom_A=tuple(gaps_atom),
    )


__all__ = [
    "LayerInfo",
    "LayerStats",
    "layer_stats",
]
