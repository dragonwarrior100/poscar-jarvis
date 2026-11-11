"""Geometry primitives for the structure engine v2 (SPEC_STRUCTURES_V2 §3).

Pure, fully tested measurement code: bonding, vacuum, layers, image
distances. Nothing here mutates a structure, reads an intent, or calls the
network — every number is measured from the structure itself.

Bonding uses two engines: the covalent-radius **cutoff** engine is the
default for every structure, and ``CrystalNN`` is only a *fallback*,
consulted when the cutoff result is suspect (missing covalent radii, no
bonds at all) and the cell is small enough (see
``bonding.CRYSTALNN_MAX_SITES``).

Modules:
    bonding: ``bonded_components`` (periodic bond-graph components with
        dimensionality and layer normals), ``layer_normal``.
    vacuum: ``measure_vacuum`` (largest periodic gap along a normal),
        ``image_distances`` (spurious-interaction check), ``c_star_normal``.
    layers: ``layer_stats`` (layer count, thicknesses, interlayer gaps),
        ``extract_layers`` (cut N layers, rebuild a 2D cell, normal to z).
"""

from app.geom.bonding import (
    CUTOFF_SCALE,
    CRYSTALNN_MAX_SITES,
    Component,
    bonded_components,
    layer_normal,
    normal_from_miller,
)
from app.geom.layers import (
    LayerExtraction,
    LayerInfo,
    LayerStats,
    extract_layers,
    layer_stats,
)
from app.geom.vacuum import (
    c_star_normal,
    image_distances,
    measure_vacuum,
    period_along_normal,
)

__all__ = [
    "CUTOFF_SCALE",
    "CRYSTALNN_MAX_SITES",
    "Component",
    "LayerExtraction",
    "LayerInfo",
    "LayerStats",
    "bonded_components",
    "c_star_normal",
    "extract_layers",
    "image_distances",
    "layer_normal",
    "layer_stats",
    "measure_vacuum",
    "normal_from_miller",
    "period_along_normal",
]
