"""Miller-index slab generation.

Moved verbatim from ``app.builder`` (task 11c pure refactor): the pymatgen
version-compat probes for ``SlabGenerator`` (symmetric vs symmetrize) and
the ``slab`` operation. The operation is a pure function
``(Structure, OpSpec, rng) -> Structure`` that never mutates its input.
"""

from __future__ import annotations

import inspect
import logging
from typing import Any

from pymatgen.core import Structure
from pymatgen.core.surface import SlabGenerator

from app.builder.terminations import select_slab, termination_request
from app.intent import SlabOp

log = logging.getLogger(__name__)


# --- pymatgen version compat for symmetric slabs --------------------------------------
# Older pymatgen took ``SlabGenerator(..., symmetric=bool)``; the installed
# 2026.x instead exposes ``get_slabs(..., symmetrize=bool)``. Probe both once
# at import so the op works across versions without try/except noise at runtime.
_SLABGEN_PARAMS = frozenset(inspect.signature(SlabGenerator.__init__).parameters)


_GET_SLABS_PARAMS = frozenset(inspect.signature(SlabGenerator.get_slabs).parameters)


_SLABGEN_HAS_SYMMETRIC = "symmetric" in _SLABGEN_PARAMS


_GET_SLABS_HAS_SYMMETRIZE = "symmetrize" in _GET_SLABS_PARAMS


def _apply_slab(structure: Structure, op: SlabOp) -> Structure:
    """Cut a slab for the given Miller index with ``center_slab=True``.

    ``min_slab_size`` / ``min_vacuum_size`` are in Å. ``symmetric=True`` asks
    pymatgen for a mirror-symmetric slab: passed to the ``SlabGenerator``
    constructor on older pymatgen, or to ``get_slabs(symmetrize=True)`` on the
    installed 2026.x (probed at import). ``lll_reduce=True`` plus
    ``allow_smaller_than_ouc=True`` shrink the in-plane cell to the smallest
    repeat unit the orientation admits (the slab keeps its site count but a
    shorter, more orthogonal basis; the surface normal stays along c). The
    first termination is used for automatic cleavage. Explicit terminations
    preserve the original surface basis and whole oriented repeats.
    """
    miller = tuple(int(i) for i in op.miller)
    request = termination_request(op.termination_hint)
    if request:
        # LLL can interchange the surface axes. Preserve the chosen plane and
        # center by geometric bounds so heavy atoms cannot wrap the opposite face.
        generator = SlabGenerator(
            structure.copy(),
            miller,
            min_slab_size=op.min_thickness_ang,
            min_vacuum_size=op.vacuum_ang,
            center_slab=False,
            primitive=False,
            lll_reduce=False,
        )
        slab = select_slab(generator, request, symmetric=op.symmetric)
        z = slab.frac_coords[:, 2]
        slab.translate_sites(
            list(range(len(slab))),
            [0, 0, (1 - z.min() - z.max()) / 2],
            frac_coords=True,
            to_unit_cell=False,
        )
        return slab
    generator_kwargs: dict[str, Any] = {
        "min_slab_size": op.min_thickness_ang,
        "min_vacuum_size": op.vacuum_ang,
        "center_slab": True,
    }
    if _SLABGEN_HAS_SYMMETRIC:
        generator_kwargs["symmetric"] = op.symmetric
    # Reduce the in-plane cell so slabs stay as small as the orientation
    # allows: LLL-orthogonalize the slab basis and let the primitive
    # reduction go below the oriented-unit-cell footprint (both probed at
    # import for pymatgen version compatibility).
    if "lll_reduce" in _SLABGEN_PARAMS:
        generator_kwargs["lll_reduce"] = True
    if "allow_smaller_than_ouc" in _SLABGEN_PARAMS:
        generator_kwargs["allow_smaller_than_ouc"] = True
    generator = SlabGenerator(structure, miller, **generator_kwargs)

    get_slabs_kwargs: dict[str, Any] = {}
    if not _SLABGEN_HAS_SYMMETRIC and _GET_SLABS_HAS_SYMMETRIZE:
        get_slabs_kwargs["symmetrize"] = op.symmetric
    slabs = generator.get_slabs(**get_slabs_kwargs)

    if not slabs:
        raise ValueError(
            f"no {miller} slab terminations found for this structure "
            f"(min thickness {op.min_thickness_ang:g} Å, "
            f"vacuum {op.vacuum_ang:g} Å)"
        )
    slab = slabs[0]
    log.info(
        "slab %s: %d terminations, using the first: %d sites, c=%.3f Å",
        miller,
        len(slabs),
        slab.num_sites,
        slab.lattice.c,
    )
    return slab
