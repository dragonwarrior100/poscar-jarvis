"""Deterministic structure builder (AGENTS.md §4, §5, §11 Phase 2).

This package turns a validated :class:`app.intent.Intent` into a pymatgen
:class:`~pymatgen.core.Structure`. It is the "physics library" half of the
one-rule architecture: the LLM only produces the intent JSON, and everything
below is deterministic, seeded, and network-free except the Materials Project
lookup (which is mocked under ``DEV_MOCK=1``).

Layout (task 11c split; the public import path ``app.builder`` is unchanged —
every name this package has ever exported is re-exported here):

* :mod:`app.builder.cell_ops` — cell conversion (conventional / primitive),
  supercell, strain, perturb.
* :mod:`app.builder.slab_ops` — Miller-index slab generation.
* :mod:`app.builder.defect_ops` — substitute, vacancy, interstitial.
* :mod:`app.builder.molecule_ops` — ``box_molecule``.
* :mod:`app.builder.resolve` — ``resolve_source``: Materials Project /
  prototype / molecule / 2D-layer routing and the prototype fallback.
* :mod:`app.builder.facts` — measured facts and intent-vs-measurement warnings.
* :mod:`app.builder.build` — ``apply_operation`` and the ``build``
  orchestration (seed handling, ops in list order, validation).

Purity contract: every operation is a function
``(Structure, OpSpec, rng) -> Structure`` that never mutates its input.
"""

from __future__ import annotations

import logging

from app import geom, mp_client, prototypes, validate  # noqa: F401
from app.builder.cell_ops import (  # noqa: F401
    _CELLS,
    _coerce_cell,
    _convert_cell,
    _apply_supercell,
    _apply_strain,
    _apply_perturb,
)
from app.builder.slab_ops import (  # noqa: F401
    _SLABGEN_PARAMS,
    _GET_SLABS_PARAMS,
    _SLABGEN_HAS_SYMMETRIC,
    _GET_SLABS_HAS_SYMMETRIZE,
    _apply_slab,
)
from app.builder.defect_ops import (  # noqa: F401
    _HAVE_INTERSTITIAL_GENERATOR,
    _have_interstitial_generator,
    _INTERSTITIAL_MIN_DIST_ANG,
    _fraction_to_count,
    _apply_substitute,
    _apply_vacancy,
    _interstitial_candidates,
    _apply_interstitial,
)
from app.builder.molecule_ops import _apply_box_molecule  # noqa: F401
from app.builder.facts import (  # noqa: F401
    _REPORT_VACUUM_ABOVE_ANG,
    _VACUUM_MISMATCH_TOL_ANG,
    _ATOMS_IN_NOTE_RE,
    _LAYERS_IN_NOTE_RE,
    _VACUUM_IN_NOTE_RE,
    _measured_facts,
    _measured_fact_warnings,
)
from app.builder.resolve import (  # noqa: F401
    _2D_KEYS,
    _2D_VACUUM_ANG,
    _LAYER_WORDS,
    _LAYER_COUNT_RE,
    _LAYER_GENERIC_KEYWORDS,
    _LAYER_PHRASES_RE,
    _BULK_OF_2D_NAME,
    _HALOGENS,
    _CSCL_ANIONS,
    _ZINCBLENDE_CATION_GROUPS,
    _ZINCBLENDE_ANION_GROUPS,
    _RADIUS_RATIO_CSCL_MIN,
    _RADIUS_RATIO_ROCKSALT_MIN,
    _PEROVSKITE_TOLERANCE_RANGE,
    _2d_squash,
    _strip_layer_phrases,
    _layer_request,
    _is_metalloid,
    _element_class,
    _more_electropositive,
    _ab_radius_ratio,
    _shannon_radius,
    _fit_ab,
    _fit_ax2,
    _el_symbol,
    _fit_perovskite,
    _fit_spinel,
    _prototype_candidates,
    _prototype_for_formula,
    _bulk_source_for_layer,
    _resolve_layer_request,
    resolve_source,
)
from app.builder.build import (  # noqa: F401
    BuildOutput,
    _SEED_MAX,
    _coerce_intent,
    _coerce_op,
    apply_operation,
    build,
)

log = logging.getLogger(__name__)

__all__ = [
    "BuildOutput",
    "apply_operation",
    "build",
    "resolve_source",
]
