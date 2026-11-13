# Refactor notes (task 11c builder split)

## app/builder/resolve.py — 819 lines (over the 350-line guideline)

`resolve.py` holds all source resolution and the prototype fallback moved
verbatim from `app/builder/_core.py`: the 2D/layer request parsing constants
and helpers (`_2D_KEYS`, `_LAYER_WORDS`, `_LAYER_PHRASES_RE`, `_layer_request`,
...), the stoichiometry prototype-fit helpers (`_fit_ab`, `_fit_ax2`,
`_fit_perovskite`, `_fit_spinel`, `_prototype_candidates`, ...) and
`resolve_source` itself (Materials Project / prototype / molecule / 2D-layer
routing).

It exceeds 350 lines because the whole resolution chain is one cohesive
unit: the fit helpers exist only to feed `resolve_source`'s fallback, and the
layer helpers only to feed its 2D routing. Splitting them further (e.g.
prototype fits into their own module) would separate functions from their
only caller for a line-count win. Accept for now; revisit only if resolution
grows again.

Note: the prescribed header for this move omitted the
`from app.builder.cell_ops import _coerce_cell, _convert_cell` line that
`resolve_source` requires; it was added as part of the move (no logic
changed). The full suite passes: 456 passed with `DEV_MOCK=1`.
