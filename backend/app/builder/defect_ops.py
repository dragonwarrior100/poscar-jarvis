"""Defect operations: substitutional doping, vacancies, interstitials.

Moved verbatim from ``app.builder`` (task 11c pure refactor). Every operation
is a pure function ``(Structure, OpSpec, rng) -> Structure`` that never
mutates its input; random picks come from the build seed via the shared
``rng``.
"""

from __future__ import annotations

import logging
import random

from pymatgen.core import Structure

from app.intent import InterstitialOp, SubstituteOp, VacancyOp

try:  # optional at import time so /healthz stays alive without it
    from pymatgen.analysis.defects.generators import VoronoiInterstitialGenerator

    _HAVE_INTERSTITIAL_GENERATOR = True
except ImportError:  # pragma: no cover - depends on the image contents
    _HAVE_INTERSTITIAL_GENERATOR = False

log = logging.getLogger(__name__)


#: Minimum clearance (Å) between a generated interstitial site and every other
#: atom — mirrors ``VoronoiInterstitialGenerator``'s default ``min_dist``. This
#: also guarantees the validator's 0.7 Å hard minimum (AGENTS.md §7) by
#: construction, as long as this stays above it.
_INTERSTITIAL_MIN_DIST_ANG = 0.9


def _have_interstitial_generator() -> bool:
    """``_HAVE_INTERSTITIAL_GENERATOR`` read through the package at call time.

    The tests monkeypatch ``app.builder._HAVE_INTERSTITIAL_GENERATOR``
    (the package re-exports the flag); a plain module-global read inside
    ``_apply_interstitial`` would ignore that patch once this module is
    re-exported rather than the implementation home. The value is identical
    outside tests.
    """
    from app import builder  # late import: no cycle at module load

    return bool(builder._HAVE_INTERSTITIAL_GENERATOR)


def _fraction_to_count(fraction: float, pool: int, max_count: int) -> int:
    """Number of sites a ``fraction`` of a ``pool``-site element means.

    ``round(fraction * pool)`` (Python banker's rounding), clamped to at least
    1 and then capped at ``max_count`` — in that order, so a caller passing
    ``max_count == 0`` (a vacancy on a one-site element) gets ``0`` back and
    can reject it. Callers pass ``max_count`` so a vacancy can never round up
    to removing *every* site of an element; the intent schema already rejects
    ``fraction == 1.0``, this guards the rounded value.
    """
    return min(max(int(round(fraction * pool)), 1), max_count)


def _apply_substitute(
    structure: Structure, op: SubstituteOp, rng: random.Random
) -> Structure:
    """Replace ``count``/``fraction`` of the ``from_el`` sites with ``to_el``.

    Sites are chosen with ``rng.sample`` (seeded by :func:`build`, AGENTS.md
    §4) so the same seed always dopes the same sites. Doping more sites than
    exist raises ``ValueError``.
    """
    from_indices = list(structure.indices_from_symbol(op.from_el))
    if not from_indices:
        raise ValueError(
            f"cannot substitute {op.from_el} -> {op.to_el}: "
            f"no {op.from_el} sites present"
        )
    if op.count is not None:
        n = op.count
        if n > len(from_indices):
            raise ValueError(
                f"cannot substitute {n} {op.from_el} sites: "
                f"only {len(from_indices)} present"
            )
    else:
        n = _fraction_to_count(op.fraction, len(from_indices), len(from_indices))

    chosen = rng.sample(from_indices, n)
    result = structure.copy()
    for idx in chosen:
        result.replace(idx, op.to_el)
    log.info(
        "substitute %s -> %s: %d of %d sites",
        op.from_el,
        op.to_el,
        n,
        len(from_indices),
    )
    return result


def _apply_vacancy(
    structure: Structure, op: VacancyOp, rng: random.Random
) -> Structure:
    """Remove ``count``/``fraction`` of the ``element`` sites.

    A ``fraction`` is clamped so at least one ``element`` site survives even
    when ``round(fraction * count)`` equals ``count``; removing *every* site of
    an element requires the explicit ``count``. Indices are removed in
    descending order so earlier removals cannot shift later indices.
    """
    el_indices = list(structure.indices_from_symbol(op.element))
    if not el_indices:
        raise ValueError(
            f"cannot create {op.element} vacancies: no {op.element} sites present"
        )
    if op.count is not None:
        n = op.count
        if n > len(el_indices):
            raise ValueError(
                f"cannot remove {n} {op.element} atoms: "
                f"only {len(el_indices)} present"
            )
    else:
        n = _fraction_to_count(op.fraction, len(el_indices), len(el_indices) - 1)
        if n == 0:  # only reachable when len(el_indices) == 1
            raise ValueError(
                f"vacancy fraction {op.fraction:g} would remove the only "
                f"{op.element} site; use count=1 if emptying the sublattice "
                "is intended"
            )

    chosen = rng.sample(el_indices, n)
    result = structure.copy()
    result.remove_sites(sorted(chosen, reverse=True))
    log.info(
        "vacancy %s: removed %d of %d sites",
        op.element,
        n,
        len(el_indices),
    )
    return result


def _interstitial_candidates(
    structure: Structure, element: str
) -> list[tuple[float, float, float]]:
    """Voronoi interstitial sites for ``element``, in a stable order.

    Uses ``VoronoiInterstitialGenerator`` (pymatgen-analysis-defects):
    clustered Voronoi nodes at least ``_INTERSTITIAL_MIN_DIST_ANG`` from every
    atom. The fast path takes the generator's raw candidate sites, which do
    not depend on the inserted species; the public ``get_defects`` route is
    kept as a fallback because the generator's ``Interstitial`` construction
    both decorates the bulk structure it is handed with guessed oxidation
    states *in place* (``add_oxidation_state_by_guess`` — hence the throwaway
    copy) and becomes combinatorially slow once a third element is present.
    Either way only fractional coordinates survive. The list is sorted by
    fractional coordinates so the candidate order does not depend on
    generator internals, keeping ``rng`` picks reproducible.
    """
    generator = VoronoiInterstitialGenerator(min_dist=_INTERSTITIAL_MIN_DIST_ANG)
    probe = getattr(generator, "_get_candidate_sites", None)
    if callable(probe):
        coords = [
            tuple(float(c) for c in fpos)
            for fpos, _multiplicity, _equivalent in probe(structure.copy())
        ]
    else:  # pragma: no cover - only if the private API disappears
        defects = generator.get_defects(structure.copy(), [element])
        coords = [
            tuple(float(c) for c in defect.site.frac_coords) for defect in defects
        ]
    return sorted(coords)


def _apply_interstitial(
    structure: Structure, op: InterstitialOp, rng: random.Random
) -> Structure:
    """Insert ``count``/``fraction`` ``element`` atoms at Voronoi void sites.

    Each insertion regenerates the candidate voids **on the updated
    structure** (AGENTS.md §5.5): the just-inserted atom joins the Voronoi
    framework, so the next candidate is always at least
    ``_INTERSTITIAL_MIN_DIST_ANG`` from every atom, including previous
    insertions. The pick among candidates comes from the shared seeded
    ``rng``.
    """
    if not _have_interstitial_generator():
        raise RuntimeError(
            "interstitial requires the 'pymatgen-analysis-defects' package "
            "(pymatgen.analysis.defects.generators.VoronoiInterstitialGenerator); "
            "add it to backend/pyproject.toml dependencies and rebuild the image"
        )
    if op.count is not None:
        n = op.count
    else:
        n = _fraction_to_count(op.fraction, structure.num_sites, structure.num_sites)

    result = structure.copy()
    for inserted in range(n):
        candidates = _interstitial_candidates(result, op.element)
        if not candidates:
            raise ValueError(
                f"no interstitial site with at least "
                f"{_INTERSTITIAL_MIN_DIST_ANG:g} Å clearance found for "
                f"{op.element} (inserted {inserted} of {n})"
            )
        frac_coords = candidates[rng.randrange(len(candidates))]
        result.insert(
            len(result), op.element, frac_coords, coords_are_cartesian=False
        )
    log.info(
        "interstitial %s: inserted %d atoms (%d -> %d sites)",
        op.element,
        n,
        structure.num_sites,
        result.num_sites,
    )
    return result
