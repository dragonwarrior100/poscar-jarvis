"""Deterministic structure builder (AGENTS.md §4, §5, §11 Phase 2).

This module turns a validated :class:`app.intent.Intent` into a pymatgen
:class:`~pymatgen.core.Structure`. It is the "physics library" half of the
one-rule architecture: the LLM only produces the intent JSON, and everything
below is deterministic, seeded, and network-free except the Materials Project
lookup (which is mocked under ``DEV_MOCK=1``).

Phase 2 scope (this file will be extended later):
* :func:`resolve_source` — prototype / molecule / 2D construction via
  :mod:`app.prototypes`, everything else via :mod:`app.mp_client`, with
  conventional/primitive cell conversion.
* :func:`apply_operation` — ``supercell``, ``slab``, the defect ops
  (``substitute``, ``vacancy``, ``interstitial``, AGENTS.md §5.5) and the
  final trio ``strain`` / ``perturb`` / ``box_molecule`` (AGENTS.md §5.6, 8).
* :func:`build` — orchestration: seed handling, source resolution, operations
  applied **in list order** (AGENTS.md §4).

Purity contract: every operation is a function
``(Structure, OpSpec, rng) -> Structure`` that never mutates its input.

Failure modes
-------------
* A ``clarifying_question`` on the intent raises ``ValueError`` — an ambiguous
  request must be answered, not guessed (AGENTS.md §4).
* A ``formula`` with no Materials Project entry falls back to a prototype
  chosen by stoichiometry (:func:`_prototype_candidates`). When no prototype
  fits — a lone element like "C" (fcc/bcc/hcp/diamond are ambiguous; explicit
  ``kind="prototype"`` still builds), a molecular composition like "H2O", an
  unsupported stoichiometry — the builder raises ``ValueError`` starting with
  ``"clarifying_question: "`` so the caller can ask the user instead of
  guessing; when several prototypes fit equally well (BeS: zincblende or
  wurtzite) the question lists the candidates. ``mp_id`` / ``chemsys``
  sources never get a prototype fallback: Materials Project only.
* A slab orientation with no terminations raises ``ValueError`` naming the
  Miller index.
* Defect ops validate against the *actual* structure: substituting/removing
  more sites of an element than exist raises ``ValueError``, and a vacancy
  ``fraction`` that would round up to every site of a one-site element is
  rejected instead of silently emptying that sublattice.
* ``NotImplementedError`` for any operation outside this module's scope, so a
  half-built op can never silently pass through.
* ``box_molecule`` builds an orthorhombic cell aligned with the Cartesian
  axes (bounding box + padding per axis); an axis with zero molecular extent
  (a linear or planar molecule) gets a cell length of ``2 * padding``.
* Cell conversion errors (bad ``cell`` value) raise ``ValueError``; structures
  from Materials Project keep their ``mp_id``, prototype/molecule/2D builds
  have ``mp_id=None``.
"""

from __future__ import annotations

import copy
import inspect
import logging
import math
import random
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Union

import numpy as np
from pymatgen.core import Composition, Element, Lattice, Structure
from pymatgen.core.periodic_table import Species
from pymatgen.core.surface import SlabGenerator
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

try:  # optional at import time so /healthz stays alive without it
    from pymatgen.analysis.defects.generators import VoronoiInterstitialGenerator

    _HAVE_INTERSTITIAL_GENERATOR = True
except ImportError:  # pragma: no cover - depends on the image contents
    _HAVE_INTERSTITIAL_GENERATOR = False

from app import geom, mp_client, prototypes, validate
from app.intent import (
    BoxMoleculeOp,
    Intent,
    InterstitialOp,
    Operation,
    PerturbOp,
    SlabOp,
    Source,
    StrainOp,
    SubstituteOp,
    SupercellOp,
    VacancyOp,
)

log = logging.getLogger(__name__)

#: Valid cell settings (mirrors the ``Cell`` literal in :mod:`app.intent`).
_CELLS: tuple[str, ...] = ("conventional", "primitive", "as_is")

#: Upper bound for auto-generated seeds (returned so results are reproducible,
#: AGENTS.md §4: "a fixed seed returned in the response").
_SEED_MAX = 2**32

#: Normalised base names of the 2D materials the built-in prototypes can
#: build directly (:func:`prototypes.build_2d`). Used as the *fallback*
#: when a monolayer request's bulk material has no Materials Project entry
#: (AGENTS.md §5.9); every other layered material goes through bulk
#: resolution + :func:`geom.extract_layers` (task 11). Mirrors the key
#: normalisation inside ``build_2d``: lowercase, separators stripped.
_2D_KEYS: frozenset[str] = frozenset(
    {"graphene", "mos2", "hbn", "bn", "hexagonalboronnitride"}
)

#: Default vacuum (Å) along c for extracted layers and for the built-in 2D
#: prototype fallback, surfaced in assumptions (task 11: the measured
#: vacuum must come out at least this large).
_2D_VACUUM_ANG = prototypes.VACUUM_2D_ANG

#: Layer-count words and the number of layers they name (task 11,
#: SPEC_STRUCTURES_V2 §2), matched on the lowercased raw text with
#: optional separators ("mono layer", "bi-layer", "single-layer").
_LAYER_WORDS: tuple[tuple["re.Pattern[str]", int], ...] = (
    (re.compile(r"\bmono\s*-?\s*layers?\b"), 1),
    (re.compile(r"\bsingle\s*-?\s*layers?\b"), 1),
    (re.compile(r"\bbi\s*-?\s*layers?\b"), 2),
    (re.compile(r"\btri\s*-?\s*layers?\b"), 3),
    (re.compile(r"\bquad(?:ruple)?\s*-?\s*layers?\b"), 4),
)

#: "N layers" / "N-layer" ("5 layers", "4-layer"). The leading guard keeps
#: formula digits out of the count: in "Bi2Se3 5 layers" the "5" (after a
#: space) matches while the glued "3" of "Se3" never can.
_LAYER_COUNT_RE = re.compile(r"(?<![\w])(\d+)\s*-?\s*layers?\b")

#: Generic 2D keywords: a "sheet" or "2D material" request means ONE layer.
#: Matched as separator-stripped substrings, exactly like the old
#: AGENTS.md §5.9 routing ("2D h-BN", "single layer sheet", ...).
_LAYER_GENERIC_KEYWORDS: tuple[str, ...] = ("2d", "sheet")

#: Every layer-request phrase, stripped from the source text to recover the
#: BULK material name: layer words and counts, the generic 2D keywords and
#: the preposition "of" ("monolayer of WS2" -> "WS2"). The same digit guard
#: as :data:`_LAYER_COUNT_RE` applies.
_LAYER_PHRASES_RE = re.compile(
    r"(?<![\w])(?:\d+|mono|single|bi|tri|quad(?:ruple)?)\s*-?\s*layers?\b"
    r"|\b2\s*-?\s*d\b"
    r"|\bsheets?\b"
    r"|\bof\b",
    re.IGNORECASE,
)

#: 2D names that are not themselves chemical formulas, mapped to the bulk
#: Materials Project query ``(value, polymorph_hint)`` that yields the
#: layered parent: "graphene" *names* the monolayer, so its bulk is
#: graphite — elemental carbon pinned to the graphite polymorph
#: (spacegroup 194).
_BULK_OF_2D_NAME: dict[str, tuple[str, str]] = {
    "graphene": ("C", "graphite"),
    "graphite": ("C", "graphite"),
}

#: Halogen symbols: AX2 halides get the fluorite prototype (CaF2, SrCl2).
_HALOGENS: frozenset[str] = frozenset({"F", "Cl", "Br", "I"})

#: The CsCl structure is the one 1:1 alkali-halide pair that is *not*
#: rocksalt: only the Cs+ cation is large enough for 8:8 coordination.
_CSCL_ANIONS: frozenset[str] = frozenset({"Cl", "Br", "I"})

#: II-VI / III-V semiconductor cations (ZnS, CdTe, GaP, InSb, ...) pair with
#: group-15/16 anions into the zincblende prototype rather than rocksalt.
_ZINCBLENDE_CATION_GROUPS: frozenset[int] = frozenset({12, 13})
_ZINCBLENDE_ANION_GROUPS: frozenset[int] = frozenset({15, 16})

#: Minimum clearance (Å) between a generated interstitial site and every other
#: atom — mirrors ``VoronoiInterstitialGenerator``'s default ``min_dist``. This
#: also guarantees the validator's 0.7 Å hard minimum (AGENTS.md §7) by
#: construction, as long as this stays above it.
_INTERSTITIAL_MIN_DIST_ANG = 0.9

# --- pymatgen version compat for symmetric slabs --------------------------------------
# Older pymatgen took ``SlabGenerator(..., symmetric=bool)``; the installed
# 2026.x instead exposes ``get_slabs(..., symmetrize=bool)``. Probe both once
# at import so the op works across versions without try/except noise at runtime.
_SLABGEN_PARAMS = frozenset(inspect.signature(SlabGenerator.__init__).parameters)
_GET_SLABS_PARAMS = frozenset(inspect.signature(SlabGenerator.get_slabs).parameters)
_SLABGEN_HAS_SYMMETRIC = "symmetric" in _SLABGEN_PARAMS
_GET_SLABS_HAS_SYMMETRIZE = "symmetrize" in _GET_SLABS_PARAMS


# --------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------


@dataclass
class BuildOutput:
    """Everything one :func:`build` call produced.

    ``assumptions`` start with the intent's own interpretation notes (shown to
    the user, editable in the UI) followed by builder-added notes (which entry
    was picked, which cell setting, ...) and ending with measured facts
    computed from the final structure (formula, atom count, lattice
    parameters; layer count and vacuum for slabs). ``warnings`` come from
    :mod:`app.validate` plus builder-added notes whenever an intent
    assumption contradicts the measured structure.
    """

    structure: Structure
    mp_id: Optional[str] = None
    assumptions: list[str] = field(default_factory=list)
    seed: int = 0
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _coerce_intent(intent: Union[Intent, dict[str, Any]]) -> Intent:
    """Accept a validated ``Intent`` or a raw dict (validated on the spot)."""
    if isinstance(intent, Intent):
        return intent
    if isinstance(intent, dict):
        return Intent.model_validate(intent)
    raise TypeError(
        f"intent must be an Intent model or dict, got {type(intent).__name__}"
    )


def _coerce_op(op: Operation) -> Operation:
    """Accept an operation model; a raw dict is validated through the union."""
    if isinstance(
        op,
        (
            SupercellOp,
            SlabOp,
            SubstituteOp,
            VacancyOp,
            InterstitialOp,
            StrainOp,
            PerturbOp,
            BoxMoleculeOp,
        ),
    ):
        return op
    if isinstance(op, dict):
        from pydantic import TypeAdapter

        return TypeAdapter(Operation).validate_python(op)
    raise TypeError(f"unsupported operation {op!r}")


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


def _2d_squash(text: str) -> str:
    """Lowercase ``text`` with every separator removed (spaces, ``_``, ``-``)."""
    return "".join(text.lower().split()).replace("_", "").replace("-", "")


def _strip_layer_phrases(text: str) -> str:
    """``text`` with every layer-request phrase removed, case preserved.

    ``"monolayer of WS2"`` -> ``"WS2"``, ``"4-layer MoS2"`` -> ``"MoS2"``,
    ``"2D h-BN"`` -> ``"h-BN"``. The result is the *bulk* material name the
    layer request sits on top of.
    """
    return _LAYER_PHRASES_RE.sub(" ", text).strip()


def _layer_request(source: Source) -> Optional[tuple[int, str]]:
    """Parse a 2D layer request from a formula source (task 11, SPEC §2).

    Returns ``(n_layers, bulk_name)`` — the number of consecutive layers
    asked for and the bulk material name under the layer words — or
    ``None`` when the source is not a layer request. Both ``value`` and
    ``polymorph_hint`` are searched (``"WS2"`` + hint ``"monolayer"`` is a
    monolayer request); the bulk name always comes from ``value`` alone.

    Recognised, separator-insensitively:

    * ``"monolayer"`` / ``"single layer"`` (1), ``"bilayer"`` (2),
      ``"trilayer"`` (3), ``"quadlayer"`` (4);
    * ``"N layers"`` / ``"N-layer"`` (N) — formula digits glued to an
      element symbol (``"Bi2Se3 layers"``) are deliberately *not* a count;
    * the generic 2D keywords ``"2D"`` / ``"sheet"`` (one layer);
    * the name ``"graphene"`` — which *means* the monolayer, so the
      request is one layer of its bulk, graphite.

    A bare formula (``"WS2"``) is never a layer request: without the word
    it names the bulk crystal and stays on the Materials Project path
    (SPEC §0: "monolayer of WS2" once returned the 6-atom 2H bulk cell —
    exactly what this gate prevents).
    """
    if source.kind != "formula":
        return None
    bulk_name = _strip_layer_phrases(source.value)
    if not bulk_name:
        # The value was only layer words ("a monolayer") — no material.
        return None
    texts = [source.value]
    if source.polymorph_hint:
        texts.append(source.polymorph_hint)
    joined = " ".join(texts).lower()
    match = _LAYER_COUNT_RE.search(joined)
    if match:
        return int(match.group(1)), bulk_name
    for word_re, count in _LAYER_WORDS:
        if word_re.search(joined):
            return count, bulk_name
    squashed = _2d_squash(joined)
    if any(keyword in squashed for keyword in _LAYER_GENERIC_KEYWORDS):
        return 1, bulk_name
    if _2d_squash(source.value) == "graphene":
        return 1, bulk_name
    return None


# --- prototype fit for formulas with no Materials Project entry (AGENTS.md §5.7) ---------


def _is_metalloid(symbol: str) -> bool:
    """True when ``symbol`` is a metalloid (B, Si, Ge, As, Sb, Te, Po).

    Metalloids drive the *covalent* prototype choice: a metalloid bonded to a
    nonmetal (SiC, BN) or to a metal (GaAs, where the metalloid is the anion)
    means a zincblende-type bond, not an ionic rocksalt one. Classification
    comes from pymatgen's element table; garbage input (already rejected by
    :class:`pymatgen.core.Composition` upstream) is simply "not a metalloid".
    """
    try:
        return Element(symbol).is_metalloid
    except Exception:  # noqa: BLE001 - classification must never crash routing
        return False


def _element_class(symbol: str) -> str:
    """``"metal"``, ``"metalloid"`` or ``"nonmetal"`` — drives prototype fit."""
    if _is_metalloid(symbol):
        return "metalloid"
    try:
        if Element(symbol).is_metal:
            return "metal"
    except Exception:  # noqa: BLE001 - classification must never crash routing
        pass
    return "nonmetal"


def _more_electropositive(a: str, b: str) -> tuple[str, str]:
    """``(a, b)`` reordered cation-first: lower Pauling electronegativity
    first, ties broken alphabetically so the result is deterministic."""
    def key(symbol: str) -> tuple[float, str]:
        en = Element(symbol).X
        return (float(en) if en is not None else float("inf"), symbol)

    return (a, b) if key(a) <= key(b) else (b, a)


#: Radius-ratio rule bounds (Pauling): 8-coordination (the CsCl structure)
#: requires ``r_cation / r_anion >= 0.732``; 6-coordination (rocksalt)
#: requires ``>= 0.414``. Below 0.414 only 4-coordination fits, where the
#: zincblende and wurtzite polytypes compete — genuinely ambiguous, so no
#: prototype is guessed there.
_RADIUS_RATIO_CSCL_MIN = 0.732
_RADIUS_RATIO_ROCKSALT_MIN = 0.414

#: Goldschmidt tolerance-factor window for a cubic ABX3 perovskite.
_PEROVSKITE_TOLERANCE_RANGE = (0.75, 1.05)


def _ab_radius_ratio(cation: str, anion: str) -> Optional[float]:
    """``r(cation) / r(anion)`` from pymatgen's tabulated ionic radii.

    The cation charge mirrors the anion's most negative tabulated state
    (Cl- -> +1, O2- -> +2) so the pair is charge-consistent for a 1:1
    stoichiometry. ``None`` means the radii are not tabulated and no
    radius-ratio filter can be applied — callers must then fall back to
    their default rather than vetoing on missing data.
    """
    anion_states = {
        charge: radius
        for charge, radius in Element(anion).ionic_radii.items()
        if charge < 0
    }
    if not anion_states:
        return None
    anion_charge = min(anion_states)  # most negative = the typical anion state
    r_anion = float(anion_states[anion_charge])
    r_cation = Element(cation).ionic_radii.get(abs(anion_charge))
    if r_cation is None or r_anion <= 0:
        return None
    return float(r_cation) / r_anion


def _shannon_radius(symbol: str, charge: int, coordination: str) -> Optional[float]:
    """Shannon ionic radius (Å) for a species at a coordination site.

    ``coordination`` is the Shannon roman numeral ("XII" for the perovskite
    A site, "VI" for the B site and the anion). ``None`` when pymatgen has
    no Shannon entry — missing data must veto nothing and crash nothing.
    """
    try:
        return float(Species(symbol, charge).get_shannon_radius(cn=coordination))
    except Exception:  # noqa: BLE001 - missing radius data must not crash routing
        return None


def _fit_ab(a: str, b: str) -> list[tuple[str, dict[str, str]]]:
    """Plausible 1:1 prototypes (zero, one or several — the caller decides).

    Ionic-vs-covalent character first, coordination plausibility second:

    * two nonmetals — none: CO, HCl are molecules, not prototypes;
    * a metalloid is involved (GaAs, SiGe) — the covalent zincblende bond;
    * two true metals — the CsCl structure, the canonical intermetallic
      guess (ionic radii are not meaningful here, so no radius-ratio
      filter is applied);
    * a metalloid-nonmetal bond (SiC, BN, GeTe) or a group-12/13 cation
      meeting a group-15/16 anion (ZnS, CdSe, GaP) — zincblende;
    * an ionic metal-nonmetal pair — rocksalt (CN6) is the default. The
      CsCl structure (CN8) is plausible only for the canonical Cs-Cl/Br/I
      halides *and* when the radius ratio reaches 0.732; a ratio below
      0.414 admits only 4-coordination, where zincblende and wurtzite are
      equally plausible — two candidates, so the caller asks instead of
      guessing.
    """
    class_a, class_b = _element_class(a), _element_class(b)
    if class_a == "nonmetal" and class_b == "nonmetal":
        # Molecular pair (CO, HCl): an isolated molecule, not a prototype.
        return []
    if class_a != "nonmetal" and class_b != "nonmetal":
        cation, anion = _more_electropositive(a, b)
        # Metalloid involved -> covalent intermetallic (GaAs, SiGe);
        # two true metals -> the CsCl structure is the canonical guess.
        if _is_metalloid(a) or _is_metalloid(b):
            return [("zincblende", {"A": cation, "B": anion})]
        return [("cscl", {"A": cation, "B": anion})]
    metal_like = a if class_a != "nonmetal" else b
    nonmetal = b if metal_like == a else a
    if _is_metalloid(metal_like):
        # Metalloid - nonmetal bonds are covalent: SiC, BN, GeTe.
        return [("zincblende", {"A": metal_like, "B": nonmetal})]
    if (
        Element(metal_like).group in _ZINCBLENDE_CATION_GROUPS
        and Element(nonmetal).group in _ZINCBLENDE_ANION_GROUPS
    ):
        # II-VI / III-V semiconductors: ZnS, CdSe, GaP, InSb, AlAs.
        return [("zincblende", {"A": metal_like, "B": nonmetal})]
    ratio = _ab_radius_ratio(metal_like, nonmetal)
    if (
        metal_like == "Cs"
        and nonmetal in _CSCL_ANIONS
        and ratio is not None
        and ratio >= _RADIUS_RATIO_CSCL_MIN
    ):
        # The textbook exception among the alkali halides — and only when
        # the radius ratio actually admits 8-coordination.
        return [("cscl", {"A": metal_like, "B": nonmetal})]
    if ratio is not None and ratio < _RADIUS_RATIO_ROCKSALT_MIN:
        # Only 4-coordination fits; both CN4 polytypes are plausible, which
        # makes the choice ambiguous (two candidates -> the caller asks).
        return [
            ("zincblende", {"A": metal_like, "B": nonmetal}),
            ("wurtzite", {"A": metal_like, "B": nonmetal}),
        ]
    # Ionic default: alkali halides, alkaline-earth chalcogenides,
    # transition-metal monoxides/carbides/nitrides.
    return [("rocksalt", {"A": metal_like, "B": nonmetal})]


def _fit_ax2(cation: str, anion: str) -> list[tuple[str, dict[str, str]]]:
    """Plausible 1:2 prototypes (zero or one — the caller decides).

    * a nonmetal in the cation slot (H2O: O holds the ``1``) is a molecular
      composition, not a prototype;
    * oxides -> ``rutile`` (TiO2, SnO2);
    * halides -> ``fluorite`` (CaF2, SrCl2);
    * everything else (layered AX2 dichalcogenides like TiS2) has no Phase 1
      prototype, so no fit.
    """
    if _element_class(cation) == "nonmetal":
        # H2O (cation slot holds O) and other molecular compositions.
        return []
    if anion == "O":
        return [("rutile", {"A": cation, "X": anion})]
    if anion in _HALOGENS:
        return [("fluorite", {"A": cation, "X": anion})]
    # Layered AX2 dichalcogenides (TiS2 & friends) have no Phase 1 prototype.
    return []


def _el_symbol(el: Any) -> str:
    """Element symbol from an ``oxi_state_guesses`` key (Element or Species)."""
    return getattr(el, "symbol", str(el))


def _fit_perovskite(
    cations: list[str], x: str
) -> list[tuple[str, dict[str, str]]]:
    """Plausible ABX3 perovskite fits (zero or one — the caller decides).

    Two hard gates, both of which must pass on *data* rather than on a guess:

    * the composition must admit a charge-neutral oxidation-state assignment
      (:meth:`pymatgen.core.Composition.oxi_state_guesses`) — a composition
      with no solution cannot form a perovskite;
    * that assignment must yield a Goldschmidt tolerance factor
      ``t = (rA + rX) / (sqrt(2) * (rB + rX))`` inside
      ``_PEROVSKITE_TOLERANCE_RANGE`` (0.75 .. 1.05), using Shannon radii at
      the physical coordinations: A site XII, B site and anion VI. A
      tolerance outside the window means the cubic cell does not close
      geometrically — the builder asks instead of producing a distorted
      structure and calling it cubic.

    Missing Shannon or oxidation-state data also vetoes the fit: without the
    numbers the tolerance cannot be checked, and an unchecked guess is
    exactly what this gating exists to prevent. Every charge-neutral guess
    is tried; the first one inside the window wins.
    """
    if x not in ("O", "F"):
        return []
    if any(_element_class(c) == "nonmetal" for c in cations):
        return []
    a_site, b_site = _more_electropositive(*cations)
    try:
        guesses = Composition(f"{a_site}{b_site}{x}3").oxi_state_guesses()
    except Exception:  # noqa: BLE001 - guessing must never crash routing
        return []
    for guess in guesses:
        charges = {_el_symbol(el): int(val) for el, val in guess.items()}
        if a_site not in charges or b_site not in charges or x not in charges:
            continue
        r_a = _shannon_radius(a_site, charges[a_site], "XII")
        r_b = _shannon_radius(b_site, charges[b_site], "VI")
        r_x = _shannon_radius(x, charges[x], "VI")
        if r_a is None or r_b is None or r_x is None or (r_b + r_x) <= 0:
            continue
        tolerance = (r_a + r_x) / (math.sqrt(2.0) * (r_b + r_x))
        log.debug(
            "perovskite Goldschmidt check %s%s3: t=%.3f (rA=%.2f, rB=%.2f, "
            "rX=%.2f Å)",
            a_site,
            b_site,
            tolerance,
            r_a or 0.0,
            r_b or 0.0,
            r_x or 0.0,
        )
        if _PEROVSKITE_TOLERANCE_RANGE[0] <= tolerance <= _PEROVSKITE_TOLERANCE_RANGE[1]:
            return [("perovskite", {"A": a_site, "B": b_site, "X": x})]
    return []


def _fit_spinel(a: str, b: str, x: str) -> list[tuple[str, dict[str, str]]]:
    """Plausible AB2X4 fits (zero or one — the caller decides).

    Spinel only fits oxides with both role slots held by metals (MgAl2O4);
    anything else is no fit.
    """
    if x != "O":
        return []
    if _element_class(a) == "nonmetal" or _element_class(b) == "nonmetal":
        return []
    return [("spinel", {"A": a, "B": b, "X": x})]


def _prototype_candidates(
    formula: str,
) -> list[tuple[str, dict[str, str]]]:
    """Plausible ``(prototype name, role -> element)`` fits for a formula.

    Called only after Materials Project had no entry for ``formula``
    (AGENTS.md §5.7). Returns every fitting prototype, deduplicated by name
    (first occurrence wins), so the caller can distinguish "no fit" (empty
    list) from "several equally plausible fits" (longer list) and ask a
    clarifying question for the latter. The match is stoichiometry plus
    element character — never a guess at coordinates:

    * single element — no candidates. A bare element never auto-selects a
      prototype (fcc/bcc/hcp/diamond are ambiguous: C is graphite or
      diamond, Fe is fcc or bcc), so the formula fallback returns no
      candidate and the builder asks; explicit ``kind="prototype"`` requests
      still build (AGENTS.md §4: ask, don't guess);
    * AB (1:1) — ``zincblende`` when a metalloid or a group-12/13 cation
      meets a group-15/16 anion (GaAs, ZnS, SiC), ``cscl`` for two metals or
      the canonical Cs-Cl/Br/I halides, ``rocksalt`` otherwise (NaCl, MgO,
      FeO); two nonmetals never fit (that is a molecule); a radius ratio
      below the rocksalt floor admits only 4-coordination, where
      ``zincblende`` and ``wurtzite`` are both listed (BeS: two candidates,
      the caller asks);
    * AX2 (1:2) — ``rutile`` for oxides (TiO2, SnO2), ``fluorite`` for
      halides (CaF2, SrCl2);
    * ABX3 — ``perovskite`` with the more electropositive cation on the A
      site (SrTiO3; KMgF3 also fits, X may be F);
    * AB2X4 — ``spinel`` when X is oxygen (MgAl2O4).

    Each returned role mapping is directly usable as
    ``Source.elements_for_prototype``; the lattice constant is left unset so
    :func:`app.prototypes.build_prototype` estimates it from tabulated radii
    (surfaced as an assumption by :func:`resolve_source`).
    """
    try:
        reduced = Composition(formula).reduced_composition
    except Exception:  # noqa: BLE001 - an unparsable formula simply does not fit
        return []
    amounts = {el.symbol: float(amt) for el, amt in reduced.items()}
    if len(amounts) < 2:
        return []  # single element: ambiguous, see docstring
    base = min(amounts.values())
    ratios: dict[str, int] = {}
    for symbol, amount in amounts.items():
        ratio = amount / base
        if abs(ratio - round(ratio)) > 1e-3:
            return []  # non-integer stoichiometry fits no prototype
        ratios[symbol] = int(round(ratio))
    ratio_multiset = sorted(ratios.values())

    if len(ratios) == 2 and ratio_multiset == [1, 1]:
        candidates = _fit_ab(*sorted(ratios))
        return [
            c
            for i, c in enumerate(candidates)
            if c[0] not in {x[0] for x in candidates[:i]}
        ]
    if len(ratios) == 2 and ratio_multiset == [1, 2]:
        cation = next(s for s, r in ratios.items() if r == 1)
        anion = next(s for s, r in ratios.items() if r == 2)
        candidates = _fit_ax2(cation, anion)
        return [
            c
            for i, c in enumerate(candidates)
            if c[0] not in {x[0] for x in candidates[:i]}
        ]
    if len(ratios) == 3 and ratio_multiset == [1, 1, 3]:
        x = next(s for s, r in ratios.items() if r == 3)
        cations = sorted(s for s, r in ratios.items() if r == 1)
        candidates = _fit_perovskite(cations, x)
        return [
            c
            for i, c in enumerate(candidates)
            if c[0] not in {x[0] for x in candidates[:i]}
        ]
    if len(ratios) == 3 and ratio_multiset == [1, 2, 4]:
        a = next(s for s, r in ratios.items() if r == 1)
        b = next(s for s, r in ratios.items() if r == 2)
        x = next(s for s, r in ratios.items() if r == 4)
        candidates = _fit_spinel(a, b, x)
        return [
            c
            for i, c in enumerate(candidates)
            if c[0] not in {x[0] for x in candidates[:i]}
        ]
    return []


def _prototype_for_formula(
    formula: str,
) -> Optional[tuple[str, dict[str, str]]]:
    """The single unambiguous prototype fit for a formula, or ``None``.

    Thin wrapper over :func:`_prototype_candidates`: ``None`` when no
    prototype fits *or* several fit equally well (the caller must ask),
    the one candidate otherwise. The formula fallback in
    :func:`resolve_source` uses :func:`_prototype_candidates` directly so it
    can list the ambiguous options in its clarifying question.
    """
    candidates = _prototype_candidates(formula)
    return candidates[0] if len(candidates) == 1 else None


# --- 2D layer requests: bulk first, then geom.extract_layers (task 11) ------------------


def _bulk_source_for_layer(source: Source, bulk_name: str) -> Source:
    """The BULK ``Source`` to resolve before extracting layers.

    ``"graphene"`` / ``"graphite"`` are names, not formulas: both map to
    elemental carbon pinned to the graphite polymorph (spacegroup 194), so
    the Materials Project query returns the layered parent. Any other bulk
    name keeps the user's formula; the polymorph hint survives with the
    layer words stripped (``"2H-MoS2 monolayer"`` -> ``"2H-MoS2"``), and a
    hint that strips to nothing cannot ask for hint-matching, so the
    selection falls back to ``ground_state``.
    """
    key = _2d_squash(bulk_name)
    if key in _BULK_OF_2D_NAME:
        value, hint = _BULK_OF_2D_NAME[key]
        return Source(kind="formula", value=value, polymorph_hint=hint)
    hint = (
        _strip_layer_phrases(source.polymorph_hint) if source.polymorph_hint else ""
    )
    return Source(
        kind="formula",
        value=bulk_name,
        polymorph_hint=hint or None,
        selection=source.selection if hint else "ground_state",
    )


def _resolve_layer_request(
    source: Source, n_layers: int, bulk_name: str, cell: str
) -> tuple[Structure, Optional[str], list[str]]:
    """Resolve a monolayer / bilayer / N-layer request (task 11, SPEC §2).

    1. Resolve the **bulk** material first via Materials Project (the
       requested cell setting applies to the *bulk* — a conventional cell
       keeps every stacking layer visible). No prototype guess is made
       for the bulk: the wrong bulk means the wrong layer.
    2. Cut ``n_layers`` consecutive layers with :func:`geom.extract_layers`
       (layer normal rotated onto z, ``c`` = stack thickness + vacuum,
       vacuum :data:`_2D_VACUUM_ANG` along c). A source that is *already*
       a single 2D layer is not re-cut: the extraction only resets the
       vacuum, and the assumption says so.
    3. A structure with no bonded 2D component (a 3D bulk) has no layer to
       extract: raise a ``ValueError`` starting with ``"clarifying_question:"``
       that suggests a slab — the Miller-index cut is the right tool for
       3D materials.
    4. When Materials Project has no bulk entry, the built-in 2D prototypes
       (:data:`_2D_KEYS` — graphene, MoS2, hBN) build the *monolayer*
       fallback; every other material raises a clarifying question.

    Every reported fact (layer count, thickness, vacuum, in-plane lattice)
    is measured by :mod:`app.geom` from the final structure — never copied
    from the intent (SPEC §1: the intent is never a source of facts).
    """
    assumptions: list[str] = []
    bulk_source = _bulk_source_for_layer(source, bulk_name)
    try:
        bulk, mp_id = mp_client.get_structure(bulk_source, cell)
    except ValueError as exc:
        key = _2d_squash(bulk_name)
        if n_layers == 1 and key in _2D_KEYS:
            structure = prototypes.build_2d(key)
            assumptions.append(
                f"Materials Project had no bulk entry for {source.value!r}; "
                f"built the {key} monolayer from the built-in 2D prototype "
                f"with at least {_2D_VACUUM_ANG:g} Å vacuum along c"
            )
            if cell != "as_is":
                assumptions.append(
                    f"kept the monolayer cell as-is; the requested {cell!r} "
                    "cell conversion was skipped to preserve the vacuum "
                    "along c"
                )
            return structure, None, assumptions
        raise ValueError(
            "clarifying_question: Materials Project has no bulk entry for "
            f"{bulk_name!r} to extract {n_layers} layer(s) from; which bulk "
            "material did you mean (a formula, an mp-id, or a polymorph "
            "name)?"
        ) from exc

    components = geom.bonded_components(bulk)
    if not any(c.dimensionality == 2 for c in components):
        raise ValueError(
            "clarifying_question: "
            f"{bulk.composition.reduced_formula} is not a layered material "
            "(its bond graph is 3D), so no layer can be extracted. Would a "
            "surface slab — a Miller-index cut with a chosen thickness and "
            "vacuum — work instead? If so, which orientation?"
        )
    if mp_id:
        assumptions.append(
            f"bulk structure from Materials Project entry {mp_id}"
        )
    already_single_layer = (
        n_layers == 1
        and all(c.dimensionality == 2 for c in components)
        and geom.layer_stats(bulk).n_layers == 1
    )
    try:
        extraction = geom.extract_layers(bulk, n=n_layers, vacuum=_2D_VACUUM_ANG)
    except ValueError as exc:
        raise ValueError(
            f"clarifying_question: cannot extract {n_layers} layer(s) from "
            f"{bulk_name!r}: {exc}"
        ) from exc
    if already_single_layer:
        assumptions.append(
            "the source is already a single 2D layer; only the vacuum along "
            f"c was set (measured {extraction.vacuum_A:.2f} Å)"
        )
    else:
        assumptions.append(
            f"extracted {n_layers} layer(s) of "
            f"{bulk.composition.reduced_formula} from the bulk cell "
            f"(measured {extraction.n_layers} layer(s) in the final cell)"
        )
    assumptions.append(
        f"Measured layer stack: {extraction.n_layers} layer(s), "
        f"{extraction.nsites} atoms, thickness {extraction.thickness_A:.2f} Å, "
        f"{extraction.vacuum_A:.2f} Å vacuum along c, "
        f"a={extraction.a_A:.3f} Å, b={extraction.b_A:.3f} Å, "
        f"gamma={extraction.gamma_deg:.2f}°"
    )
    if cell != "as_is":
        assumptions.append(
            f"kept the extracted layer cell as-is; the requested {cell!r} "
            "cell conversion was skipped to preserve the vacuum along c"
        )
    return extraction.structure, mp_id, assumptions


# --------------------------------------------------------------------------------------
# Source resolution
# --------------------------------------------------------------------------------------


def resolve_source(
    source: Union[Source, dict[str, Any]], cell: str
) -> tuple[Structure, Optional[str], list[str]]:
    """Resolve a validated ``Source`` into ``(structure, mp_id, assumptions)``.

    Routing (AGENTS.md §5), in decision order:

    * ``prototype`` -> :func:`prototypes.build_prototype`, then cell conversion
      via :func:`_convert_cell` (the prototype builders return conventional
      cells, so ``primitive`` is the only conversion that changes anything).
      **Materials Project is never consulted for a prototype source**, even
      when its elements form a formula MP knows — the user asked for the
      prototype.
    * ``molecule`` -> :func:`prototypes.build_molecule` (already boxed in
      vacuum with the default padding; the intent contract forces
      ``cell='as_is'`` for molecules, and no conversion is attempted). The
      padding assumption is *not* added here — :func:`build` records the
      effective padding once the final box (default or last
      ``box_molecule`` op) is known.
    * formula with a 2D layer request ("monolayer of WS2", "bilayer",
      "N-layer", "graphene") -> :func:`_resolve_layer_request`: resolve the
      BULK source first, then cut the layers with
      :func:`geom.extract_layers` (task 11) — normal along z, vacuum along
      c, measured facts from :mod:`app.geom`. A 3D (non-layered) bulk
      raises a clarifying question suggesting a slab; a Materials Project
      miss falls back to the built-in 2D prototypes (graphene, MoS2, hBN)
      for monolayers. Cell conversion of the extracted layer is
      deliberately skipped: reorienting the cell could move the vacuum off
      the c axis, so the skip is recorded as an assumption.
    * ``formula`` -> :func:`mp_client.get_structure` **first**. On success the
      MP structure is used and prototypes are never touched. If MP raises
      ``ValueError`` (no entry), the formula falls back to a prototype chosen
      by stoichiometry (:func:`_prototype_candidates`), built with an
      estimated lattice and two loud assumptions. Multiple equally plausible
      fits (BeS: zincblende *and* wurtzite) and no fit at all both raise
      ``ValueError`` starting with ``"clarifying_question: "`` — the
      multiple-fit case lists the candidate prototypes. The fallback is
      skipped when the source pins a ``polymorph_hint``/``spacegroup`` with
      ``selection='lowest_ehull_matching_hint'`` — a prototype guess would
      silently ignore the requested polymorph, so a clarifying question is
      raised instead (AGENTS.md §4: ask, don't guess).
    * ``mp_id`` / ``chemsys`` -> Materials Project only; failures propagate
      (no prototype fallback — the caller asked for MP data explicitly).
    """
    if isinstance(source, dict):
        source = Source.model_validate(source)
    elif not isinstance(source, Source):
        raise TypeError(
            f"source must be a Source model or dict, got {type(source).__name__}"
        )
    cell = _coerce_cell(cell)
    assumptions: list[str] = []
    mp_id: Optional[str] = None

    if source.kind == "prototype":
        structure = prototypes.build_prototype(source)
        roles = ", ".join(f"{r}={el}" for r, el in sorted(source.elements_for_prototype.items()))
        assumptions.append(
            f"built the {source.value} prototype from elements {roles} "
            f"(no Materials Project lookup)"
        )
        if source.lattice_constant_ang is None:
            # The constant came from ASE reference data / tabulated radii
            # (prototypes._resolve_lattice), not from a relaxation or an
            # experimental entry: say so.
            assumptions.append(
                "Lattice constant estimated from tabulated radii; "
                "structure is unrelaxed."
            )
        structure = _convert_cell(structure, cell)
        if cell != "as_is":
            assumptions.append(f"converted the prototype to its {cell} cell")
        return structure, mp_id, assumptions

    if source.kind == "molecule":
        # Boxed with the default padding for now; a ``box_molecule`` op (if
        # any) re-boxes with the requested padding, and :func:`build` records
        # the *effective* padding assumption once the final box is known.
        structure = prototypes.build_molecule(source.value)
        return structure, mp_id, assumptions

    layer_request = _layer_request(source)
    if layer_request is not None:
        n_layers, bulk_name = layer_request
        return _resolve_layer_request(source, n_layers, bulk_name, cell)

    if source.kind == "formula":
        try:
            structure, mp_id = mp_client.get_structure(source, cell)
        except ValueError as exc:
            # Materials Project had no entry (or nothing matching an explicit
            # polymorph pin). A prototype guess must not silently ignore a
            # pinned polymorph, so only hint-free sources get the fallback.
            if source.polymorph_hint is not None or source.spacegroup is not None:
                hint = source.polymorph_hint or source.spacegroup
                # Best-effort: include candidates from mp_client.search_materials
                candidates = []
                try:
                    candidates = mp_client.search_materials(source.value)
                except Exception:
                    pass
                candidates_text = ''
                if candidates:
                    candidates_text = (
                        f" candidates: {', '.join(c['mp_id'] for c in candidates[:3])}"
                    )
                raise ValueError(
                    f"clarifying_question: Materials Project has no entry "
                    f"matching {hint!r} for {source.value!r}{candidates_text}; "
                    "which structure did you mean (an mp-id, another polymorph, "
                    "or a prototype)?"
                ) from exc
            candidates = _prototype_candidates(source.value)
            if not candidates:
                raise ValueError(
                    f"clarifying_question: no Materials Project entry and no "
                    f"prototype fit for {source.value}; which structure did "
                    "you mean (a polymorph name, a prototype such as "
                    "'rocksalt', an mp-id, or a molecule)?"
                ) from exc
            if len(candidates) > 1:
                names = ", ".join(dict.fromkeys(c[0] for c in candidates))
                raise ValueError(
                    f"clarifying_question: no Materials Project entry and "
                    f"multiple prototype fits for {source.value}; candidate "
                    f"prototypes: {names} — which one did you mean?"
                ) from exc
            name, role_map = candidates[0]
            log.info(
                "Materials Project had no entry for %r; falling back to the "
                "%s prototype (%s)",
                source.value,
                name,
                role_map,
            )
            proto_source = Source(
                kind="prototype",
                value=name,
                elements_for_prototype=role_map,
                lattice_constant_ang=source.lattice_constant_ang,
            )
            structure = prototypes.build_prototype(proto_source)
            mp_id = None
            assumptions.append(
                f"Materials Project had no entry for {source.value}; "
                f"fell back to the {name} prototype."
            )
            if source.lattice_constant_ang is None:
                # The constant came from tabulated radii
                # (prototypes._resolve_lattice), not from a relaxation or an
                # experimental entry: say so.
                assumptions.append(
                    "Lattice constant estimated from tabulated radii; "
                    "structure is unrelaxed."
                )
            structure = _convert_cell(structure, cell)
            if cell != "as_is":
                assumptions.append(
                    f"converted the prototype to its {cell} cell"
                )
            return structure, mp_id, assumptions
        assumptions.append(
            f"structure from Materials Project entry {mp_id}"
            + (f" ({source.polymorph_hint} polymorph)" if source.polymorph_hint else "")
        )
        return structure, mp_id, assumptions

    # mp_id / chemsys: Materials Project only — never a prototype guess.
    structure, mp_id = mp_client.get_structure(source, cell)
    assumptions.append(
        f"structure from Materials Project entry {mp_id}"
        + (f" ({source.polymorph_hint} polymorph)" if source.polymorph_hint else "")
    )
    return structure, mp_id, assumptions


# --------------------------------------------------------------------------------------
# Operations
# --------------------------------------------------------------------------------------


def _apply_supercell(structure: Structure, op: SupercellOp) -> Structure:
    """Apply a supercell scaling (3-vector of repeats or full 3x3 matrix).

    ``Structure.make_supercell`` accepts both shapes directly; the intent
    validator guarantees integers and a positive determinant. The input is
    copied so the operation stays pure.
    """
    result = structure.copy()
    result.make_supercell(op.scaling)
    log.info(
        "supercell %s: %d -> %d sites",
        op.scaling,
        structure.num_sites,
        result.num_sites,
    )
    return result


def _apply_slab(structure: Structure, op: SlabOp) -> Structure:
    """Cut a slab for the given Miller index with ``center_slab=True``.

    ``min_slab_size`` / ``min_vacuum_size`` are in Å. ``symmetric=True`` asks
    pymatgen for a mirror-symmetric slab: passed to the ``SlabGenerator``
    constructor on older pymatgen, or to ``get_slabs(symmetrize=True)`` on the
    installed 2026.x (probed at import). ``lll_reduce=True`` plus
    ``allow_smaller_than_ouc=True`` shrink the in-plane cell to the smallest
    repeat unit the orientation admits (the slab keeps its site count but a
    shorter, more orthogonal basis; the surface normal stays along c). The
    first termination is used; an orientation with no terminations raises
    ``ValueError``.
    """
    miller = tuple(int(i) for i in op.miller)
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


# --- defect operations (AGENTS.md §5.5) ------------------------------------------------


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
    if not _HAVE_INTERSTITIAL_GENERATOR:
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


# --- strain / perturb / box_molecule (AGENTS.md §5.6, §5.8) -----------------------------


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


def apply_operation(
    structure: Structure, op: Union[Operation, dict[str, Any]], rng: random.Random
) -> Structure:
    """Apply one operation, returning a new ``Structure`` (input untouched).

    ``rng`` is the seeded generator shared by the whole build so random ops
    (which site gets a vacancy, which site is doped, which void gets the
    interstitial, how far each atom is perturbed) stay reproducible;
    supercell, slab, strain and box_molecule are deterministic and do not
    draw from it.
    """
    op = _coerce_op(op)
    if not isinstance(structure, Structure):
        raise TypeError(
            f"structure must be a pymatgen Structure, got {type(structure).__name__}"
        )
    if isinstance(op, SupercellOp):
        return _apply_supercell(structure, op)
    if isinstance(op, SlabOp):
        return _apply_slab(structure, op)
    if isinstance(op, SubstituteOp):
        return _apply_substitute(structure, op, rng)
    if isinstance(op, VacancyOp):
        return _apply_vacancy(structure, op, rng)
    if isinstance(op, InterstitialOp):
        return _apply_interstitial(structure, op, rng)
    if isinstance(op, StrainOp):
        return _apply_strain(structure, op)
    if isinstance(op, PerturbOp):
        return _apply_perturb(structure, op, rng)
    if isinstance(op, BoxMoleculeOp):
        return _apply_box_molecule(structure, op)
    raise NotImplementedError(f"op '{op.op}' is not implemented")


# --------------------------------------------------------------------------------------
# Measured facts (Task 3): numbers reported to the user come from the FINAL
# structure, never from the LLM intent. If the intent disagrees with the
# measurement, the measurement wins and a warning is added.
# --------------------------------------------------------------------------------------

#: Vacuum along c above which the measured-facts note reports the slab
#: geometry (layer count + vacuum) even without an explicit slab op — 2D
#: monolayers and boxed molecules also carry vacuum along c.
_REPORT_VACUUM_ABOVE_ANG = 5.0

#: Tolerance (Å) between a vacuum value stated in an intent assumption and
#: the measured vacuum before the mismatch becomes a warning.
_VACUUM_MISMATCH_TOL_ANG = 0.5

#: A number immediately followed by "atom(s)" / "site(s)" in an assumption.
_ATOMS_IN_NOTE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:atoms?|sites?)\b")

#: A number immediately followed by "layer(s)" in an assumption.
_LAYERS_IN_NOTE_RE = re.compile(r"(\d+)\s*layers?\b")

#: A number immediately followed by an angstrom unit (Å / å / angstrom(s) /
#: bare capital A) in an assumption.
_VACUUM_IN_NOTE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:Å|å|[Aa]ngstroms?|A\b)")


def _measured_facts(
    structure: Structure, *, is_slab: bool
) -> tuple[list[str], dict[str, float]]:
    """Measured geometry of the final structure.

    Returns ``(assumption notes, measured numbers)``. The notes are appended
    to the build's resolved assumptions; the numbers feed
    :func:`_measured_fact_warnings` so intent claims that contradict the
    measurement can be flagged. Everything is computed from ``structure``
    itself — the LLM intent is never the source of a reported number.

    ``is_slab`` is true when a slab op was applied; slab geometry (layer
    count, vacuum along c) is additionally reported when the measured vacuum
    exceeds :data:`_REPORT_VACUUM_ABOVE_ANG` even without a slab op (2D
    monolayers, boxed molecules).
    """
    a, b, c = structure.lattice.abc
    alpha, beta, gamma = structure.lattice.angles
    formula = structure.composition.reduced_formula
    n = structure.num_sites
    notes = [
        (
            f"Measured final structure: {formula}, {n} atoms; "
            f"lattice a={a:.3f} b={b:.3f} c={c:.3f} Å, "
            f"alpha={alpha:.2f} beta={beta:.2f} gamma={gamma:.2f}°."
        )
    ]
    measured: dict[str, float] = {"nsites": float(n)}
    # Slab vacuum along c* (the surface normal for every slab this app cuts),
    # wrap-around included — the same measurement validate.py uses.
    vacuum = geom.measure_vacuum(structure, geom.c_star_normal(structure.lattice))
    if is_slab or vacuum > _REPORT_VACUUM_ABOVE_ANG:
        # 2D bonded components, never a clustering of atom heights: a slab
        # is one connected sheet even though its atoms span many planes.
        layers = geom.layer_stats(structure).n_layers
        notes.append(
            f"Measured slab: {layers} connected sheet, {vacuum:.2f} Å vacuum along c."
        )
        measured["layers"] = float(layers)
        measured["vacuum"] = vacuum
    return notes, measured


def _measured_fact_warnings(
    intent_assumptions: list[str],
    *,
    is_slab: bool,
    measured: dict[str, float],
) -> list[str]:
    """Warnings for intent assumptions that contradict the measured structure.

    Only the intent's own assumptions are scanned (the builder's resolved
    notes state measurements, not claims). Patterns checked:

    * a number before "atoms"/"sites" that differs from the measured count;
    * when a slab was applied: a number before "layers" that differs from the
      measured layer count, and a number before an angstrom unit that differs
      from the measured vacuum by more than 0.5 Å.

    Ordinary prose assumptions without such number patterns produce nothing.
    """
    nsites = int(measured["nsites"])
    warnings: list[str] = []
    for note in intent_assumptions:
        match = _ATOMS_IN_NOTE_RE.search(note)
        if match and float(match.group(1)) != float(nsites):
            warnings.append(
                f"Intent assumption stated {match.group(1)} atoms but measured "
                f"structure has {nsites} atoms; using measured value."
            )
        if is_slab and "layers" in measured:
            match = _LAYERS_IN_NOTE_RE.search(note)
            if match and int(match.group(1)) != int(measured["layers"]):
                warnings.append(
                    f"Intent assumption stated {match.group(1)} layers but "
                    f"measured structure has {int(measured['layers'])} layers; "
                    "using measured value."
                )
            match = _VACUUM_IN_NOTE_RE.search(note)
            if (
                match
                and "vacuum" in measured
                and abs(float(match.group(1)) - measured["vacuum"])
                > _VACUUM_MISMATCH_TOL_ANG
            ):
                warnings.append(
                    f"Intent assumption stated {match.group(1)} Å vacuum but "
                    f"measured structure has {measured['vacuum']:.2f} Å; "
                    "using measured value."
                )
    return warnings


# --------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------


def build(
    intent: Union[Intent, dict[str, Any]],
    seed: Optional[int] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> BuildOutput:
    """Build a structure from a validated intent.

    * ``seed`` — ``None`` draws a fresh seed (returned in :attr:`BuildOutput.seed`
      so the caller can reproduce the build); an explicit seed makes every
      random choice downstream reproducible (AGENTS.md §4).
    * ``progress`` — optional ``callback(stage_name)`` for coarse build
      progress (Task 7 streaming). Called with
      ``"querying_materials_project"`` just before source resolution,
      ``"building_lattice"`` right after it, ``"applying_operations"`` before
      the operation list runs and ``"validating"`` before final validation.
      The callback must never raise; when ``None`` (the default) behaviour is
      identical.
    * Operations run **in list order**.
    * ``assumptions`` are the intent's own notes followed by the builder's
      resolution notes. For molecule sources the boxing assumption reports
      the *effective* padding: the last ``box_molecule`` op's
      ``padding_ang`` if one is present, otherwise the default
      ``prototypes.MOLECULE_PADDING_ANG``. The list ends with **measured
      facts** (formula, atom count, lattice parameters, and — for slabs or
      any structure with > 5 Å vacuum along c — layer count and vacuum)
      computed from the final structure, never copied from the intent.
      Intent assumptions whose stated atom counts, layer counts or vacuum
      contradict the measurement add a warning; the measured value wins.
    * An intent carrying a ``clarifying_question`` is rejected: the question
      must be answered before anything is built (AGENTS.md §4).
    """
    intent = _coerce_intent(intent)
    if intent.clarifying_question is not None:
        raise ValueError(
            "intent carries a clarifying_question; answer it before building"
        )
    if seed is None:
        seed = random.randrange(_SEED_MAX)
    if not 0 <= seed < _SEED_MAX:
        raise ValueError(f"seed must be in 0..{_SEED_MAX - 1}, got {seed}")
    rng = random.Random(seed)

    if progress is not None:
        progress("querying_materials_project")
    structure, mp_id, resolved = resolve_source(intent.source, intent.cell)
    if progress is not None:
        progress("building_lattice")
    if progress is not None:
        progress("applying_operations")
    for op in intent.operations:
        structure = apply_operation(structure, op, rng)

    if intent.source.kind == "molecule":
        # The molecule arrives boxed with the default padding; the final box
        # is set by the last ``box_molecule`` op, if any. Record the
        # effective padding instead of guessing it at resolution time.
        box_ops = [op for op in intent.operations if isinstance(op, BoxMoleculeOp)]
        padding = (
            box_ops[-1].padding_ang if box_ops else prototypes.MOLECULE_PADDING_ANG
        )
        resolved.append(f"Boxed molecule with {padding:g} Å vacuum padding.")

    # Track slab vacuum for final validation
    slab_vacuum_ang = None
    has_slab_op = False
    for op in intent.operations:
        if isinstance(op, SlabOp):
            has_slab_op = True
            slab_vacuum_ang = op.vacuum_ang

    # Validate the final structure with slab_vacuum_ang if any slab op was applied
    if progress is not None:
        progress("validating")
    warnings = validate.validate_structure(structure, slab_vacuum_ang=slab_vacuum_ang)

    # Measured facts (Task 3): computed from the FINAL structure so reported
    # numbers are never the LLM's guesses. Disagreements with the intent's
    # own assumptions become warnings; the measured value wins.
    measured_notes, measured = _measured_facts(structure, is_slab=has_slab_op)
    resolved.extend(measured_notes)
    warnings.extend(
        _measured_fact_warnings(
            intent.assumptions,
            is_slab=has_slab_op,
            measured=measured,
        )
    )

    assumptions = list(intent.assumptions) + resolved
    log.info(
        "build finished: %s, %d sites, %d ops, seed=%d, mp_id=%s",
        structure.composition.reduced_formula,
        structure.num_sites,
        len(intent.operations),
        seed,
        mp_id,
    )
    return BuildOutput(
        structure=structure,
        mp_id=mp_id,
        assumptions=assumptions,
        seed=seed,
        warnings=warnings,
    )


__all__ = [
    "BuildOutput",
    "apply_operation",
    "build",
    "resolve_source",
]
