"""Resolve sources and prototype fallback for the structure builder (task 11c)."""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Optional, Union

from pymatgen.core import Composition, Element, Structure
from pymatgen.core.periodic_table import Species

from app import geom, mp_client, prototypes, registry
from app.builder.cell_ops import _coerce_cell, _convert_cell
from app.intent import Source

log = logging.getLogger(__name__)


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

    if source.kind == "registry":
        structure, mp_id, assumptions = registry.resolve_registry(source, cell)
        # registry builds monolayers with normal along z; cell conversion already
        # attempted inside resolve_registry. Record provenance.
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
