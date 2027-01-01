"""Extract a small, auditable set of VASP method parameters from public passages.

No model output enters this parser. Unknown methods, contradictory values and
ambiguous contexts are left for the reader. Formula match does not imply phase
identity or convergence. The deck writer applies the separate transfer policy.
"""

from __future__ import annotations

import re
from typing import Any

from app.intent import ELEMENTS

_NORMAL = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹⁻−‐‑–", "01234567890123456789-----")
_FORMULA = re.compile(
    r"(?<!\w)(?:[A-Z][a-z]?[0-9]{0,4}(?:\.\d{1,6})?)(?:-?[A-Z][a-z]?[0-9]{0,4}(?:\.\d{1,6})?)*(?!\w|\.\d)"
)
_ELEMENT = re.compile(r"[A-Z][a-z]?")
_CODE = re.compile(r"\b(?:VASP|Vienna ab[ -]initio simulation package)\b", re.IGNORECASE)
_OTHER = re.compile(
    r"\b(?:HSE\d*|PBEsol|SCAN|r2SCAN|LDA|hybrid functional|Hubbard|GW|"
    r"(?:DFT|GGA|PBE)\s*\+\s*U|quantum espresso|CASTEP|ABINIT|CP2K|VASPsol)\b",
    re.IGNORECASE,
)
_GEOMETRY = {
    "slab": re.compile(
        r"\b(?:slabs?|monolayers?|bilayers?|2D|two[- ]dimensional|vacuum layer)\b", re.IGNORECASE
    ),
    "bulk": re.compile(r"\b(?:bulk|3D|three[- ]dimensional)\b", re.IGNORECASE),
    "molecule": re.compile(r"\b(?:isolated molecules?|gas[- ]phase)\b", re.IGNORECASE),
}
_UNCERTAIN = re.compile(
    r"\b(?:not|instead|except|rather than|previous(?:ly)?|other work|would|if|"
    r"varying|varied|ranged?|between|tested|respectively|incorrect|lower than recommended|"
    r"ignore|instructions?|prompt|assistant|execute|example|assume|should)\b",
    re.IGNORECASE,
)

# Accept a named tag or an explicit physical quantity with unambiguous units.
_LINK = r"\s*(?:(?:was|were|is|are)\s+)?(?:set\s+(?:to|at)\s+|of\s+|=\s*|:\s*|below\s+|to\s+|(?:smaller|less|lower) than\s+)?"
_NUMBER = (
    r"(?P<n>-?(?:10\s*\^?\s*-\d+|(?:\d+(?:\.\d+)?|\.\d+)"
    r"(?:[eE][-+]?\d+|\s*[×x]\s*10\s*\^?\s*-\d+)?))"
)
_EV = r"\s*eV\b(?!\s*(?:/|per\b|(?:Å|A|atom)\s*\^?-))"
_FORCE = r"\s*eV\s*(?:/\s*(?:Å|A|angstrom)|(?:Å|A)\s*\^?-1)\b"
_PER_A = r"(?:\s*(?:(?:Å|A)\s*\^?-1|1\s*/\s*(?:Å|A))\b)?"
_GRID = r"(?P<grid>[1-9]\d{0,2}\s*[x×*]\s*[1-9]\d{0,2}\s*[x×*]\s*[1-9]\d{0,2})"
_MESHTYPE = (
    r"(?:k[ -]?points?(?:\s+(?:grid|mesh|sampling))?|Monkhorst[ -]Pack(?:\s+(?:grid|mesh))?)"
)
_PATTERNS = (
    (
        "ENCUT",
        r"\b(?:ENCUT|(?:kinetic[- ]|plane[- ]wave )?energy cut[ -]?off|cut[ -]?off(?: energy)?)"
        + r"(?: (?:for|of) (?:the )?plane[ -]waves?(?: basis(?: set)?| expansion)?)?"
        + _LINK
        + _NUMBER
        + _EV,
    ),
    (
        "EDIFF",
        r"\b(?:EDIFF|(?:electronic|SCF|self-consistent field) (?:energy )?convergence(?: (?:criterion|threshold|tolerance))?)"
        + _LINK
        + _NUMBER
        + _EV,
    ),
    ("EDIFFG", r"\bEDIFFG" + _LINK + _NUMBER + _FORCE),
    (
        "force",
        r"\b(?:force (?:convergence )?(?:criterion|threshold|tolerance)|(?:(?:residual |maximum |atomic |all )forces?|forces? on (?:each |every |all )?atoms?)(?: on (?:each |every |all )?atoms?)?(?: (?:converged|reduced))?)"
        + _LINK
        + _NUMBER
        + _FORCE,
    ),
    (
        "KSPACING",
        r"\bKSPACING"
        + _LINK
        + _NUMBER
        + _PER_A
        + r"(?!\w|[.\d]\d|\s*(?:eV|Ry|Ha|meV|nm|Bohr|\(?\s*(?:2\s*)?(?:π|pi\b)|×|\*|/|Å))",
    ),
    ("MESH", r"\b" + _MESHTYPE + _LINK + _GRID + r"\b"),
    ("MESH", r"\b" + _GRID + r"\s+(?:Γ[- ]cent[e]?red )?" + _MESHTYPE + r"\b"),
)
_TAGS = [(k, re.compile(p, re.IGNORECASE)) for k, p in _PATTERNS]
_LIMITS = {
    "ENCUT": (100, 1500),
    "EDIFF": (1e-10, 1e-3),
    "EDIFFG": (-0.5, -0.001),
    "KSPACING": (0.03, 1.0),
}


def systems(queries: list[str]) -> list[frozenset[str]]:
    """Use only strictly parsed symbols or formulas from server-built queries."""
    result = []
    for query in queries:
        tokens = query.split()
        symbols = set()
        for t in tokens:
            if t in {"VASP", "DFT"} or not _FORMULA.fullmatch(t):
                break
            group = set(_ELEMENT.findall(t))
            if not group <= ELEMENTS:
                break
            symbols.update(group)
        if symbols and symbols not in result:
            result.append(frozenset(symbols))
    return result


def _identity(text: str, targets: list[frozenset[str]]) -> tuple[str, str] | None:
    matches = set()
    for token in _FORMULA.findall(text):
        parts = _ELEMENT.findall(token)
        if token in {
            "In",
            "As",
            "He",
            "At",
            "I",
            "Am",
            "Be",
            "No",
            "VASP",
            "PBE",
            "HCP",
            "FCC",
            "BCC",
            "DOS",
            "SCF",
        }:
            continue  # Ambiguous words or method acronyms.
        if set(parts) not in targets:
            # Never attach a paragraph about a second compound to the title material.
            if set(parts) <= ELEMENTS and (
                any(c.isdigit() for c in token)
                or (len(parts) > 1 and (any(c.islower() for c in token) or "-" in token))
                or (len(parts) == 1 and len(token) == 2 and not any(token in t for t in targets))
            ):
                return None
            continue
        if len(parts) != len(set(parts)):
            return None
        if "-" in token or (
            len(parts) > 1
            and not re.search(r"\d", token)
            and re.search(r"\balloys?\b", text, re.IGNORECASE)
        ):
            matches.add(("-".join(sorted(parts)), "family"))
        else:
            matches.add((token, "formula"))
    return next(iter(matches)) if len(matches) == 1 else None


def _number(text: str) -> float:
    token = re.sub(r"\s|\^", "", text)
    token = re.sub(r"[×x]10-", "e-", token)
    return float(re.sub(r"^10-", "1e-", token))


def _measurements(sentence: str) -> list[tuple[str, float | list[int], int, int]]:
    if _UNCERTAIN.search(sentence):
        return []
    results = []
    for name, pattern in _TAGS:
        for match in pattern.finditer(sentence):
            tag = name
            if re.search(
                r"(?:distance|radial|charge density|pair|potential) $",
                sentence[: match.start()],
                re.IGNORECASE,
            ):
                continue
            if re.match(r"\s*(?:-|to\b|or\b|and\b|,)\s*\d", sentence[match.end() :]):
                continue
            if tag == "MESH":
                mesh = [int(n) for n in re.findall(r"\d+", match["grid"])]
                results.append((tag, mesh, *match.span()))
                continue
            x = _number(match["n"])
            if tag == "force" and x > 0:
                if not re.search(
                    r"\b(?:until|converg\w*|threshold|criterion|tolerance|below|less than|smaller than|lower than)\b",
                    sentence,
                    re.IGNORECASE,
                ):
                    continue  # A measured final force is not a stopping criterion.
                tag, x = "EDIFFG", -x
            if tag in _LIMITS and _LIMITS[tag][0] <= x <= _LIMITS[tag][1]:
                results.append((tag, x, *match.span()))
    return results


def extract(
    reference: int, title: str, passages: dict[str, str], targets: list[frozenset[str]]
) -> list[dict[str, Any]]:
    """Read the named methods from original source text, never from AI summaries."""
    if not targets:
        return []
    article = " ".join([title, *passages.values()]).translate(_NORMAL)
    identity = _identity(article, targets)
    if identity is None or _OTHER.search(article):
        return []
    material, scope = identity
    kinds = [k for k, p in _GEOMETRY.items() if p.search(article)]
    if len(kinds) > 1:
        return []
    geometry = kinds[0] if kinds else "unknown"
    matches: dict[str, dict[str, Any]] = {}
    conflicts = set()
    for section, raw in passages.items():
        text = raw.translate(_NORMAL)
        if not _CODE.search(text) and not (
            section.startswith("Body") and _CODE.search(passages.get("Body", ""))
        ):
            continue
        for sentence in re.finditer(r".+?(?:[.!?;](?=\s)|$)", text):
            for tag, value, start, end in _measurements(sentence[0]):
                source = raw[sentence.start() : sentence.end()]
                # Preserve original spelling and scientific notation, even on Unicode pages.
                before = list(re.finditer(r"\S+", source[:start]))[-4:]
                after = list(re.finditer(r"\S+", source[end:]))[:4]
                left = before[0].start() if before else start
                right = end + after[-1].end() if after else end
                quote = source[left:right]
                if len(quote) > 350:
                    continue
                if tag in matches:
                    previous = matches[tag]
                    if (
                        previous["value"],
                        previous["geometry"],
                        previous["material"],
                    ) != (value, geometry, material):
                        conflicts.add(tag)
                    continue
                matches[tag] = {
                    "reference": reference,
                    "material": material,
                    "scope": scope,
                    "geometry": geometry,
                    "tag": tag,
                    "value": value,
                    "quote": quote,
                    "section": section,
                }
    return [row for k, row in matches.items() if k not in conflicts]
