"""Generate conventional FCC substitution sweeps without a model call."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice

from pymatgen.core import Element

from app.intent import ELEMENTS, Intent, Source, SupercellOp
from app.workflow_ai import CompositionGrid, Plan, Series

# Parse independent controls in any order. Require complete consumption of the
# request so e.g. a site restriction or a lattice parameter goes to the agent.
_NAMES = {e.long_name.lower(): e.symbol for e in Element}
_SHAPE = re.compile(
    r"(?<![\w.+-])(\d{1,2})\s*[x×]\s*(\d{1,2})\s*[x×]\s*(\d{1,2})\b", re.IGNORECASE
)
_FCC = re.compile(r"\b(?:fcc|face[ -]cent(?:ered|red) cubic)\b", re.IGNORECASE)
_ALL = re.compile(
    r"\b(?:all|every) (?:possible )?(?:combinations?|combos?|compositions?)\b",
    re.IGNORECASE,
)
_NUMBERS = {
    word: str(n)
    for n, word in enumerate(
        ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"),
        1,
    )
}
_REPLICAS = re.compile(
    r"(?<![\w.+-])(\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten) (?:random )?(?:arrangements?|orderings?|replicas?|configurations?)"
    r"(?: (?:each|(?:per|for each) (?:composition|combo|combination|alloy)))?\b",
    re.IGNORECASE,
)
_STEP = re.compile(
    r"(?<![\w.+-])(?:(?:in|at) )?(\d{1,3}(?:\.\d+)?)\s*% *(?:steps?|grid|increments?)\b",
    re.IGNORECASE,
)
_CHOICE = re.compile(
    r"(?:use )?(?:(\d{1,3}(?:\.\d+)?)\s*%\s*(?:steps?|grid|increments?)?|(?:full|exact)(?: grid)?)(?: batch (\d{1,9}))?[.!]?",
    re.IGNORECASE,
)
# Only neutral wording. Do not consume unknown operations or unbound numbers.
_FILLER = re.compile(
    r"\b(?:can you|please|build|make|create|generate|give me|use|do|run|a|an|the|"
    r"conventional|bulk|alloy|base|host|parent|structure|supercell|cell|lattice|"
    r"as the elements|based on|batch|sweep|combinations?|compositions?|combos?|"
    r"then|meaning|with|of|for|using|on)\b",
    re.IGNORECASE,
)
_REPLACE = re.compile(
    r"\b(?:replace|substitute) (?:(?:the )?([a-z]+) (?:atoms? |sites? )?)?(?:with|by)\b",
    re.IGNORECASE,
)


def _counts(total: int, size: int) -> Iterator[tuple[int, ...]]:
    if size == 1:
        yield (total,)
    else:
        for n in range(total + 1):
            for tail in _counts(total - n, size - 1):
                yield (n, *tail)


def composition_rows(
    elements: tuple[str, ...], units: int
) -> Iterator[dict[str, float]]:
    """Enumerate an ordered simplex in integer units, including pure endpoints."""
    if (
        type(units) is not int
        or units < 1
        or len(elements) < 2
        or len(set(elements)) != len(elements)
        or not set(elements) <= ELEMENTS
    ):
        raise ValueError("Use distinct element symbols and a positive grid denominator")
    return (
        {element: n / units for element, n in zip(elements, row, strict=True) if n}
        for row in _counts(units, len(elements))
    )


@dataclass(frozen=True)
class Grid:
    shape: tuple[int, int, int]
    host: str
    elements: tuple[str, ...]
    replicas: int

    @property
    def sites(self) -> int:
        return 4 * math.prod(self.shape)

    def count(self, units: int) -> int:
        return math.comb(units + len(self.elements) - 1, len(self.elements) - 1)


def _replicas(match: re.Match[str]) -> int:
    return int(_NUMBERS.get(match[1].lower(), match[1]))


def _host_symbol(word: str) -> str | None:
    symbol = _NAMES.get(word.lower(), word.capitalize())
    return symbol if symbol in ELEMENTS and not _FILLER.fullmatch(word) else None


def _parent(text: str) -> tuple[str, str] | None:
    """Find exactly one elemental host adjacent to FCC, on either side."""
    tokens = _FCC.split(text)
    if len(tokens) != 2:
        return None
    left, right = tokens
    before = re.search(r"\b([a-z]+) *$", left, re.IGNORECASE)
    after = re.match(r" *([a-z]+)\b", right, re.IGNORECASE)
    if before and (symbol := _host_symbol(before[1])):
        return symbol, left[: before.start()] + " " + right
    if after and (symbol := _host_symbol(after[1])):
        return symbol, left + " " + right[after.end() :]
    return None


def _parse(text: str) -> Grid | None:
    shape = _SHAPE.search(text)
    if not shape or not _ALL.search(text):
        return None
    rest = _SHAPE.sub(" ", text, count=1)
    parent = _parent(rest)
    if not parent:
        return None
    host, rest = parent
    for change in _REPLACE.finditer(rest):
        if change[1] and _host_symbol(change[1]) != host:
            return None
    replica = _REPLICAS.search(rest)
    rest = _REPLICAS.sub(" ", rest, count=1)
    rest = _ALL.sub(" ", _REPLACE.sub(" ", rest))
    # A second list, such as "FeNi on Cu", is not one ternary alloy.
    rest = re.sub(r"\band\b", " ", rest, flags=re.IGNORECASE)
    lists = [part for part in _FILLER.split(rest) if part.strip(" ,;/&+-")]
    if len(lists) != 1:
        return None
    elements = []
    for token in re.split(r"[\s,;/&+-]+", lists[0].strip(" ,;/&+-")):
        if token.lower() in _NAMES:
            elements.append(_NAMES[token.lower()])
        elif re.fullmatch(r"(?:[A-Z][a-z]?)+", token):
            elements.extend(re.findall("[A-Z][a-z]?", token))
        else:
            return None
    if (
        not 2 <= len(elements) <= 4
        or len(set(elements)) != len(elements)
        or host not in elements
        or not set(elements) <= ELEMENTS
    ):
        return None
    grid = Grid(
        (int(shape[1]), int(shape[2]), int(shape[3])),
        host,
        tuple(elements),
        _replicas(replica) if replica else 1,
    )
    return grid if 0 < grid.sites <= 128 and grid.replicas >= 1 else None


def resolve(
    text: str, parent: dict, *, compact: bool = False
) -> tuple[Plan, dict] | None:
    """Return a plan and UI context only for unambiguous sweep requests/replies."""
    normalized = " ".join(text.split()).rstrip(".!")
    previous = parent.get("alloy_request", "")
    choice = _CHOICE.fullmatch(normalized) if previous else None
    edit = (
        _REPLICAS.fullmatch(
            re.sub(
                r"^(?:make it |make that |use |do )",
                "",
                normalized,
                flags=re.IGNORECASE,
            )
        )
        if previous
        else None
    )
    source = " ".join(previous.split()).rstrip(".!") if choice or edit else normalized
    increment = _STEP.search(source)
    grid = _parse(_STEP.sub(" ", source, count=1))
    if not grid:
        return None
    sites = grid.sites
    reps = _replicas(edit) if edit else grid.replicas
    context = {"alloy_request": previous if choice or edit else text, "choices": []}
    if not reps:
        return Plan(
            question="How many arrangements per composition? Use at least one."
        ), context
    units = sites
    pct = choice[1] if choice else increment[1] if increment else None
    if pct:
        step = float(pct) / 100
        if (
            not 0 < step <= 1
            or not math.isclose(step * sites, round(step * sites))
            or not math.isclose(1 / step, round(1 / step))
        ):
            return Plan(
                question=f"The step must divide 100% and yield whole atoms on {sites} sites. Try 25% steps or full batch 1."
            ), context
        units = round(1 / step)
    page = int(choice[2]) if choice and choice[2] else 1
    # Honor explicitly requested legacy batch numbers for saved campaigns.
    total = grid.count(units)
    label = "Full" if units == sites else f"{100 / units:g}% steps"
    page_size = max(1, 256 // reps) if choice and choice[2] else total
    pages = math.ceil(total / page_size)
    if not 1 <= page <= pages:
        return Plan(
            question=f"Choose a batch from 1 to {pages}, or request the full grid."
        ), context
    offset = (page - 1) * page_size
    if choice or edit:
        # The existing history/replay path carries this string across revisions.
        size = "x".join(map(str, grid.shape))
        context["alloy_request"] = (
            f"{size} {grid.host} FCC with all compositions of {''.join(grid.elements)}, "
            f"{reps} arrangements each" + (f" {pct}% steps" if pct else "")
        )
    # The workflow only needs a denominator and the element order. Materialize
    # explicit fractions for a saved page or a caller using the original API.
    recipe = None
    mixes = []
    if compact and pages == 1:
        recipe = CompositionGrid(
            elements=grid.elements,
            sites=sites,
            step_percent=float(pct) if pct else None,
        )
    else:
        mixes = list(
            islice(composition_rows(grid.elements, units), offset, offset + page_size)
        )
    if page < pages:
        context["choices"] = [f"{label} batch {page + 1}"]
    intent = Intent(
        source=Source(
            kind="prototype", value="fcc", elements_for_prototype={"A": grid.host}
        ),
        cell="conventional",
        operations=[SupercellOp(op="supercell", scaling=list(grid.shape))],
    )
    series = Series(
        label=f"{grid.host} FCC · {label} {page}/{pages}",
        host=grid.host,
        intent=intent,
        grid=recipe,
        compositions=mixes,
        replicas=reps,
    )
    return Plan(
        series=[series],
        assumptions=[
            (
                f"{label} · batch {page}/{pages} · compositions {offset + 1}–{min(total, offset + page_size)} "
                f"of {grid.count(units):,} in lexicographic {'/'.join(grid.elements)} count order."
            ),
            (
                f"Fixed conventional {grid.host} FCC lattice ({sites} sites). Check alloy strain and phase stability. "
                "Seeded arrangements may be equivalent. Exact duplicate inputs are skipped."
            ),
        ],
    ), context
