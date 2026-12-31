"""Generate conventional FCC substitution sweeps without a model call."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice

import numpy as np
from pymatgen.core import Element

from app.intent import ELEMENTS, Intent, Source, SupercellOp
from app.workflow_ai import CompositionGrid, Plan, Series

# Parse independent controls in any order. Require complete consumption of the
# request so e.g. a site restriction or a lattice parameter goes to the agent.
# Full local sweeps use the same supercell limits as builder.cell_ops.
_MAX_SITES = 2000
_MAX_SCALE = 50
# JSON case counts must survive conversion to JavaScript numbers without rounding.
_MAX_EXACT_COUNT = 2**53 - 1

_NAMES = {e.long_name.lower(): e.symbol for e in Element}
_SHAPE = re.compile(
    r"(?<![\w.+-])(\d{1,2})\s*[x×]\s*(\d{1,2})\s*[x×]\s*(\d{1,2})\b", re.IGNORECASE
)
_FCC = re.compile(r"\b(?:fcc|face[ -]cent(?:ered|red) cubic)\b", re.IGNORECASE)
_ALL = re.compile(
    r"\b(?:(?:to|for|across|over) )?(?:all|every) (?:possible )?(?:combinations?|combos?|compositions?)\b",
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
    r"(?: (?:each|(?:per|for each) (?:compositions?|combos?|combinations?|alloys?)))?\b",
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
    r"\b(?:(?:(?:that|which) )?(?:then )?(?:is |are |was |were |will be )?"
    r"(?:then )?(?:replaced|substituted) |"
    r"(?:replace|substitute|(?:by )?(?:replacing|substituting)) (?:it |(?:the )?([a-z]+) (?:atoms? |sites? )?)?)"
    r"(?:with|by)\b",
    re.IGNORECASE,
)


def _counts(total: int, size: int, offset: int = 0) -> Iterator[tuple[int, ...]]:
    if size == 1:
        if not offset:
            yield (total,)
        return
    for n in range(total + 1):
        # A saved batch can start billions of rows into a large grid.
        # Skip entire prefixes using the number of ways to fill the tail.
        if offset:
            width = math.comb(total - n + size - 2, size - 2)
            if offset >= width:
                offset -= width
                continue
        for tail in _counts(total - n, size - 1, offset):
            yield (n, *tail)
        offset = 0


def composition_rows(
    elements: tuple[str, ...], units: int, *, offset: int = 0
) -> Iterator[dict[str, float]]:
    """Enumerate an ordered simplex in integer units, including pure endpoints."""
    if type(offset) is not int or offset < 0:
        raise ValueError("Use a nonnegative integer offset")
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
        for row in _counts(units, len(elements), offset)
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
    changes = list(_REPLACE.finditer(rest))
    if len(changes) > 1:
        return None
    if changes and changes[0][1] and _host_symbol(changes[0][1]) != host:
        return None
    replica = _REPLICAS.search(rest)
    rest = _REPLICAS.sub(" ", rest, count=1)
    # Preserve a boundary between operands. An unexpected passive subject
    # ("Cu is replaced by FeNi") must not merge into the element list.
    rest = _ALL.sub(" with ", _REPLACE.sub(" with ", rest))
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
        len(elements) < 2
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
    if not 0 < grid.sites <= _MAX_SITES or max(grid.shape) > _MAX_SCALE:
        return None
    return grid if grid.replicas >= 1 else None


def check_measured_grid(text: str, series: Series) -> None:
    """Cross-check fully specified FCC controls against a measured model plan.

    This never constructs a plan. Other wordings continue through the same
    general tool validation and do not need to be recognized here.
    """
    request = " ".join(text.split()).rstrip(".!")
    expected = _parse(_STEP.sub(" ", request, count=1))
    if not expected:
        return
    grid = series.grid
    # Equal-volume cells need not be the same requested shape. Accumulate
    # diagonal repeats and explicit matrices in their applied order.
    repeats = np.eye(3, dtype=object)
    if isinstance(series.intent, Intent):
        for op in [*series.intent.operations, *series.operations]:
            if isinstance(op, SupercellOp):
                scale = np.array(op.scaling, dtype=object)
                repeats = (np.diag(scale) if scale.ndim == 1 else scale) @ repeats
    if (
        not grid
        or not np.array_equal(repeats, np.diag(expected.shape))
        or series.host != expected.host
        or set(grid.elements) != set(expected.elements)
        or series.replicas != expected.replicas
        or grid.sites != expected.sites
        or not series.intent
        or not isinstance(series.intent, Intent)
        or (
            series.intent.source.kind == "prototype"
            and series.intent.source.value != "fcc"
        )
    ):
        raise ValueError(
            f"Check the measured parent. Use conventional {expected.host} FCC "
            f"with repeats {list(expected.shape)}, {expected.sites} eligible sites, "
            f"elements {list(expected.elements)} and {expected.replicas} replicas."
        )
    step = _STEP.search(request)
    if step and not math.isclose(100 / grid.units(), float(step[1])):
        raise ValueError(f"Preserve the requested {step[1]}% composition steps")
    if not step and grid.units() != expected.sites:
        raise ValueError("Use every integer composition of the measured parent.")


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
    pages = (total + page_size - 1) // page_size
    if page_size * reps > _MAX_EXACT_COUNT:
        context["choices"] = [f"{label} batch 1"]
        return Plan(
            question=(
                f"This grid has {total * reps:,} cases, exceeding the browser’s exact "
                "integer range. Choose a coarser percentage grid or start with batch 1."
            )
        ), context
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
    # Preserve explicit rows for saved pages and small legacy calls. Larger
    # grids always use a lazy recipe. This only changes how rows are stored.
    recipe = None
    mixes = []
    if pages == 1 and (compact or total > 10_000):
        recipe = CompositionGrid(
            elements=grid.elements,
            sites=sites,
            step_percent=float(pct) if pct else None,
        )
    else:
        mixes = list(
            islice(composition_rows(grid.elements, units, offset=offset), page_size)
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
    name = f"{grid.host} FCC · {label} {page}/{pages}"
    series = Series(
        label=name if len(name) <= 120 else f"{grid.host} FCC · {label} batch {page}",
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
