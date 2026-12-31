"""Count and page conventional FCC substitution sweeps without a model call."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice

from app.intent import ELEMENTS, Intent, Source, SupercellOp
from app.workflow_ai import LIMIT, Plan, Series

# Match only a simple bulk request. Modifiers such as a surface, custom lattice,
# minimum concentration, or a site constraint belong to the general planner.
_REQUEST = re.compile(
    r"(?:(?:build|make|create|generate) (?:a )?)?"
    r"(\d{1,2})\s*[x×]\s*(\d{1,2})\s*[x×]\s*(\d{1,2}) "
    r"(?:bulk )?(?:alloy based on )?([a-z]+) fcc(?: alloy)? "
    r"(?:with |of )?(?:(?:all|every)(?: possible)? (?:combinations?|combos?|compositions?) (?:of |for ))?"
    r"([a-zA-Z, /-]+?)"
    r"(?: as the elements)?(?: do a batch of)?"
    r"(?: (?:all |every )?(?:possible )?(?:combos?|combinations?|compositions?))?"
    r"(?: meaning all compositions)?"
    r"(?:[ ,]*(?:and )?(?:then )?(?:with )?(\d{1,3}) (?:random )?"
    r"(?:arrangements?|orderings?|replicas?)(?: (?:per composition|each))?)?[.!]?",
    re.IGNORECASE,
)
_CHOICE = re.compile(
    r"(?:use )?(?:(\d{1,3}(?:\.\d+)?)%\s*(?:steps?|grid|increments?)?|(?:full|exact)(?: grid)?)(?: batch (\d{1,9}))?[.!]?",
    re.IGNORECASE,
)


def _counts(total: int, size: int) -> Iterator[tuple[int, ...]]:
    if size == 1:
        yield (total,)
    else:
        for n in range(total + 1):
            for tail in _counts(total - n, size - 1):
                yield (n, *tail)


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


def _parse(text: str) -> Grid | None:
    compact = " ".join(text.split())
    if not re.search(
        r"\b(?:all|every)\s+(?:possible )?(?:combinations?|combos?|compositions?)\b",
        compact,
        re.IGNORECASE,
    ):
        return None
    m = _REQUEST.fullmatch(compact)
    if not m:
        return None
    host = {"nickel": "Ni", "copper": "Cu", "platinum": "Pt", "gold": "Au"}.get(
        m[4].lower(), m[4].capitalize()
    )
    symbols = re.sub(r"[, /-]", "", m[5])
    elements = tuple(re.findall("[A-Z][a-z]?", symbols))
    if not (
        2 <= len(elements) <= 4
        and len(set(elements)) == len(elements)
        and "".join(elements) == symbols
        and host in elements
        and set(elements) <= set(ELEMENTS)
    ):
        return None
    grid = Grid((int(m[1]), int(m[2]), int(m[3])), host, elements, int(m[6] or 1))
    return grid if 0 < grid.sites <= 128 and 1 <= grid.replicas <= LIMIT else None


def resolve(text: str, parent: dict) -> tuple[Plan, dict] | None:
    """Return a plan and UI context only for unambiguous sweep requests/replies."""
    source = parent.get("alloy_request", "")
    choice = _CHOICE.fullmatch(text.strip()) if source else None
    if not choice:
        source = text
    grid = _parse(source)
    if grid is None:
        return None
    sites, reps = grid.sites, grid.replicas
    count = grid.count(sites)
    page_size = LIMIT // reps
    pages = math.ceil(count / page_size)
    description = (
        f"{sites} sites in a conventional {grid.host} FCC supercell. Including pure endpoints, "
        f"{count:,} compositions × {reps} orderings = {count * reps:,} requests before deduplication. "
        f"Limit {LIMIT} per run."
    )
    context = {"alloy_request": source, "choices": []}
    units = sites
    page = 1
    if choice:
        if choice[1]:
            step = float(choice[1]) / 100
            if (
                not 0 < step <= 1
                or not math.isclose(step * sites, round(step * sites))
                or not math.isclose(1 / step, round(1 / step))
            ):
                return Plan(
                    question=f"The step must divide 100% and yield whole atoms on {sites} sites. Try 25% steps or full batch 1."
                ), context
            units = round(1 / step)
        page = int(choice[2] or 1)
    elif pages > 1:
        alternatives = ["Full batch 1"]
        examples = []
        for n in (4, 2):
            if grid.count(n) <= page_size:
                alternatives.append(f"{100 // n}% steps")
                examples.append(
                    f"{100 // n}% steps for {grid.count(n) * reps} requests"
                )
        context["choices"] = alternatives
        options = ", or ".join([f"Full batch 1 of {pages}", *examples])
        return Plan(
            question=f"{description} Choose {options}. Each batch runs separately."
        ), context

    pages = math.ceil(grid.count(units) / page_size)
    label = "Full" if units == sites else f"{100 / units:g}% steps"
    if page < 1 or page > pages:
        return Plan(
            question=f"Choose a batch from 1 to {pages} for this grid."
        ), context
    if (not choice or not choice[2]) and pages > 1:
        context["choices"] = [f"{label} batch 1"]
        return Plan(
            question=f"{label} gives {grid.count(units) * reps:,} requests. Choose a batch from 1 to {pages}."
        ), context
    offset = (page - 1) * page_size
    rows = islice(_counts(units, len(grid.elements)), offset, offset + page_size)
    mixes = [
        {element: n / units for element, n in zip(grid.elements, row) if n}
        for row in rows
    ]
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
        compositions=mixes,
        replicas=reps,
    )
    return Plan(
        series=[series],
        assumptions=[
            (
                f"{label} · batch {page}/{pages} · compositions {offset + 1}–{offset + len(mixes)} "
                f"of {grid.count(units):,} in lexicographic {'/'.join(grid.elements)} count order."
            ),
            (
                f"Fixed conventional {grid.host} FCC lattice ({sites} sites). Check alloy strain and phase stability. "
                "Seeded arrangements may be equivalent. Exact duplicate inputs are skipped."
            ),
        ],
    ), context
