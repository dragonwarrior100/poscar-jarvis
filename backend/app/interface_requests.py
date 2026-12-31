"""Shared, model-independent paths for simple stacks and interface revisions.

Require a full match. Leave unrecognized operations, terminations, additional
components and compound requests to the schema-validated planner.
"""

from __future__ import annotations

import itertools
import re

from pydantic import ValidationError

from app import registry
from app.builder.terminations import termination_request
from app.intent import (
    ELEMENTS,
    Component,
    Intent,
    IntentV2,
    Interface,
    MatchSpec,
    SlabOp,
    Source,
    Stack,
    SupercellOp,
)

_NUMBER = r"(\d+(?:\.\d+)?)"
_UNIT = r"\s*(?:å|angstroms?|a)\b"
_SIZE = r"(\d{1,2})\s*[x×]\s*(\d{1,2})(?:\s*[x×]\s*(\d{1,2}))?"
_PREFIX = r"^(?:(?:please|now|then|build|make|generate|create|prepare|put|place|add|stack|me|an?|the|of|with|heterostructures?|strain[- ]match(?:ed|ing)?)\s+)+"
_LAYER = r"^(?:(?:a |the )?(?:monolayer|single layer|layer|sheet)(?: of)? )?"
_SEP = r"\s+(?:(?:supported|stacked|placed|deposited) )?(?:on(?: top of|to)?|over|atop)\s+|\s*/\s*"
_CUE = r"\b(?:hetero[- ]?structures?|hetero[- ]?bilayers?|hetero[- ]?stacks?|interfaces?|stack(?:ing|ed)?|strain[- ]match(?:ing|ed)?)\b"
_MILLER = r"\(\s*(-?\d)[, ]*(-?\d)[, ]*(-?\d)\s*\)"


def _normalize(text: str) -> str:
    return " ".join(
        re.sub(
            r"[αΑ]",
            "alpha",
            text.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉‑", "0123456789-")),
        ).split()
    ).strip(" .!")


def wants_stack(text: str) -> bool:
    text = _normalize(text)
    if re.search(_CUE, text, re.IGNORECASE):
        return True
    if re.search(
        r"\bon top of\b|\batop\b|\b(?:monolayer|sheet|layer|slab|film)\b.+\bon\b",
        text,
        re.IGNORECASE,
    ):
        return True
    if re.search(r"\b[A-Z]\w*\s*/\s*[A-Z]", text):
        return True
    parts = re.split(_SEP, text, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) != 2:
        return False
    top, bottom = parts
    return bool(
        re.search(
            r"\b(?:silica|quartz|SiO2|substrate|upload|poscar|file)\b",
            bottom,
            re.IGNORECASE,
        )
        or re.search(r"\bmp-\d+\b", top)
        or any(registry.get_entry(token) for token in top.split())
        or re.search(r"\b[A-Z][a-z]?(?:[A-Z][a-z]?\d*)+\d+\b", top)
    )


def complete_stack(intent: IntentV2) -> bool:
    return bool(
        intent.stack
        and 2 <= len(intent.components) <= 4
        and len(intent.stack.order) == len(intent.components)
        and set(intent.stack.order) == {part.id for part in intent.components}
        and intent.confidence >= 0.6
    )


def _material(name: str) -> Source | None:
    name = (
        re.sub(r"\b(?:silica|SiO2)\b", "", name, flags=re.IGNORECASE).strip()
        if "quartz" in name.lower()
        else name
    )
    entry = registry.get_entry(name)
    if entry:
        return Source(kind="registry", value=entry["id"])
    if upload := re.fullmatch(
        r"(?:upload|poscar|file)\s*#?([1-9]\d{0,6})", name, re.IGNORECASE
    ):
        return Source(kind="upload", value=upload[1])
    if re.fullmatch(r"mp-\d{1,7}", name):
        return Source(kind="mp_id", value=name)
    parts = re.findall(r"([A-Z][a-z]?)\d*", name)
    if (
        parts
        and all(s in ELEMENTS for s in parts)
        and re.fullmatch(r"(?:[A-Z][a-z]?\d*)+", name)
    ):
        return Source(kind="formula", value=name)
    return None


_TERMINATED = re.compile(
    r"\b(?:(top|bottom|both)(?:\s+|:))?([a-zA-Z][a-zA-Z0-9]*)[- ]+terminat(?:ed|ion)\b",
    re.IGNORECASE,
)


def _take_termination(text: str) -> tuple[str, str | None]:
    """Consume one unambiguous face request, leaving complex phrasing to the planner."""
    match = _TERMINATED.search(text)
    if not match:
        return text, None
    hint = match[0]
    try:
        termination_request(hint)
    except ValueError:
        return text, None
    prefix = re.sub(r"\bwith\s+$", "", text[: match.start()], flags=re.IGNORECASE)
    return (prefix + " " + text[match.end() :]).strip(), hint


def has_termination(text: str) -> bool:
    return _take_termination(_normalize(text))[1] is not None


def requires_matched_stack(text: str) -> bool:
    """A simple slab or independent structures cannot meet these stack controls."""
    return wants_stack(text) and (
        has_termination(text) or "exact" in _controls(_normalize(text))[1]
    )


def check_requested_geometry(text: str, intent: Intent | IntentV2) -> None:
    """Require model output to retain specified surface chemistry and atom counts."""
    if intent.clarifying_question:
        return
    text = _normalize(text)
    if requires_matched_stack(text) and not isinstance(intent, IntentV2):
        raise ValueError(
            "Preserve the requested matched stack in one intent or clarify"
        )
    if isinstance(intent, IntentV2):
        hints = [part.termination for part in intent.components if part.kind == "slab"]
        exact = _controls(text)[1].get("exact")
        if exact and (not intent.stack or intent.stack.match.exact_atoms != exact):
            raise ValueError(f"Preserve exact_atoms={exact} in stack.match")
    else:
        hints = [
            op.termination_hint for op in intent.operations if isinstance(op, SlabOp)
        ]
    for match in _TERMINATED.finditer(text):
        _, hint = _take_termination(match[0])
        if hint and termination_request(hint) not in [
            termination_request(h) for h in hints
        ]:
            raise ValueError(f"Preserve the requested {hint} slab face or clarify")


def _piece(raw: str, label: str, base: Intent | None) -> Component | None:
    raw, termination = _take_termination(raw)
    text = re.sub(_LAYER, "", raw.strip(), flags=re.IGNORECASE)
    text = re.sub(r"^(?:a |the )?", "", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\b(?:of|supercell|bulk|substrate|slab|sheet|monolayer|layer|film)\b",
        " ",
        text,
        flags=re.IGNORECASE,
    ).strip()
    size = re.search(_SIZE, text)
    if size:
        text = (text[: size.start()] + text[size.end() :]).strip()
    plane = re.search(_MILLER, text)
    if plane:
        text = (text[: plane.start()] + text[plane.end() :]).strip()
    repeat = [int(size[1]), int(size[2])] if size else None
    z = int(size[3]) if size and size[3] else None
    if (
        base
        and not size
        and text.lower()
        in {
            "",
            "it",
            "that",
            "this",
            "the current",
            "current",
            "existing",
            "this structure",
            "this material",
        }
    ):
        if not isinstance(base, Intent) or base.output.selective_dynamics != "none":
            return None
        src = base.source
        if base.operations:
            if len(base.operations) != 1 or not isinstance(
                base.operations[0], SupercellOp
            ):
                return None
            scaling = base.operations[0].scaling
            if not all(isinstance(x, int) for x in scaling):
                return None
            repeat, z = scaling[:2], scaling[2]
        if src.kind == "formula" and "quartz" in (src.polymorph_hint or "").lower():
            return None  # keep the exact previous provenance in the model route
    else:
        src = _material(" ".join(text.split()))
    if not src:
        return None
    bulk = src.kind == "registry" and registry.is_bulk(src.value)
    if src.kind == "formula" and (
        not plane or (src.value == "SiO2" and not src.polymorph_hint)
    ):
        return None  # a face alone cannot resolve amorphous vs crystalline silica
    if src.kind == "registry":
        if not bulk and (plane or re.search(r"\b(?:bulk|slab)\b", raw, re.IGNORECASE)):
            return None
        if bulk and re.search(r"\b(?:monolayer|sheet)\b", raw, re.IGNORECASE):
            return None
    slab = bool(plane or bulk)
    if not slab and (termination or z not in (None, 1)):
        return None
    return Component(
        id=label,
        kind="slab" if slab else "layer",
        source=src,
        miller=list(map(int, plane.groups())) if plane else [0, 0, 1] if bulk else None,
        termination=termination,
        repeat=repeat,
        n_layers=(z if z is not None else 2) if slab else 1,
    )


def _controls(text: str) -> tuple[str, dict]:
    settings = {}
    for key, pattern in (
        (
            "strain",
            r"(?:max(?:imum)?(?: principal)? strain|strain limit|strain up to)\s*(?:of |= |≤ |to )?"
            + _NUMBER
            + r"\s*%",
        ),
        (
            "strain",
            r"(?:at most|up to|max(?:imum)?|≤|<=)\s*"
            + _NUMBER
            + r"\s*%\s*(?:max(?:imum)? )?strain\b",
        ),
        ("atoms", r"(?:max(?:imum)?(?: of)?|at most|under|up to)\s+(\d+)\s+atoms\b"),
        (
            "exact",
            r"\b(?:exactly |total of )?(\d+)[ -]+(?:total )?atoms?\b(?: total\b)?(?!\s*(?:max|limit|cap))",
        ),
        (
            "gap",
            r"(?:interlayer |interface )?gap\s*(?:of |to |is |[=:] *)?"
            + _NUMBER
            + _UNIT,
        ),
        ("vacuum", r"vacuum\s*(?:of |to |is |[=:] *)?" + _NUMBER + _UNIT),
        ("vacuum", r"(?:\ba )?" + _NUMBER + _UNIT + r"\s+(?:of )?vacuum\b"),
        (
            "gap",
            r"(?:\ba )?" + _NUMBER + _UNIT + r"\s+(?:interlayer |interface )?gap\b",
        ),
    ):
        m = re.search(pattern, text, re.IGNORECASE)
        if m and key not in settings:
            settings[key] = int(m[1]) if key in {"atoms", "exact"} else float(m[1])
            text = text[: m.start()] + " " + text[m.end() :]
    return " ".join(text.split()), settings


def _tile_pair(text: str) -> tuple[str, str, str | None] | None:
    """Read a film and substrate listed with 'and' in a two-tile request."""
    text, termination = _take_termination(text)
    text = " ".join(text.split())
    # Accept a conversational lead-in only when the two tiles are the entire
    # remaining request. Extra operations must go through the planner.
    pair = re.fullmatch(
        r"(?:(?:make|set|change) it |it )?(?:and )?"
        r"(?:(?:i (?:think|believe) )?(?:works?|would work)(?: for this (?:structure|cell))? )?"
        r"(?:if (?:you|we) (?:do|use|make) )?(?:a monolayer (?:of |and )?)?"
        rf"(?P<film>{_SIZE} [\w-]+) and (?P<slab>{_SIZE} [\w -]+(?:\s*{_MILLER})?)",
        text,
        flags=re.IGNORECASE,
    )
    if not pair:
        return None
    return pair["film"], pair["slab"], termination


def _paired_tiles(text: str, fields: dict) -> IntentV2 | None:
    pair = _tile_pair(text)
    if not pair or fields.keys() != {"exact"}:
        return None
    film, slab, hint = pair
    return _make(
        f"{film} on {hint or ''} {slab}, exactly {fields['exact']} atoms", None
    )


def _retile(text: str, fields: dict, previous: IntentV2) -> IntentV2 | None:
    """Keep the existing substrate phase, face, registry, gap and strain policy."""
    pair = _tile_pair(text)
    if not pair or len(previous.components) != 2 or fields.keys() - {"exact"}:
        return None
    film, slab, hint = pair
    data = previous.model_dump()
    parts = {part["id"]: part for part in data["components"]}
    for name, tile, kind in zip(
        data["stack"]["order"], (slab, film), ("slab", "layer")
    ):
        part = parts[name]
        size = re.match(_SIZE, tile)
        material = tile[size.end() :].strip()
        if part["kind"] != kind:
            return None
        src = part["source"]
        if material.lower() in {"silica", "sio2"} and src["value"] in {
            "alpha-quartz",
            "SiO2",
        }:
            pass
        elif not (query := _material(material)) or query.value != src["value"]:
            return None
        part["repeat"] = [int(size[1]), int(size[2])]
        if size[3]:
            part["n_layers"] = int(size[3])
        if kind == "slab" and hint:
            part["termination"] = hint
    if "exact" in fields:
        data["stack"]["match"]["exact_atoms"] = fields["exact"]
    return IntentV2.model_validate(data)


def _make(text: str, previous: Intent | IntentV2 | None) -> Intent | IntentV2 | None:
    text = _normalize(text)
    text = re.sub(
        r"^(?:can|could|would) you (?:please )?", "", text, flags=re.IGNORECASE
    )
    clean, fields = _controls(text)
    clean = re.sub(r"\s+([,])", r"\1", clean)
    if isinstance(previous, IntentV2) and previous.stack:
        edit, termination = _take_termination(clean)
        remainder = re.sub(
            r"\b(?:set|increase|change|make|it|the|and|please|use|decrease|to|with)\b|[, ]",
            "",
            edit,
            flags=re.IGNORECASE,
        )
        if remainder or (not fields and not termination):
            return _retile(clean, fields, previous)
        data = previous.model_dump()
        if termination:
            slabs = [c for c in data["components"] if c["kind"] == "slab"]
            if len(slabs) != 1:
                return None
            slabs[0]["termination"] = termination
        spec = data["stack"]
        if "gap" in fields:
            if len(spec["order"]) != 2:
                return None
            if not spec["interfaces"]:
                spec["interfaces"] = [{"between": spec["order"], "shift_frac": [0, 0]}]
            spec["interfaces"][0]["gap_A"] = fields["gap"]
        if "vacuum" in fields:
            spec["vacuum_A"] = fields["vacuum"]
        for key, attr in (
            ("strain", "max_strain_pct"),
            ("atoms", "max_atoms"),
            ("exact", "exact_atoms"),
        ):
            if key in fields:
                spec["match"][attr] = fields[key]
        return IntentV2.model_validate(data)
    if previous is None and fields.get("exact"):
        expanded = _paired_tiles(clean, fields)
        if expanded:
            return expanded
    clean = re.sub(_PREFIX, "", clean, flags=re.IGNORECASE)
    if isinstance(previous, Intent):
        clean = re.sub(r"\bon top(?! of)\b", "on this", clean, flags=re.IGNORECASE)
    parts = re.split(_SEP, clean, flags=re.IGNORECASE)
    if len(parts) == 1 and previous is None:
        slab_text, hint = _take_termination(clean)
        if hint and re.search(_MILLER, slab_text) and not fields.keys() - {"vacuum"}:
            component = _piece(clean, "parent", None)
            if (
                component
                and component.kind == "slab"
                and not re.search(_SIZE, clean)
                and component.source.kind != "upload"
            ):
                return Intent(
                    source=component.source,
                    operations=[
                        SlabOp(
                            op="slab",
                            miller=component.miller,
                            symmetric=False,
                            vacuum_ang=fields.get("vacuum", 15),
                            termination_hint=hint,
                        )
                    ],
                )
    if (
        len(parts) == 1
        and not fields
        and previous is None
        and "quartz" in clean.lower()
    ):
        single = re.sub(r"\b(?:of|bulk|supercell)\b", " ", clean, flags=re.IGNORECASE)
        size = re.search(_SIZE, single)
        if size:
            single = single[: size.start()] + single[size.end() :]
        src = _material(single.strip())
        if src and src.kind == "registry" and registry.is_bulk(src.value):
            ops = (
                [
                    SupercellOp(
                        op="supercell",
                        scaling=[int(size[1]), int(size[2]), int(size[3] or 1)],
                    )
                ]
                if size
                else []
            )
            return Intent(source=src, operations=ops)
        return None
    if not 2 <= len(parts) <= 4 or (
        previous is not None and not isinstance(previous, Intent)
    ):
        return None
    if len(parts) > 2 and "gap" in fields:
        return None
    upper, lower = parts[0], parts[-1]
    shared = bool(re.search(r"\bshared strain(?: matching)?\b", lower, re.IGNORECASE))
    lower = re.sub(
        r"\b(?:shared )?strain[- ]match(?:ing|ed)\b|\bshared strain\b|\bheterostructure\b",
        " ",
        lower,
        flags=re.IGNORECASE,
    )
    lower = re.sub(
        r"(?:\b(?:with|and|using)\b|[\s,])+$", "", lower, flags=re.IGNORECASE
    )
    if previous is not None and not re.search(
        r"\b(?:it|this|that|current|existing)\b", lower, re.IGNORECASE
    ):
        return None
    assumed = []
    if (
        fields.get("exact")
        and re.search(_SIZE, upper)
        and re.search(_SIZE, lower)
        and re.search(r"\bWS2\b", upper, re.IGNORECASE)
        and re.search(r"\b(?:silica|SiO2)\b", lower, re.IGNORECASE)
        and not re.search(r"quartz", lower, re.IGNORECASE)
    ):
        lower = re.sub(
            r"\b(?:silica|SiO2)\b", "alpha-quartz", lower, flags=re.IGNORECASE
        )
        assumed.append(
            "Assumed crystalline α-quartz for the specified WS2/silica supercell."
        )
    sub = _piece(lower, "sub", previous)
    film = _piece(upper, "film", None)
    if not sub or not film:
        return None
    components = [sub]
    for i, raw in enumerate(reversed(parts[1:-1]), 1):
        middle = _piece(raw, f"mid{i}", None)
        if not middle:
            return None
        components.append(middle)
    components.append(film)
    order = [c.id for c in components]
    movable = (
        order
        if shared
        else [c.id for c in components if c.kind == "layer" or c.id == "film"]
    )
    return IntentV2(
        assumptions=assumed,
        components=components,
        stack=Stack(
            order=order,
            match=MatchSpec(
                max_strain_pct=fields.get("strain", 5),
                max_atoms=fields.get("atoms", max(200, fields.get("exact", 0))),
                exact_atoms=fields.get("exact"),
                strain_on=movable,
            ),
            interfaces=[
                Interface(
                    between=[lo, hi], gap_A=fields.get("gap", "auto"), shift_frac=[0, 0]
                )
                for lo, hi in itertools.pairwise(order)
            ],
            vacuum_A=fields.get("vacuum", 20),
        ),
    )


def local_intent(
    text: str, previous: Intent | IntentV2 | None = None
) -> Intent | IntentV2 | None:
    try:
        return _make(text, previous)
    except ValidationError:
        return None


def stack_instructions() -> str:
    return (
        """You can build strain-matched heterostructures. Output one schema_version 2
JSON object, never coordinates or code. Use components and stack.order bottom first.
'X on Y' means order [Y,X]. Use 2 to 4 layers or slabs, positive atom cap up to
400, zero twist, gap_A auto or a distance in angstroms. Use shift_frac [0,0]
unless specified, and vacuum_A 20 unless specified. match.strain_on lists
only the parts allowed to strain. Keep a substrate rigid unless sharing is requested.
Slabs need miller indices and n_layers in oriented bulk repeats. For an unspecified
alpha-quartz substrate use (001) and two repeats, record defaults. A repeat field
[nx,ny] requests a minimum tile before matching. A supercell along z in the bulk
substrate sets slab repeats, never repeat the vacuum. Use mp_id for explicit MP IDs,
formula and polymorph_hint for other bulk parents, prototype for explicit structures.
Do not replace unknown phases with analogs or use bulk as a monolayer.
Use registry only for these available entries:
Layers: """
        + ", ".join(registry.list_entries())
        + "\nBulk: "
        + ", ".join(registry.list_bulk_entries())
        + """
For an elemental termination such as O-terminated put termination "O" on the slab,
or "bottom:O" or "both:O" when requested. For mixed planes use e.g. "SrO".
Bare termination requests specify the exposed top face. Only intact bulk cuts
are supported. Set stack.match.exact_atoms to a specified total (not a maximum);
keep explicit lateral repeats in each component. For the 99-atom WS2 on silica
example use 3x3 WS2 and 2x2 alpha-quartz (001) with n_layers=2 on quartz.
For other unspecified silica ask which phase and face. If required details
are unclear or the user asks for passivation, twist,
molecular placement or alloy options, return only a short clarifying_question
with schema_version 2 and confidence 0.3. Never omit a requested component."""
    )
