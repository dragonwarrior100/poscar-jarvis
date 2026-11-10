"""Voyager LLM client (AGENTS.md §6).

The LLM never writes coordinates or POSCAR text: it translates English into an
:class:`app.intent.Intent`. This module owns *everything* that knows about the
Voyager wire format (assumed OpenAI-compatible ``POST {VOYAGER_BASE_URL}/chat/completions``,
``Authorization: Bearer {ASU_API_KEY}`` — unconfirmed until the user reports
``/api/diagnostics`` from the cluster). No other module may depend on that shape.

Two calls are exposed:

* :func:`interpret` — text -> validated :class:`Intent`, with a retry loop that
  feeds Pydantic validation errors back to the model (max 2 retries, AGENTS.md §1).
  A deterministic fast path answers the canonical example prompts without any
  network call.
* :func:`narrate` — built-structure summary -> 1-2 spoken-style sentences
  (``prompts/narrate.md``).

``DEV_MOCK=1`` replaces the network entirely: canned intents cover the example
prompts, narration is templated. No secrets are ever logged.

Failure modes
-------------
* Real mode without ``ASU_API_KEY`` raises ``LLMError`` (the key value is never logged).
* Transport: 30 s timeout, 2 retries with backoff on 429/5xx and network errors;
  exhausted -> ``LLMError`` with the last HTTP status.
* Unsupported ``response_format``: detected on the first 400 mentioning it,
  retried once without the field and remembered for the process.
* Unsupported ``reasoning_effort``: same detect-on-400, retry-without, remember
  fallback as ``response_format``.
* Output that is not JSON, or JSON that fails Intent validation after 2 feedback
  retries -> ``LLMError`` carrying the (truncated) validation errors.
* Missing prompt files -> ``LLMError`` naming the expected path.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

import httpx
from pydantic import ValidationError

from app.intent import ELEMENTS, Intent

log = logging.getLogger(__name__)

DEV_MOCK = os.getenv("DEV_MOCK") == "1"
VOYAGER_BASE_URL = os.getenv("VOYAGER_BASE_URL", "https://voyager.rc.asu.edu/api/v1")
VOYAGER_MODEL = os.getenv("VOYAGER_MODEL", "glm-5-3")
VOYAGER_REASONING_EFFORT = os.getenv("VOYAGER_REASONING_EFFORT", "low")

#: AGENTS.md §6: 30 s timeout, 2 retries with backoff on 429/5xx.
_TIMEOUT_S = 30.0
_TRANSPORT_RETRIES = 2
_RETRY_STATUS = {429, 500, 502, 503, 504}
_BACKOFF_S = 0.6

#: AGENTS.md §1: initial attempt + max 2 validation-error retries.
_MAX_INTERPRET_ATTEMPTS = 3

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

#: None = unconfirmed; True/False once a 400 (or success) settles whether the
#: server accepts OpenAI-style ``response_format``.
_response_format_supported: Optional[bool] = None

#: Same probe pattern for the optional ``reasoning_effort`` request field.
_reasoning_effort_supported: Optional[bool] = None

_prompt_cache: dict[str, str] = {}


class LLMError(Exception):
    """Any failure to get a usable answer out of Voyager. Message is user-safe."""


# --------------------------------------------------------------------------------------
# Prompt loading
# --------------------------------------------------------------------------------------


def _load_prompt(filename: str) -> str:
    """Load a prompt file from ``app/prompts/`` (cached). The Intent JSON schema
    is appended to the interpret prompt programmatically so it can never drift
    from :mod:`app.intent`."""
    if filename not in _prompt_cache:
        path = PROMPTS_DIR / filename
        if not path.is_file():
            raise LLMError(f"missing prompt file: {path}")
        _prompt_cache[filename] = path.read_text()
    return _prompt_cache[filename]


def _interpret_system_prompt() -> str:
    prompt = _load_prompt("interpret.md")
    schema = json.dumps(Intent.model_json_schema(), indent=2)
    return f"{prompt}\n\nThe Intent JSON Schema (output must validate against it):\n{schema}"


# --------------------------------------------------------------------------------------
# Transport (the only place that knows the Voyager wire format)
# --------------------------------------------------------------------------------------


def _headers() -> dict[str, str]:
    api_key = os.getenv("ASU_API_KEY")
    if not api_key:
        raise LLMError("ASU_API_KEY is not set; cannot call Voyager")
    return {"Authorization": f"Bearer {api_key}"}


def _chat_completion(
    messages: list[dict[str, str]],
    *,
    max_tokens: int,
    temperature: float,
    want_json: bool,
    allow_transport_retries: bool = True,
    reasoning_effort: str | None = None,
) -> str:
    """POST one chat completion, return the assistant content text.

    Retries 429/5xx and network errors up to :data:`_TRANSPORT_RETRIES` times
    with backoff. A 400 that mentions ``response_format`` disables JSON mode for
    the process and retries once immediately (not counted as a transport retry);
    ``reasoning_effort`` gets the same treatment. It is only sent when set.
    """
    global _response_format_supported, _reasoning_effort_supported
    url = VOYAGER_BASE_URL.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": VOYAGER_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if want_json and _response_format_supported is not False:
        payload["response_format"] = {"type": "json_object"}
    if reasoning_effort is not None and _reasoning_effort_supported is not False:
        payload["reasoning_effort"] = reasoning_effort

    transport_attempts = _TRANSPORT_RETRIES + 1 if allow_transport_retries else 1
    last_status: Optional[int] = None
    last_error = ""
    for attempt in range(transport_attempts):
        if attempt:
            time.sleep(_BACKOFF_S * 2 ** (attempt - 1))
        try:
            with httpx.Client(timeout=_TIMEOUT_S) as client:
                response = client.post(url, headers=_headers(), json=payload)
        except httpx.HTTPError as exc:
            last_status, last_error = None, f"network error: {exc}"
            log.warning("voyager attempt %d failed: %s", attempt + 1, last_error)
            continue

        if response.status_code == 200:
            if want_json and _response_format_supported is None:
                _response_format_supported = True
            if reasoning_effort is not None and _reasoning_effort_supported is None:
                _reasoning_effort_supported = True
            try:
                content = response.json()["choices"][0]["message"]["content"]
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise LLMError(
                    f"voyager 200 response lacks choices[0].message.content: {exc}"
                ) from exc
            if not isinstance(content, str) or not content.strip():
                raise LLMError("voyager returned an empty message")
            return content

        last_status, last_error = response.status_code, response.text[:500]
        if (
            response.status_code == 400
            and "response_format" in response.text
            and want_json
            and _response_format_supported is not False
        ):
            _response_format_supported = False
            log.info("voyager does not support response_format; disabled for this process")
            return _chat_completion(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                want_json=False,
                allow_transport_retries=allow_transport_retries,
                reasoning_effort=reasoning_effort,
            )
        if (
            response.status_code == 400
            and "reasoning_effort" in response.text
            and reasoning_effort is not None
            and _reasoning_effort_supported is not False
        ):
            _reasoning_effort_supported = False
            log.info("voyager does not support reasoning_effort; disabled for this process")
            return _chat_completion(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                want_json=want_json,
                allow_transport_retries=allow_transport_retries,
                reasoning_effort=None,
            )
        if response.status_code not in _RETRY_STATUS:
            raise LLMError(f"voyager HTTP {response.status_code}: {last_error}")
        log.warning(
            "voyager attempt %d got HTTP %d; retrying", attempt + 1, response.status_code
        )
    raise LLMError(
        f"voyager unreachable after {transport_attempts} attempts "
        f"(last status: {last_status or 'n/a'}): {last_error}"
    )


# --------------------------------------------------------------------------------------
# Output parsing
# --------------------------------------------------------------------------------------


def _extract_json(text: str) -> Any:
    """Parse model output as JSON: strip markdown code fences, then fall back to
    the outermost ``{ ... }`` span before giving up."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                pass
    raise LLMError(f"model output is not valid JSON: {text[:300]!r}")


# --------------------------------------------------------------------------------------
# fast path: canned intents tried before the LLM (latency + cost win, AGENTS.md §6)
# --------------------------------------------------------------------------------------

#: Operation words the eligible canned intents do not statically cover. Any of
#: these in an otherwise-matching request makes it fall through to the LLM, so
#: extra operations the user asked for are never silently dropped.
_OP_KEYWORDS = (
    "supercell",
    "slab",
    "miller",
    "vacuum",
    "substitut",
    "dop",
    "vacanc",
    "interstiti",
    "strain",
    "perturb",
    "adsorbat",
)

#: Words implying a count, amount or polymorph choice the canned intents
#: cannot express; any hit falls through to the LLM (safe, just slower).
_FAST_PATH_BLOCK_WORDS = (
    "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "dozen", "several", "multiple", "many", "few",
    "couple", "half", "percent", "fraction", "diamond", "graphite", "graphene",
)

#: Bare mp-id, matched against the stripped, lowercased text (full match).
#: The ``mp-test-<n>`` namespace is DEV_MOCK-only (AGENTS.md §3): in live mode
#: it must fall through to the LLM instead of fast-pathing.
_BARE_MP_ID_RE = re.compile(r"mp-(?:\d{1,7}|test-\d{1,7})")

#: Element-symbol + stoichiometry tokens used to recognize a plain formula
#: like "TiO2", "NaCl" or "LiFePO4" (original case, whitespace removed).
_FORMULA_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def _fast_path(text: str) -> Intent | None:
    """Answer the canonical example prompts without a Voyager round-trip.

    Two deterministic branches run before the guards and the canned intents:

    * a bare mp-id (``mp-149``, ``MP-149``; ``mp-test-<n>`` only in DEV_MOCK)
      becomes an exact Materials Project lookup;
    * a plain multi-element formula (``TiO2``, ``NaCl``, ``LiFePO4``) —
      whitespace stripped, then the whole string must reconstruct exactly from
      valid element symbols plus stoichiometry digits — becomes a ground-state
      formula lookup.

    Reuses the canned intents below: entries marked ``"fast": True`` are
    eligible only when their keywords fully pin the structure ("anatase" =>
    TiO2, "water" => H2O, bare "carbon" => clarifying question); "rocksalt"
    and the rutile slab stay LLM-only because their elements / thickness /
    vacuum / Miller indices are free parameters. Conservative guards fall
    through to the LLM whenever the request mentions anything the canned
    intent cannot express: extra operation keywords, count words, or digits
    outside the parsed ``NxNxN`` scaling (formula digits like "TiO2" and
    "H2O" are ignored). Returns None when no branch safely applies.
    """
    lowered = text.lower()
    # Bare mp-id first: its digits would trip the digit guard below, and no
    # block word can appear in a full-matched id anyway.
    candidate = lowered.strip()
    if _BARE_MP_ID_RE.fullmatch(candidate) and (
        "test-" not in candidate or DEV_MOCK
    ):
        log.info("fast path: bare mp-id %s", candidate)
        return Intent.model_validate(
            {
                "source": {
                    "kind": "mp_id",
                    "value": candidate,
                    "selection": "exact_id",
                },
                "cell": "conventional",
                "operations": [],
                "output": {},
                "assumptions": [
                    f"Interpreted {candidate} as an exact Materials Project entry"
                ],
                "confidence": 0.95,
            }
        )
    if any(word in lowered for word in _FAST_PATH_BLOCK_WORDS):
        return None
    # Digits are only allowed where the canned intent parses them: the
    # NxNxN scaling expression. Chemical-formula digits are exempt.
    scrubbed = _SUPERCELL_RE.sub(" ", lowered)
    scrubbed = re.sub(r"[a-z]\d+", "", scrubbed)
    if any(char.isdigit() for char in scrubbed):
        return None
    # Plain multi-element formula: only when no operation keyword appears, so
    # "TiO2 supercell" still reaches the LLM/canned paths.
    if not any(keyword in lowered for keyword in _OP_KEYWORDS):
        compact = re.sub(r"\s+", "", text)
        tokens = _FORMULA_TOKEN_RE.findall(compact)
        reconstructed = "".join(f"{symbol}{count}" for symbol, count in tokens)
        symbols = {symbol for symbol, _count in tokens}
        if (
            reconstructed == compact
            and len(symbols) >= 2
            and all(symbol in ELEMENTS for symbol in symbols)
        ):
            log.info("fast path: plain formula %s", compact)
            return Intent.model_validate(
                {
                    "source": {
                        "kind": "formula",
                        "value": compact,
                        "selection": "ground_state",
                    },
                    "cell": "conventional",
                    "operations": [],
                    "output": {},
                    "assumptions": [
                        f"Interpreted {compact} as the ground-state structure "
                        "from Materials Project"
                    ],
                    "confidence": 0.9,
                }
            )
    for entry in _CANNED_INTENTS:
        if not entry.get("fast"):
            continue
        keywords: list[str] = entry["all"]
        if not all(keyword in lowered for keyword in keywords):
            continue
        if any(keyword in lowered for keyword in _OP_KEYWORDS if keyword not in keywords):
            log.info("fast path: request mentions extra operations, using the LLM")
            return None
        log.info("fast path: matched canned intent (keywords: %s)", keywords)
        return Intent.model_validate(entry["intent"](text))
    return None


# --------------------------------------------------------------------------------------
# interpret: text -> validated Intent
# --------------------------------------------------------------------------------------


def interpret(text: str) -> Intent:
    """Translate user text into a validated :class:`Intent`.

    On validation failure the Pydantic errors are fed back as a user message and
    the model is asked again (max :data:`_MAX_INTERPRET_ATTEMPTS` total calls).
    A returned Intent may carry ``clarifying_question`` (confidence < 0.6); the
    caller asks it instead of building.

    Tries :func:`_fast_path` first: the canonical example prompts are answered
    from canned intents with no Voyager round-trip.
    """
    fast = _fast_path(text)
    if fast is not None:
        return fast
    if DEV_MOCK:
        return _mock_interpret(text)

    messages: list[dict[str, str]] = [
        {"role": "system", "content": _interpret_system_prompt()},
        {"role": "user", "content": text},
    ]
    problems: list[str] = []
    for attempt in range(1, _MAX_INTERPRET_ATTEMPTS + 1):
        raw = _chat_completion(
            messages,
            max_tokens=2048,
            temperature=0.0,
            want_json=True,
            reasoning_effort=VOYAGER_REASONING_EFFORT or None,
        )
        messages.append({"role": "assistant", "content": raw})
        try:
            return Intent.model_validate(_extract_json(raw))
        except (LLMError, ValidationError) as exc:
            problems.append(str(exc))
            log.warning("interpret attempt %d failed validation: %s", attempt, exc)
            if attempt < _MAX_INTERPRET_ATTEMPTS:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous output was rejected. Fix ONLY these "
                            f"problems and return the corrected Intent JSON, nothing else:\n{exc}"
                        ),
                    }
                )
    raise LLMError(
        "could not produce a valid Intent after "
        f"{_MAX_INTERPRET_ATTEMPTS} attempts: {' | '.join(p[:500] for p in problems[-2:])}"
    )


# --------------------------------------------------------------------------------------
# narrate: structure summary -> spoken sentence(s)
# --------------------------------------------------------------------------------------


def narrate(summary: str) -> str:
    """1-2 spoken-style sentences describing a built structure (AGENTS.md §6)."""
    summary = summary.strip()
    if not summary:
        raise LLMError("narrate requires a non-empty structure summary")
    if DEV_MOCK:
        return _mock_narrate(summary)
    content = _chat_completion(
        [
            {"role": "system", "content": _load_prompt("narrate.md")},
            {"role": "user", "content": summary},
        ],
        max_tokens=200,
        temperature=0.3,
        want_json=False,
    )
    # Tolerate fenced/quoted output; narration is plain text.
    return content.strip().strip("`").strip()


# --------------------------------------------------------------------------------------
# DEV_MOCK: canned intents + templated narration (no network, AGENTS.md §3)
# --------------------------------------------------------------------------------------

_SUPERCELL_RE = re.compile(r"(\d+)\s*[x×by]+\s*(\d+)\s*[x×by]+\s*(\d+)")


def _scaling_from(text: str, default: list[int]) -> list[int]:
    match = _SUPERCELL_RE.search(text.lower())
    if not match:
        return default
    return [int(match.group(i)) for i in (1, 2, 3)]


#: Keyword-matched canned intents. Every entry must survive ``Intent`` validation
#: and be buildable with the DEV_MOCK fixtures (TiO2 polymorphs, prototypes).
#: Entries marked ``"fast": True`` are also served in live mode by _fast_path.
_CANNED_INTENTS: list[dict[str, Any]] = [
    {
        "all": ["anatase", "supercell", "vacanc"],
        "fast": True,
        "intent": lambda t: {
            "source": {
                "kind": "formula",
                "value": "TiO2",
                "polymorph_hint": "anatase",
                "selection": "lowest_ehull_matching_hint",
            },
            "cell": "conventional",
            "operations": [
                {"op": "supercell", "scaling": _scaling_from(t, [3, 3, 1])},
                {"op": "vacancy", "element": "O", "count": 1},
            ],
            "output": {"comment": "anatase TiO2 supercell with one oxygen vacancy"},
            "assumptions": ["Interpreted 'anatase TiO2' as the I4_1/amd polymorph"],
            "confidence": 0.95,
        },
    },
    {
        "all": ["rutile", "slab"],
        "intent": lambda t: {
            "source": {
                "kind": "formula",
                "value": "TiO2",
                "polymorph_hint": "rutile",
                "selection": "lowest_ehull_matching_hint",
            },
            "cell": "conventional",
            "operations": [
                {"op": "slab", "miller": [1, 0, 1], "min_thickness_ang": 12.0, "vacuum_ang": 15.0},
            ],
            "output": {},
            "assumptions": ["Interpreted 'rutile TiO2' as the P4_2/mnm polymorph"],
            "confidence": 0.9,
        },
    },
    {
        "all": ["water"],
        "fast": True,
        "intent": lambda t: {
            "source": {"kind": "molecule", "value": "H2O"},
            "cell": "as_is",
            "operations": [{"op": "box_molecule", "padding_ang": 10.0}],
            "output": {},
            "assumptions": ["Interpreted 'water' as an isolated H2O molecule"],
            "confidence": 0.95,
        },
    },
    {
        "all": ["rocksalt"],
        "intent": lambda t: {
            "source": {
                "kind": "prototype",
                "value": "rocksalt",
                "elements_for_prototype": {"A": "Na", "B": "Cl"},
            },
            "cell": "conventional",
            "operations": [],
            "output": {},
            "assumptions": ["No elements named; used NaCl as the default rocksalt example"],
            "confidence": 0.8,
        },
    },
    {
        "all": ["carbon"],
        "fast": True,
        "intent": lambda t: {
            "source": {"kind": "formula", "value": "C"},
            "cell": "as_is",
            "operations": [],
            "output": {},
            "assumptions": [],
            "clarifying_question": (
                "Carbon has several forms. Did you mean graphite or diamond?"
            ),
            "confidence": 0.3,
        },
    },
]

#: Example prompts listed in the DEV_MOCK error so users know what works locally.
_MOCK_EXAMPLES = (
    "3x3x1 supercell of anatase TiO2 with one oxygen vacancy | "
    "a 12 angstrom thick (1 0 1) slab of rutile TiO2 with 15 angstrom vacuum | "
    "an isolated water molecule in a box | "
    "a rocksalt crystal | carbon"
)


def _mock_interpret(text: str) -> Intent:
    """Canned intents for the example prompts; anything else fails loudly."""
    lowered = text.lower()
    for entry in _CANNED_INTENTS:
        if all(keyword in lowered for keyword in entry["all"]):
            return Intent.model_validate(entry["intent"](text))
    raise LLMError(
        "DEV_MOCK has no canned intent for this text; the LLM is only live in the "
        f"cluster. Try one of: {_MOCK_EXAMPLES}"
    )


def _mock_narrate(summary: str) -> str:
    return f"Done. {summary.rstrip('.')}. Ready to download."


# --------------------------------------------------------------------------------------
# Diagnostics (used by /api/diagnostics, AGENTS.md §8)
# --------------------------------------------------------------------------------------


def diagnostics_chat() -> dict[str, Any]:
    """One tiny live chat call; reports HTTP status and response shape.

    Never raises and never includes key values in the result.
    """
    if DEV_MOCK:
        return {"ok": True, "status": 200, "shape": ["choices"], "mode": "mock", "elapsed_ms": 0.0}
    started = time.perf_counter()

    def _elapsed() -> float:
        return round((time.perf_counter() - started) * 1000.0, 1)

    try:
        content = _chat_completion(
            [{"role": "user", "content": "Reply with the single word: ok"}],
            max_tokens=5,
            temperature=0.0,
            want_json=False,
            allow_transport_retries=False,
        )
        return {
            "ok": True,
            "status": 200,
            "shape": ["choices"],
            "mode": "live",
            "sample": content[:80],
            "elapsed_ms": _elapsed(),
        }
    except LLMError as exc:
        return {"ok": False, "error": str(exc), "elapsed_ms": _elapsed()}
    except Exception as exc:  # noqa: BLE001 - diagnostics must report, never raise
        return {"ok": False, "error": str(exc), "elapsed_ms": _elapsed()}


__all__ = [
    "DEV_MOCK",
    "LLMError",
    "VOYAGER_BASE_URL",
    "VOYAGER_MODEL",
    "VOYAGER_REASONING_EFFORT",
    "diagnostics_chat",
    "interpret",
    "narrate",
]
