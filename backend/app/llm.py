"""Voyager LLM client (AGENTS.md §6).

The LLM never writes coordinates or POSCAR text: it translates English into an
:class:`app.intent.Intent`. This module owns *everything* that knows about the
Voyager wire format (assumed OpenAI-compatible ``POST {VOYAGER_BASE_URL}/chat/completions``,
``Authorization: Bearer {ASU_API_KEY}`` — unconfirmed until the user reports
``/api/diagnostics`` from the cluster). No other module may depend on that shape.

Three calls are exposed:

* :func:`interpret` — text -> validated :class:`Intent`, with a retry loop that
  feeds Pydantic validation errors back to the model (max 2 retries, AGENTS.md §1).
  A deterministic fast path answers the canonical example prompts without any
  network call.
* :func:`refine` — text + the session's previous :class:`Intent` ->
  ``(updated Intent, changes)`` for iterative chat (Task 5). The fast path is
  deliberately NOT consulted: a session is active, so the previous intent is the
  context. A new supercell/strain/slab replaces the existing op, "add" appends,
  "remove" deletes, "reroll" keeps the intent and reports the reroll; naming a
  different material yields a clarifying "start a new chat" Intent.
* :func:`narrate` — built-structure summary -> 1-2 spoken-style sentences
  (``prompts/narrate.md``).

``DEV_MOCK=1`` replaces the network entirely: canned intents cover the example
prompts, missing-context / underspecified requests ("like before", "make it
bigger") get a clarifying-question Intent, narration is templated. No secrets
are ever logged.

Failure modes
-------------
* Real mode without ``ASU_API_KEY`` raises ``LLMError`` (the key value is never logged).
* Transport: 300 s timeout (no retry on timeout — raises ``LLMError`` immediately);
  2 retries with backoff on 429/5xx and network errors; exhausted -> ``LLMError``
  with the last HTTP status.
* Unsupported ``response_format``: detected on the first 400 mentioning it,
  retried once without the field and remembered for this model.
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
from typing import Any

import httpx
from pydantic import ValidationError

from app import interface_requests
from app.intent import ELEMENTS, Intent, IntentV2

log = logging.getLogger(__name__)

DEV_MOCK = os.getenv("DEV_MOCK") == "1"
VOYAGER_BASE_URL = os.getenv("VOYAGER_BASE_URL", "https://openai.rc.asu.edu/v1")
VOYAGER_MODEL = os.getenv("VOYAGER_MODEL", "glm-5-3")
VOYAGER_REASONING_EFFORT = os.getenv("VOYAGER_REASONING_EFFORT", "low")

#: AGENTS.md §6: 300 s timeout; timeouts are NOT retried (raise immediately),
#: 2 retries with backoff on 429/5xx and network errors.
_TIMEOUT_S = 300.0
_TRANSPORT_RETRIES = 2
_RETRY_STATUS = {429, 500, 502, 503, 504}
_BACKOFF_S = 0.6

#: AGENTS.md §1: initial attempt + max 2 validation-error retries.
_MAX_INTERPRET_ATTEMPTS = 3

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

# Capabilities vary across Voyager endpoints and planner/research models.
_unsupported_json: set[tuple[str,str]] = set()
_unsupported_effort: set[tuple[str,str]] = set()

_prompt_cache: dict[str, str] = {}


class LLMError(Exception):
    """Any failure to get a usable answer out of Voyager. Use model_failure for UI messages."""


def _status(exc: LLMError) -> int | None:
    match = re.match(
        r"voyager (?:HTTP |unreachable after \d+ attempts \(last status: )(\d{3})\b",
        str(exc),
    )
    return int(match[1]) if match else None


def recoverable(exc: LLMError) -> bool:
    status = _status(exc)
    if status is not None:
        return status in {404, 408, 429} or 500 <= status < 600
    return str(exc).startswith((
        "voyager timed out", "voyager unreachable",
        "voyager returned an empty", "voyager 200 response lacks",
    ))


def model_failure(exc: LLMError) -> str:
    """Map only known error categories to UI text. Never forward upstream bodies."""
    status = _status(exc)
    if status in {401, 403}:
        return f"Voyager denied model access (HTTP {status}). Check ASU_API_KEY and model permissions in Connection checks."
    if status == 429:
        return "Voyager rate limit reached (HTTP 429). Wait a minute and retry."
    if status:
        return f"Voyager returned HTTP {status}. Test the configured model in Connection checks or upload POSCARs."
    if str(exc).startswith("ASU_API_KEY"):
        return "ASU_API_KEY is missing. Check the deployment secret and restart the app."
    if str(exc).startswith("voyager timed out"):
        return "Voyager timed out while interpreting the request. Check Planner in Connection checks, then retry. No batch size was rejected."
    if str(exc).startswith("voyager unreachable"):
        return "The server could not reach Voyager. Run Connection checks and retry."
    if str(exc).startswith(("voyager returned an empty", "voyager 200 response lacks")):
        return "Voyager returned an empty or unreadable reply. Try a shorter request or upload POSCARs."
    return "No usable model reply. Check the connection tests for the configured models."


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


def _interpret_system_prompt(v2: bool = False) -> str:
    """Interpret prompt + the JSON schema of the requested intent version.

    ``v2=True`` appends the :class:`app.intent.IntentV2` schema (components /
    stacks / placements, SPEC_STRUCTURES_V2.md §4) instead of the v1
    :class:`app.intent.Intent` schema. Default behavior is unchanged.
    """
    prompt = interface_requests.stack_instructions() if v2 else _load_prompt("interpret.md")
    schema = json.dumps((IntentV2 if v2 else Intent).model_json_schema(), indent=2)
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
    model: str | None = None,
    timeout_s: float | None = None,
) -> str:
    """POST one chat completion, return the assistant content text.

    Retries 429/5xx and network errors up to :data:`_TRANSPORT_RETRIES` times
    with backoff. Timeouts are NOT retried: they raise ``LLMError`` immediately.
    A 400 that mentions ``response_format`` disables JSON mode for
    this model and retries once immediately (not counted as a transport retry);
    ``reasoning_effort`` gets the same treatment. It is only sent when set.

    Every attempt is logged with model, elapsed seconds and attempt number.
    """
    selected_model = model or VOYAGER_MODEL
    request_timeout = timeout_s or _TIMEOUT_S
    url = VOYAGER_BASE_URL.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": selected_model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    key = (url, selected_model)
    if want_json and key not in _unsupported_json:
        payload["response_format"] = {"type": "json_object"}
    if reasoning_effort is not None and key not in _unsupported_effort:
        payload["reasoning_effort"] = reasoning_effort

    transport_attempts = _TRANSPORT_RETRIES + 1 if allow_transport_retries else 1
    last_status: int | None = None
    last_error = ""
    for attempt in range(transport_attempts):
        if attempt:
            time.sleep(_BACKOFF_S * 2 ** (attempt - 1))
        start = time.monotonic()
        try:
            with httpx.Client(timeout=request_timeout) as client:
                response = client.post(url, headers=_headers(), json=payload)
        except httpx.TimeoutException as exc:
            elapsed = time.monotonic() - start
            log.warning(
                "voyager attempt %d timed out after %.3f s (model=%s): %s",
                attempt + 1, elapsed, selected_model, type(exc).__name__,
            )
            raise LLMError(
                f"voyager timed out after {elapsed:.1f} s "
                f"(model={selected_model}, timeout={request_timeout} s)"
            ) from exc
        except httpx.HTTPError as exc:
            elapsed = time.monotonic() - start
            last_status, last_error = None, f"network error: {type(exc).__name__}"
            log.warning(
                "voyager attempt %d failed after %.3f s (model=%s): %s",
                attempt + 1, elapsed, selected_model, last_error,
            )
            continue

        if response.status_code == 200:
            elapsed = time.monotonic() - start
            try:
                content = response.json()["choices"][0]["message"]["content"]
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise LLMError(
                    f"voyager 200 response lacks choices[0].message.content: {exc}"
                ) from exc
            if not isinstance(content, str) or not content.strip():
                raise LLMError("voyager returned an empty message")
            log.info(
                "voyager attempt %d took %.3f seconds (model=%s)",
                attempt + 1, elapsed, selected_model,
            )
            return content

        last_status, last_error = response.status_code, "request rejected by upstream"
        if (
            response.status_code == 400
            and "response_format" in response.text
            and want_json
            and "response_format" in payload
        ):
            _unsupported_json.add(key)
            log.info("voyager does not support response_format; disabled for this model")
            return _chat_completion(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                want_json=False,
                allow_transport_retries=allow_transport_retries,
                model=selected_model,
                timeout_s=timeout_s,
                reasoning_effort=reasoning_effort,
            )
        if (
            response.status_code == 400
            and "reasoning_effort" in response.text
            and reasoning_effort is not None
            and "reasoning_effort" in payload
        ):
            _unsupported_effort.add(key)
            log.info("voyager does not support reasoning_effort; disabled for this model")
            return _chat_completion(
                messages,
                max_tokens=max_tokens,
                temperature=temperature,
                want_json=want_json,
                allow_transport_retries=allow_transport_retries,
                model=selected_model,
                timeout_s=timeout_s,
                reasoning_effort=None,
            )
        if response.status_code not in _RETRY_STATUS:
            raise LLMError(f"voyager HTTP {response.status_code}: {last_error}")
        elapsed = time.monotonic() - start
        log.warning(
            "voyager attempt %d took %.3f seconds (model=%s), got HTTP %d; retrying",
            attempt + 1, elapsed, selected_model, response.status_code,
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
    raise LLMError("model output is not valid JSON")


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
                        f"Interpreted {compact} as the ground-state structure from Materials Project"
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


def interpret(text: str) -> Intent | IntentV2:
    """Translate user text into a validated :class:`Intent`.

    On validation failure the Pydantic errors are fed back as a user message and
    the model is asked again (max :data:`_MAX_INTERPRET_ATTEMPTS` total calls).
    A returned Intent may carry ``clarifying_question`` (confidence < 0.6); the
    caller asks it instead of building.

    Tries :func:`_fast_path` first: the canonical example prompts are answered
    from canned intents with no Voyager round-trip. Under ``DEV_MOCK=1``,
    missing-context requests ("like before", "make it bigger") are answered
    with a clarifying-question Intent before the canned intents are tried.
    """
    local = interface_requests.local_intent(text)
    if local is not None:
        return local
    v2 = interface_requests.wants_stack(text)
    fast = None if v2 else _fast_path(text)
    if fast is not None:
        return fast
    if DEV_MOCK:
        if v2:
            return IntentV2(clarifying_question="Which two layers or slab faces should I match? Try WS2 on alpha-quartz (001).", confidence=0.3)
        underspecified = _mock_underspecified(text)
        if underspecified is not None:
            return underspecified
        return _mock_interpret(text)

    messages: list[dict[str, str]] = [
        {"role": "system", "content": _interpret_system_prompt(v2=True) if v2 else _interpret_system_prompt()},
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
            result = (IntentV2 if v2 else Intent).model_validate(_extract_json(raw))
            if v2 and not result.clarifying_question and not interface_requests.complete_stack(result):
                raise LLMError("Return a complete ordered stack or a clarifying question")
            interface_requests.check_requested_geometry(text, result)
            return result
        except (LLMError, ValueError) as exc:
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
# refine: text + previous Intent -> (updated Intent, changes) — Task 5
# --------------------------------------------------------------------------------------

#: Appended to the interpret system prompt in refinement mode. interpret.md carries
#: the semantics ("Refinement mode" section); this block pins the output ENVELOPE,
#: which differs from plain interpretation: {"intent": ..., "changes": [...]}.
_REFINE_MODE_ADDENDUM = """
## Refinement mode — output envelope

When the user message contains a "Previous intent JSON" block you are in REFINEMENT
MODE and the output envelope differs from normal interpretation. Return ONE JSON
object of exactly this shape:

{"intent": <the full updated Intent object>, "changes": [<short strings>]}

"intent" must validate against the Intent schema; "changes" lists each modification
in a few words, e.g. "supercell 4x4x1 replaces 3x3x1" or "added 1 sulfur vacancy".
Follow the "Refinement mode" rules: never switch the source to a different material
(ask the user to start a new chat instead — return the PREVIOUS intent unchanged with
the clarifying question set); a new supercell, strain or slab REPLACES the existing
operation of that type; "add X" APPENDS a defect operation; "remove X" DELETES the
matching operations; "reroll" leaves the intent unchanged and returns
changes ["rerolled defect placement"] (the client mints a new seed).
"""


def _refine_system_prompt(v2: bool = False) -> str:
    suffix = (
        " When asked to stack a second material, keep the previous source in a component and add the other. "
        "Return the full v2 stack within intent in the refinement envelope."
        if v2 else ""
    )
    return f"{_interpret_system_prompt(v2=v2)}\n{_REFINE_MODE_ADDENDUM}{suffix}"


def _parse_refine_output(
    raw: str, v2: bool = False
) -> tuple[Intent | IntentV2, list[str]]:
    """Validate the refinement envelope ``{"intent": ..., "changes": [...]}``.

    ``v2=True`` validates ``intent`` against :class:`app.intent.IntentV2`
    instead of :class:`app.intent.Intent`.

    Raises :class:`LLMError` (user-safe message, fed back to the model on retry)
    when the output is not that shape.
    """
    parsed = _extract_json(raw)
    if not isinstance(parsed, dict) or "intent" not in parsed:
        raise LLMError(
            'refinement output must be an object {"intent": {...}, "changes": [...]}; '
            f"got: {str(parsed)[:200]!r}"
        )
    intent = (IntentV2 if v2 else Intent).model_validate(parsed["intent"])
    changes = parsed.get("changes", [])
    if not isinstance(changes, list) or not all(
        isinstance(change, str) and change.strip() for change in changes
    ):
        raise LLMError('"changes" must be a list of non-empty strings')
    return intent, [change.strip() for change in changes]


def refine(text: str, previous_intent: Intent | IntentV2) -> tuple[Intent | IntentV2, list[str]]:
    """Apply a refinement request to the session's previous Intent (Task 5).

    ``previous_intent`` may be a v1 :class:`Intent` or a v2
    :class:`IntentV2` (SPEC_STRUCTURES_V2.md §4); the same version is used for
    the system-prompt schema, the output parse and the return value.

    Returns ``(updated Intent, changes)`` where ``changes`` is a list of short
    human-readable strings, one per modification. The Intent may carry a
    ``clarifying_question`` (different material / unparseable request); the caller
    asks it and keeps the session instead of building.

    Never consults :func:`_fast_path`: a session is active, so the previous intent
    is the context the fast path cannot see. Under ``DEV_MOCK=1`` the deterministic
    :func:`_mock_refine` (v1) / :func:`_mock_refine_v2` (v2) implements the
    replacement / add / remove / reroll rules.

    Failure modes: same transport and retry semantics as :func:`interpret` — an
    envelope that fails Intent validation is fed back to the model (max 3 attempts
    total), then ``LLMError`` with the (truncated) validation errors.
    """
    text = text.strip()
    if not text:
        raise LLMError("refine requires non-empty text")
    local = interface_requests.local_intent(text, previous_intent)
    if local is not None:
        return local, ["Updated the interface request"]
    v2 = isinstance(previous_intent, IntentV2) or interface_requests.wants_stack(text)
    if DEV_MOCK:
        if v2 and not isinstance(previous_intent, IntentV2):
            return IntentV2(clarifying_question="Specify the bottom surface and top layer to match.", confidence=0.3), []
        if v2:
            return _mock_refine_v2(text, previous_intent)
        return _mock_refine(text, previous_intent)

    previous_json = json.dumps(
        previous_intent.model_dump(mode="json", exclude_none=True), indent=2
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": _refine_system_prompt(v2=v2)},
        {
            "role": "user",
            "content": (
                "Previous intent JSON (the material the user is refining — do not "
                "change its source unless asked to start a new material):\n"
                f"{previous_json}\n\n"
                f"User refinement request: {text}"
            ),
        },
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
            updated, changes = _parse_refine_output(raw, v2=v2)
            if v2 and not updated.clarifying_question and not interface_requests.complete_stack(updated):
                raise LLMError("Return a complete ordered stack or a clarifying question")
            interface_requests.check_requested_geometry(text, updated)
            return updated, changes
        except (LLMError, ValueError) as exc:
            problems.append(str(exc))
            log.warning("refine attempt %d failed validation: %s", attempt, exc)
            if attempt < _MAX_INTERPRET_ATTEMPTS:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous output was rejected. Fix ONLY these "
                            "problems and return the corrected refinement JSON "
                            f'{{"intent": ..., "changes": [...]}}:\n{exc}'
                        ),
                    }
                )
    raise LLMError(
        "could not produce a valid refinement after "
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
#: SPECIFIC entries must precede GENERIC ones ("rocksalt potassium" before
#: "rocksalt", "diamond" before "carbon"): _mock_interpret returns the first
#: entry whose keywords all match, so a prompt hitting both must hit the
#: specific one.
_CANNED_INTENTS: list[dict[str, Any]] = [
    {
        # interpret.md Example 2: "Build mp-149 in its conventional cell."
        "all": ["mp-149"],
        "intent": lambda t: {
            "source": {"kind": "mp_id", "value": "mp-149", "selection": "exact_id"},
            "cell": "conventional",
            "operations": [],
            "output": {},
            "assumptions": ["mp-149 is silicon; conventional cubic cell requested"],
            "confidence": 0.99,
        },
    },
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
        # interpret.md Example 3: "A rutile TiO2 (110) surface, 12 angstrom
        # thick slab, 20 angstrom vacuum."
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
                {"op": "slab", "miller": [1, 1, 0], "min_thickness_ang": 12.0, "vacuum_ang": 20.0},
            ],
            "output": {},
            "assumptions": ["Interpreted 'rutile TiO2' as the P4_2/mnm polymorph"],
            "confidence": 0.9,
        },
    },
    {
        # interpret.md Example 4: "Replace one Ti atom with Nb in a 2x2x2
        # supercell of anatase TiO2."
        "all": ["replace", "ti", "nb"],
        "intent": lambda t: {
            "source": {
                "kind": "formula",
                "value": "TiO2",
                "polymorph_hint": "anatase",
                "selection": "lowest_ehull_matching_hint",
            },
            "cell": "as_is",
            "operations": [
                {"op": "supercell", "scaling": [2, 2, 2]},
                {"op": "substitute", "from_el": "Ti", "to_el": "Nb", "count": 1},
            ],
            "output": {},
            "assumptions": [
                "Supercell built before substitution, so one Ti in the supercell is replaced"
            ],
            "confidence": 0.95,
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
        # interpret.md Example 5: "Dope rocksalt NaCl with 5 percent
        # potassium." — specific, so it must precede the generic rocksalt entry.
        "all": ["rocksalt", "potassium"],
        "intent": lambda t: {
            "source": {
                "kind": "prototype",
                "value": "rocksalt",
                "elements_for_prototype": {"A": "Na", "B": "Cl"},
            },
            "cell": "conventional",
            "operations": [
                {"op": "substitute", "from_el": "Na", "to_el": "K", "fraction": 0.05},
            ],
            "output": {},
            "assumptions": [
                "Rocksalt prototype used (no Materials Project lookup implied)",
                "Potassium substitutes on the Na sublattice",
            ],
            "confidence": 0.92,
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
        # interpret.md Example 6: "A Li interstitial in Si, and only allow the
        # top half of the atoms to move."
        "all": ["interstitial", "si"],
        "intent": lambda t: {
            "source": {"kind": "formula", "value": "Si", "selection": "ground_state"},
            "cell": "conventional",
            "operations": [
                {"op": "supercell", "scaling": [2, 2, 2]},
                {"op": "interstitial", "element": "Li", "count": 1},
            ],
            "output": {"selective_dynamics": "fix_bottom_fraction", "fix_fraction": 0.5},
            "assumptions": [
                "2x2x2 supercell assumed so a single interstitial is dilute",
                "Bottom half of atoms fixed; only the top half may move",
            ],
            "confidence": 0.85,
        },
    },
    {
        # interpret.md Example 7: "Apply 2 percent biaxial strain to GaAs,
        # then rattle the atoms a bit."
        "all": ["gaas", "strain"],
        "intent": lambda t: {
            "source": {"kind": "formula", "value": "GaAs", "selection": "ground_state"},
            "cell": "conventional",
            "operations": [
                {"op": "strain", "percent": [2, 2, 0]},
                {"op": "perturb", "max_disp_ang": 0.05},
            ],
            "output": {},
            "assumptions": [
                "Biaxial strain in the a-b plane, zero along c",
                "'Rattle a bit' interpreted as 0.05 A maximum displacement",
            ],
            "confidence": 0.83,
        },
    },
    {
        # interpret.md Example 9: "A diamond-structure carbon cell with a
        # lattice constant of 0.3567 nm." — specific, so it must precede the
        # generic (clarifying) carbon entry.
        "all": ["diamond"],
        "intent": lambda t: {
            "source": {
                "kind": "prototype",
                "value": "diamond",
                "elements_for_prototype": {"A": "C"},
                "lattice_constant_ang": 3.567,
            },
            "cell": "conventional",
            "operations": [],
            "output": {},
            "assumptions": ["Converted 0.3567 nm to 3.567 A"],
            "confidence": 0.95,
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
    {
        # interpret.md Example 10: "Monolayer MoS2 with 20 angstroms of vacuum."
        "all": ["monolayer", "mos2"],
        "intent": lambda t: {
            "source": {
                "kind": "formula",
                "value": "MoS2",
                "polymorph_hint": "2H-MoS2 monolayer",
                "selection": "lowest_ehull_matching_hint",
            },
            "cell": "primitive",
            "operations": [],
            "output": {},
            "assumptions": ["Monolayer 2H-MoS2; 20 A vacuum enforced along c by the builder"],
            "confidence": 0.88,
        },
    },
    {
        # interpret.md Example 11 (typo tolerance): "titanium dioxside
        # anatase, primitive cell plz".
        "all": ["titanium", "anatase", "primitive"],
        "intent": lambda t: {
            "source": {
                "kind": "formula",
                "value": "TiO2",
                "polymorph_hint": "anatase",
                "selection": "lowest_ehull_matching_hint",
            },
            "cell": "primitive",
            "operations": [],
            "output": {},
            "assumptions": ["Corrected the typo 'dioxside' to 'dioxide' (TiO2)"],
            "confidence": 0.9,
        },
    },
    {
        # interpret.md Example 15 (out of scope): "Simulate an amorphous
        # silicon chunk." — amorphous structures are out of scope (AGENTS.md §5).
        "all": ["amorphous", "silicon"],
        "intent": lambda t: {
            "source": {"kind": "formula", "value": "Si", "selection": "ground_state"},
            "cell": "as_is",
            "operations": [],
            "output": {},
            "assumptions": [],
            "clarifying_question": (
                "I can only build crystalline structures. Would you like "
                "crystalline silicon, e.g. diamond-structure Si, instead?"
            ),
            "confidence": 0.3,
        },
    },
]

#: Example prompts listed in the DEV_MOCK error so users know what works locally.
#: Mirrors the worked examples in prompts/interpret.md.
_MOCK_EXAMPLES = (
    "3x3x1 supercell of anatase TiO2 with one oxygen vacancy | "
    "build mp-149 in its conventional cell | "
    "a rutile TiO2 (110) surface, 12 angstrom thick slab, 20 angstrom vacuum | "
    "replace one Ti atom with Nb in a 2x2x2 supercell of anatase TiO2 | "
    "dope rocksalt NaCl with 5 percent potassium | "
    "a Li interstitial in Si, and only allow the top half of the atoms to move | "
    "apply 2 percent biaxial strain to GaAs, then rattle the atoms a bit | "
    "a diamond-structure carbon cell with a lattice constant of 0.3567 nm | "
    "monolayer MoS2 with 20 angstroms of vacuum | "
    "titanium dioxside anatase, primitive cell plz | "
    "an isolated water molecule in a box | "
    "a rocksalt crystal | give me carbon | "
    "simulate an amorphous silicon chunk"
)


#: Phrases that refer to context this app does not have (Task 3): there is no
#: session memory of earlier structures, so "like before" cannot be honoured
#: — the request must be answered with a clarifying question, not a guess.
_MISSING_CONTEXT_PHRASES: tuple[str, ...] = (
    "earlier structure",
    "like before",
    "previous structure",
    "same as before",
    "as before",
    "like last time",
)

#: A bare "make it / change it ..." request with no material, operation or
#: number attached ("make it bigger", "change it").
_BARE_REQUEST_RE = re.compile(r"^(?:make|change|modify|update|redo)\s+(?:it|that|this)\b")


def _mock_clarifying_intent(question: str) -> Intent:
    """A valid Intent that only carries a clarifying question (never built)."""
    return Intent.model_validate(
        {
            "source": {"kind": "formula", "value": "Si", "selection": "ground_state"},
            "cell": "as_is",
            "operations": [],
            "output": {},
            "assumptions": [],
            "clarifying_question": question,
            "confidence": 0.3,
        }
    )


def _mock_underspecified(text: str) -> Intent | None:
    """DEV_MOCK: missing-context / underspecified requests -> clarifying question.

    Two deterministic branches, both answering with ``confidence=0.3`` and a
    spoken-friendly question (the intent is never built — the API layer
    refuses intents carrying a ``clarifying_question``):

    * the request refers to an earlier structure ("the earlier structure",
      "like before", "same as before", ...): there is no session memory, so
      the user must name the material and the change;
    * the request is a bare "make it / change it" with no operation keyword
      and no digits ("make it bigger", "change it"): nothing to act on.

    Returns ``None`` when neither branch applies, so the canned intents (and
    their loud failure for unknown text) keep working unchanged.
    """
    lowered = text.lower().strip()
    if any(phrase in lowered for phrase in _MISSING_CONTEXT_PHRASES):
        return _mock_clarifying_intent(
            "I don't have an earlier structure in this conversation — "
            "which material should I apply that to, and with what change?"
        )
    if _BARE_REQUEST_RE.match(lowered) and not any(
        keyword in lowered for keyword in _OP_KEYWORDS
    ) and not any(char.isdigit() for char in lowered):
        return _mock_clarifying_intent(
            "What exactly should I change? Name a material and an operation, "
            "e.g. 'a 2x2x2 supercell of anatase TiO2'."
        )
    return None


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
    return f"Done. {summary.rstrip('.')}. Ready to download."[:1000]


# --------------------------------------------------------------------------------------
# DEV_MOCK: deterministic refinement (Task 5) — no network, no LLM
# --------------------------------------------------------------------------------------

#: Refinement-supercell shape, e.g. "make it 4x4x1" / "4 x 4 x 1".
_REFINE_SUPERCELL_RE = re.compile(r"(\d+)\s*[x×]\s*(\d+)\s*[x×]\s*(\d+)")
#: A percent value, e.g. "2%" or "3 percent".
_REFINE_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent)")
#: Miller indices in parentheses, e.g. "(1 1 0)".
_REFINE_MILLER_PAREN_RE = re.compile(r"\(\s*(-?\d+)\s+(-?\d+)\s+(-?\d+)\s*\)")
#: Miller indices next to a surface word, e.g. "1 0 1 surface" or "miller 1 1 0".
_REFINE_MILLER_CUE_RE = re.compile(
    r"(?:(?:miller|plane|facet|surface|slab)\D{0,12}|\b)"
    r"\(?(-?\d+)\s+(-?\d+)\s+(-?\d+)\)?\s*(?=$|[\s,.)]|miller|plane|facet|surface|slab)"
)
_REFINE_THICKNESS_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:angstrom|å|a\b)?\s*(?:thick|thickness)"
)
_REFINE_VACUUM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:angstrom|å|a\b)?\s*vacuum")
#: Count words allowed between "replace" and the element, e.g. "replace one Ti with Nb".
_REFINE_COUNT_WORDS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
_REFINE_SUBSTITUTE_RE = re.compile(
    r"(?:replace|substitut\w*)\s+(?:(?:one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+)?"
    r"([a-z]+)\s+(?:with|by)\s+([a-z]+)\b"
)
_REFINE_DOPED_WITH_RE = re.compile(
    r"\b(?:dop\w*|substitut\w*)\b[^.]{0,40}?\b(?:with|by)\s+"
    r"(?:\d+(?:\.\d+)?\s*(?:%|percent(?:age)?)\s+)?([a-z]+)\b"
)
#: Amount-first substitution without "with/by": "substitute 10% niobium".
#: Only tried when no "with"/"by" form matched, so "replace X with Y" wins.
_REFINE_SUBSTITUTE_AMOUNT_RE = re.compile(
    r"\b(?:substitut\w*|dop\w*)\b\s+"
    r"(?:\d+(?:\.\d+)?\s*(?:%|percent(?:age)?)\s+)?([a-z]+)\b"
)

#: Spelled-out element names -> symbols (the common ones; best-effort, DEV_MOCK only).
_ELEMENT_NAMES: dict[str, str] = {
    "hydrogen": "H", "helium": "He", "lithium": "Li", "beryllium": "Be",
    "boron": "B", "carbon": "C", "nitrogen": "N", "oxygen": "O", "fluorine": "F",
    "neon": "Ne", "sodium": "Na", "magnesium": "Mg", "aluminum": "Al",
    "aluminium": "Al", "silicon": "Si", "phosphorus": "P", "sulfur": "S",
    "sulphur": "S", "chlorine": "Cl", "argon": "Ar", "potassium": "K",
    "calcium": "Ca", "scandium": "Sc", "titanium": "Ti", "vanadium": "V",
    "chromium": "Cr", "manganese": "Mn", "iron": "Fe", "cobalt": "Co",
    "nickel": "Ni", "copper": "Cu", "zinc": "Zn", "gallium": "Ga",
    "germanium": "Ge", "arsenic": "As", "selenium": "Se", "bromine": "Br",
    "krypton": "Kr", "rubidium": "Rb", "strontium": "Sr", "yttrium": "Y",
    "zirconium": "Zr", "niobium": "Nb", "molybdenum": "Mo", "technetium": "Tc",
    "ruthenium": "Ru", "rhodium": "Rh", "palladium": "Pd", "silver": "Ag",
    "cadmium": "Cd", "indium": "In", "tin": "Sn", "antimony": "Sb",
    "tellurium": "Te", "iodine": "I", "xenon": "Xe", "barium": "Ba",
    "hafnium": "Hf", "tantalum": "Ta", "tungsten": "W", "wolfram": "W",
    "rhenium": "Re", "osmium": "Os", "iridium": "Ir", "platinum": "Pt",
    "gold": "Au", "mercury": "Hg", "lead": "Pb", "bismuth": "Bi", "uranium": "U",
}

#: Common material names -> formula, for "names a different material" detection.
_MATERIAL_NAME_TO_FORMULA: dict[str, str] = {
    "silicon": "Si", "gold": "Au", "iron": "Fe", "platinum": "Pt",
    "copper": "Cu", "graphene": "C", "graphite": "C", "diamond": "C",
    "water": "H2O", "quartz": "SiO2", "silica": "SiO2", "alumina": "Al2O3",
    "aluminum": "Al", "aluminium": "Al", "salt": "NaCl",
    "sodium chloride": "NaCl",
}

#: Phrases that explicitly announce a different material / new chat.
_DIFFERENT_MATERIAL_PHRASES: tuple[str, ...] = (
    "new material",
    "different material",
    "switch to",
    "instead of",
)

#: English words that are also element symbols; never treated as a named material
#: in different-material detection (formula words must also have 2+ distinct symbols).
_FORMULA_WORD_STOPWORDS = frozenset(
    {
        "no", "in", "at", "as", "am", "he", "be", "of", "or", "is", "it",
        "on", "to", "do", "go", "up", "me", "my", "by", "an", "a", "the",
        "and", "with", "for", "sc", "se", "cs", "ho", "ir", "os", "nb",
        "nd", "sn", "sb", "te", "pm", "sm", "dy",
    }
)

#: English function words that are also element symbols. These are never resolved
#: as element symbols from free text (a lone "in" is Indium only by accident);
#: real element-symbol words like "Nb" or "Sn" ARE resolved.
_AMBIGUOUS_ENGLISH_WORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "of", "to", "on", "in", "at", "as",
        "am", "is", "it", "be", "he", "by", "for", "with", "do", "go", "up",
        "me", "my", "no",
    }
)


def _element_from_word(word: str) -> str | None:
    """Resolve one word to an element symbol: full name or symbol, best-effort."""
    cleaned = word.strip().strip(".,;:!?()").lower()
    if not cleaned:
        return None
    if cleaned in _ELEMENT_NAMES:
        return _ELEMENT_NAMES[cleaned]
    capitalized = cleaned.capitalize()
    if (
        len(cleaned) >= 2
        and capitalized in ELEMENTS
        and cleaned not in _AMBIGUOUS_ENGLISH_WORDS
    ):
        return capitalized
    return None


def _formula_words_in(text: str) -> list[str]:
    """Capitalized words that are exactly a formula (``TiO2``, ``NaCl``)."""
    found: list[str] = []
    for word in re.split(r"[\s,.;:!?()\[\]{}\"]+", text):
        if len(word) < 2 or word.lower() in _FORMULA_WORD_STOPWORDS:
            continue
        tokens = _FORMULA_TOKEN_RE.findall(word)
        if (
            tokens
            and "".join(f"{symbol}{count}" for symbol, count in tokens) == word
            and all(symbol in ELEMENTS for symbol, _count in tokens)
        ):
            found.append(word)
    return found


def _refine_names_different_material(text: str, source_value: str) -> str | None:
    """Return the newly named material when the text targets a different one.

    Best-effort, DEV_MOCK only: explicit phrases first, then formula-like words,
    then common material names. A lone element symbol ("replace Ti with Nb",
    "add a sulfur vacancy") names a defect or dopant, not a new material, so
    only words with two or more distinct symbols count — unless their elements
    are already part of the current material.
    """
    lowered = text.lower()
    if any(phrase in lowered for phrase in _DIFFERENT_MATERIAL_PHRASES):
        return "a different material"
    previous = source_value.strip().lower()
    previous_symbols = {
        symbol
        for symbol, _count in _FORMULA_TOKEN_RE.findall(re.sub(r"\s+", "", previous))
        if symbol in ELEMENTS
    }
    for word in _formula_words_in(text):
        if word.lower() == previous:
            continue
        symbols = {
            symbol for symbol, _count in _FORMULA_TOKEN_RE.findall(word) if symbol in ELEMENTS
        }
        if len(symbols) < 2 or symbols <= previous_symbols:
            continue
        return word
    for name, formula in _MATERIAL_NAME_TO_FORMULA.items():
        if name in lowered and formula.lower() != previous:
            return name
    return None


def _find_op(ops: list[dict[str, Any]], kind: str) -> int | None:
    for index, op in enumerate(ops):
        if op.get("op") == kind:
            return index
    return None


def _insert_defect(ops: list[dict[str, Any]], new_op: dict[str, Any]) -> None:
    """Append a defect op ahead of any strain/perturb op (default op order)."""
    _insert_before(ops, new_op, ("strain", "perturb"))


def _insert_before(
    ops: list[dict[str, Any]], new_op: dict[str, Any], before_kinds: tuple[str, ...]
) -> None:
    """Insert ``new_op`` before the first op of kind ``before_kinds`` (default order).

    Keeps the AGENTS.md §4 op order (supercell, slab, defects, strain/perturb)
    when an operation is appended to an intent that already has later-stage ops.
    """
    for index, op in enumerate(ops):
        if op.get("op") in before_kinds:
            ops.insert(index, new_op)
            return
    ops.append(new_op)


def _supercell_label(op: dict[str, Any]) -> str:
    scaling = op.get("scaling", [])
    if scaling and isinstance(scaling[0], list):
        return "matrix"
    return "x".join(str(entry) for entry in scaling)


def _strain_label(op: dict[str, Any]) -> str:
    return "[" + ", ".join(f"{float(v):g}" for v in op.get("percent", [])) + "]"


def _defect_params(
    lowered: str,
    keyword: str,
    default_element: str | None,
    after_word: str | None = None,
) -> tuple[str | None, int]:
    """Best-effort (element, count) for a defect mentioned with ``keyword``.

    Looks at up to 40 characters before the keyword occurrence: a spelled-out
    element name (longest match wins) or an element-symbol word, plus a digit or
    count word for the amount. Anything unspecified falls back to the defaults.

    ``after_word`` scopes the search to the first keyword occurrence *after*
    that verb ("add" / "remove"), so combined requests like "remove the vacancy
    and add a sulfur vacancy" parse each clause separately.
    """
    if after_word is not None:
        anchor = lowered.find(after_word)
        position = lowered.find(keyword, anchor) if anchor >= 0 else lowered.find(keyword)
    else:
        position = lowered.find(keyword)
    window = lowered[max(0, position - 40) : position] if position >= 0 else ""
    element = None
    for name, symbol in sorted(_ELEMENT_NAMES.items(), key=lambda item: -len(item[0])):
        if name in window:
            element = symbol
            break
    if element is None:
        tail = window.rstrip()
        match = re.search(r"([A-Za-z]+)\s*$", tail)
        if match:
            element = _element_from_word(match.group(1))
    if element is None:
        element = default_element
    count = 1
    digit = re.search(r"\b(\d+)\b", window)
    if digit:
        count = int(digit.group(1))
    else:
        word = re.search(
            r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\b", window
        )
        if word:
            count = _REFINE_COUNT_WORDS.index(word.group(1)) + 1
    return element, max(count, 1)


def _cation_of(source_value: str) -> str | None:
    """The element a dopant replaces: the first non-oxygen element of the formula."""
    tokens = _FORMULA_TOKEN_RE.findall(re.sub(r"\s+", "", source_value))
    symbols = [symbol for symbol, _count in tokens if symbol in ELEMENTS]
    if not symbols:
        return None
    for symbol in symbols:
        if symbol != "O":
            return symbol
    return symbols[0]


def _mock_parse_substitute(
    lowered: str, source_value: str
) -> tuple[dict[str, Any], str] | None:
    """Best-effort substitution op from "replace X with Y" / "dope with Y".

    Returns ``(op, change note)`` or None when the request cannot be resolved.
    """
    match = _REFINE_SUBSTITUTE_RE.search(lowered)
    if match:
        from_el = _element_from_word(match.group(1))
        to_el = _element_from_word(match.group(2))
        segment = lowered[: match.start(2)]
    else:
        doped = _REFINE_DOPED_WITH_RE.search(lowered)
        if doped is not None:
            to_el = _element_from_word(doped.group(1))
        elif "with" not in lowered and " by " not in lowered:
            # "substitute 10% niobium" — amount first, no "with/by" phrase
            amount_first = _REFINE_SUBSTITUTE_AMOUNT_RE.search(lowered)
            to_el = _element_from_word(amount_first.group(1)) if amount_first else None
        else:
            to_el = None
        from_el = None
        segment = lowered
    if from_el is None and to_el is not None:
        from_el = _cation_of(source_value)
    if from_el is None or to_el is None or from_el == to_el:
        return None
    percent = _REFINE_PERCENT_RE.search(segment)
    if percent is None:
        percent = _REFINE_PERCENT_RE.search(lowered)
    op: dict[str, Any]
    if percent is not None:
        fraction = float(percent.group(1)) / 100.0
        if not 0 < fraction <= 1:
            return None
        op = {"op": "substitute", "from_el": from_el, "to_el": to_el, "fraction": fraction}
        note = f"added substitution {from_el}->{to_el} (fraction {fraction:g})"
    else:
        digit = re.search(r"\b(\d+)\b", segment)
        count = int(digit.group(1)) if digit else 1
        op = {"op": "substitute", "from_el": from_el, "to_el": to_el, "count": max(count, 1)}
        note = f"added substitution {from_el}->{to_el} x{max(count, 1)}"
    return op, note


def _refine_clarifying(
    previous_intent: Intent, question: str, confidence: float
) -> Intent:
    """The previous intent, kept intact, with a clarifying question attached.

    Returning the previous intent (never a placeholder) means the client can keep
    the session alive: the clarifying payload is answered, not built.
    """
    data = previous_intent.model_dump(mode="json")
    data["clarifying_question"] = question
    data["confidence"] = confidence
    return Intent.model_validate(data)


_DIFFERENT_MATERIAL_QUESTION = (
    "That sounds like a different material — please start a new chat to build it."
)
_UNPARSEABLE_QUESTION = "I couldn't tell what to change — could you rephrase?"
_INAPPLICABLE_QUESTION = "That change doesn't fit the current material — could you rephrase?"


def _mock_refine(text: str, previous_intent: Intent) -> tuple[Intent, list[str]]:
    """DEV_MOCK refinement (Task 5): deterministic, offline, best-effort.

    Semantics (mirroring the "Refinement mode" prompt rules):
    * a different material / new chat -> clarifying "start a new chat" (0.3);
    * a new ``NxNxN`` supercell, strain or slab REPLACES the existing op of that
      type (appended when there is none); unspecified slab parameters are kept;
    * "add <defect>" APPENDS a vacancy / interstitial / substitution op;
    * "remove <defect>" DELETES the matching ops;
    * "reroll" changes nothing but reports ``"rerolled defect placement"`` (the
      client mints a new seed; the backend never moves defect sites here);
    * nothing applicable -> clarifying "could you rephrase?" (0.4);
    * any applied change -> confidence 0.9.

    Works on a deep copy (``model_dump``) of the previous intent, so the input is
    never mutated; the final dict is re-validated as an :class:`Intent`. If the
    requested change cannot apply (e.g. a supercell on a molecule), the result is
    a clarifying question rather than an invalid intent.
    """
    lowered = text.lower()
    source = previous_intent.source

    other = _refine_names_different_material(text, source.value)
    if other is not None:
        log.info("mock refine: %r targets a different material", other)
        return _refine_clarifying(previous_intent, _DIFFERENT_MATERIAL_QUESTION, 0.3), []

    data = previous_intent.model_dump(mode="json")
    ops: list[dict[str, Any]] = data["operations"]
    changes: list[str] = []
    is_molecule = data["source"]["kind"] == "molecule"

    # --- supercell: replace or append ------------------------------------------
    super_match = _REFINE_SUPERCELL_RE.search(text)
    if super_match is not None and not is_molecule:
        scaling = [int(super_match.group(i)) for i in (1, 2, 3)]
        new_op: dict[str, Any] = {"op": "supercell", "scaling": scaling}
        index = _find_op(ops, "supercell")
        if index is None:
            # default op order: supercell ahead of slab / defects / strain
            _insert_before(
                ops,
                new_op,
                ("slab", "substitute", "vacancy", "interstitial", "strain", "perturb"),
            )
            changes.append(f"supercell {'x'.join(str(s) for s in scaling)} added")
        else:
            old_label = _supercell_label(ops[index])
            ops[index] = new_op
            changes.append(
                f"supercell {'x'.join(str(s) for s in scaling)} replaces {old_label}"
            )

    # --- strain: replace or append ----------------------------------------------
    if "strain" in lowered and not is_molecule:
        percent_match = _REFINE_PERCENT_RE.search(lowered)
        value = float(percent_match.group(1)) if percent_match else 2.0
        if "hydrostatic" in lowered or "isotropic" in lowered:
            percent = [value, value, value]
        elif "along c" in lowered or "along the c" in lowered:
            percent = [0.0, 0.0, value]
        else:
            percent = [value, value, 0.0]
        new_op = {"op": "strain", "percent": percent}
        index = _find_op(ops, "strain")
        if index is None:
            ops.append(new_op)
            changes.append(f"strain {_strain_label(new_op)} added")
        else:
            old_label = _strain_label(ops[index])
            ops[index] = new_op
            changes.append(f"strain {_strain_label(new_op)} replaces {old_label}")

    # --- slab: replace or append (keep unspecified parameters) -------------------
    if ("slab" in lowered or "surface" in lowered) and not is_molecule:
        index = _find_op(ops, "slab")
        if index is not None:
            slab = dict(ops[index])
            slab.pop("op", None)
            action = "replaces the previous slab"
        else:
            slab = {"miller": [1, 0, 1], "min_thickness_ang": 12.0, "vacuum_ang": 15.0}
            action = "added"
        miller = (
            _REFINE_MILLER_PAREN_RE.search(text)
            or _REFINE_MILLER_CUE_RE.search(text)
        )
        if miller is not None:
            slab["miller"] = [int(miller.group(i)) for i in (1, 2, 3)]
        thickness = _REFINE_THICKNESS_RE.search(lowered)
        if thickness is not None:
            slab["min_thickness_ang"] = float(thickness.group(1))
        vacuum = _REFINE_VACUUM_RE.search(lowered)
        if vacuum is not None:
            slab["vacuum_ang"] = float(vacuum.group(1))
        new_op = {"op": "slab", **slab}
        label = f"slab ({' '.join(str(i) for i in new_op['miller'])})"
        if index is None:
            # default op order: slab after supercell, ahead of defects / strain
            _insert_before(
                ops, new_op, ("substitute", "vacancy", "interstitial", "strain", "perturb")
            )
            changes.append(f"{label} {action}")
        else:
            ops[index] = new_op
            changes.append(f"{label} {action}")

    # --- remove: delete matching operations (before "add" so combined requests
    # --- like "remove the vacancy and add a sulfur vacancy" apply in text order) --
    if "remove" in lowered and "vacanc" in lowered:
        element, _count = _defect_params(
            lowered, "vacanc", default_element=None, after_word="remove"
        )
        kept = [
            op
            for op in ops
            if not (
                op.get("op") == "vacancy"
                and (element is None or op.get("element") == element)
            )
        ]
        removed = len(ops) - len(kept)
        if removed:
            ops[:] = kept
            changes.append(
                f"removed {removed} vacancy operation"
                f"{'s' if removed > 1 else ''}"
                + (f" ({element})" if element else "")
            )

    # --- add: append defect operations -------------------------------------------
    if not is_molecule:
        if "add" in lowered and "vacanc" in lowered:
            element, count = _defect_params(
                lowered, "vacanc", default_element="O", after_word="add"
            )
            _insert_defect(ops, {"op": "vacancy", "element": element, "count": count})
            changes.append(f"added vacancy: {count} {element}")
        if "add" in lowered and "interstiti" in lowered:
            element, count = _defect_params(
                lowered, "interstiti", default_element="Li", after_word="add"
            )
            _insert_defect(ops, {"op": "interstitial", "element": element, "count": count})
            changes.append(f"added interstitial: {count} {element}")
        # "replace X with Y" / "dope with Y" with or without a leading "add";
        # never on a removal request
        if "remove" not in lowered and (
            "substitut" in lowered or "dop" in lowered or "replace" in lowered
        ):
            substitution = _mock_parse_substitute(lowered, source.value)
            if substitution is not None:
                _insert_defect(ops, substitution[0])
                changes.append(substitution[1])

    # --- reroll: intent unchanged, new seed is client-side ------------------------
    if "reroll" in lowered:
        changes.append("rerolled defect placement")

    if not changes:
        return _refine_clarifying(previous_intent, _UNPARSEABLE_QUESTION, 0.4), []

    data["confidence"] = 0.9
    data["clarifying_question"] = None
    try:
        return Intent.model_validate(data), changes
    except ValidationError as exc:
        log.warning("mock refine produced an invalid intent: %s", exc)
        return _refine_clarifying(previous_intent, _INAPPLICABLE_QUESTION, 0.4), []


# --------------------------------------------------------------------------------------
# DEV_MOCK: deterministic v2 refinement (SPEC_STRUCTURES_V2.md §4) — no network
# --------------------------------------------------------------------------------------

#: First floating-point number in a gap request ("increase the gap ... to 3.5 A").
_REFINE_V2_FLOAT_RE = re.compile(r"(\d+(?:\.\d+)?)")
#: "replace <component-id> with <material>", case-insensitive so "Replace g
#: with graphene" matches while the captured material keeps its original case.
_REFINE_V2_REPLACE_RE = re.compile(r"replace\s+(\w+)\s+with\s+(\S+)", re.IGNORECASE)


def _refine_clarifying_v2(
    previous_intent: IntentV2, question: str, confidence: float
) -> IntentV2:
    """The previous IntentV2, kept intact, with a clarifying question attached.

    Same contract as :func:`_refine_clarifying` for v2: the client keeps the
    session alive and answers the question instead of building.
    """
    data = previous_intent.model_dump(mode="json")
    data["clarifying_question"] = question
    data["confidence"] = confidence
    return IntentV2.model_validate(data)


def _mock_refine_v2(text: str, previous_intent: IntentV2) -> tuple[IntentV2, list[str]]:
    """DEV_MOCK refinement of an :class:`IntentV2` — deterministic, offline.

    v2 requests address components by id, so the deterministic rules differ
    from the v1 ones (:func:`_mock_refine`):

    * a different material / new chat phrase, or a request that names a
      material which is not one of the current components (and is not a
      component replacement or addition) -> clarifying "start a new chat"
      (previous intent kept, confidence 0.3);
    * gap editing: "increase the gap between g and m to 3.5 A" sets
      ``stack.interfaces[].gap_A`` — the interface whose two component ids both
      appear in the text, or the only interface when the stack has exactly one;
    * component replacement: "replace g with graphene" sets that component's
      ``source.value`` (punctuation stripped);
    * nothing applicable -> clarifying "could you rephrase?" (previous intent
      kept, confidence 0.4);
    * any applied change -> confidence 0.9, clarifying_question null.

    Works on a deep copy (``model_dump``) of the previous intent; the input is
    never mutated and the final dict is re-validated as an :class:`IntentV2`.
    """
    lowered = text.lower()

    if any(phrase in lowered for phrase in _DIFFERENT_MATERIAL_PHRASES):
        log.info("mock refine v2: request targets a different material")
        return (
            _refine_clarifying_v2(previous_intent, _DIFFERENT_MATERIAL_QUESTION, 0.3),
            [],
        )

    # --- new material named (not a replacement / addition) -> new chat ----------
    # Only when the request is neither a component replacement ("replace ...")
    # nor an addition ("add ..."): those legitimately name other materials.
    if "replace" not in lowered and "add" not in lowered:
        component_values = {
            str(component.source.value).strip().lower()
            for component in previous_intent.components
        }
        component_symbols = {
            symbol
            for component in previous_intent.components
            for symbol, _count in _FORMULA_TOKEN_RE.findall(
                re.sub(r"\s+", "", str(component.source.value).strip())
            )
            if symbol in ELEMENTS
        }
        for name, formula in _MATERIAL_NAME_TO_FORMULA.items():
            if (
                re.search(r"\b" + re.escape(name) + r"\b", lowered) is not None
                and name not in component_values
                and formula.lower() not in component_values
            ):
                log.info("mock refine v2: request names a new material (%s)", name)
                return (
                    _refine_clarifying_v2(
                        previous_intent, _DIFFERENT_MATERIAL_QUESTION, 0.3
                    ),
                    [],
                )
        for word in _formula_words_in(text):
            word_symbols = {
                symbol
                for symbol, _count in _FORMULA_TOKEN_RE.findall(word)
                if symbol in ELEMENTS
            }
            if (
                len(word_symbols) >= 2
                and not word_symbols <= component_symbols
                and word.lower() not in component_values
            ):
                log.info("mock refine v2: request names a new material (%s)", word)
                return (
                    _refine_clarifying_v2(
                        previous_intent, _DIFFERENT_MATERIAL_QUESTION, 0.3
                    ),
                    [],
                )

    data = previous_intent.model_dump(mode="json")
    changes: list[str] = []

    # --- gap editing: set the interface separation ------------------------------
    if "gap" in lowered and data.get("stack") is not None:
        # Prefer a number explicitly introduced by "to" (avoids grabbing digits
        # that belong to component names such as "MoS2"); otherwise take the
        # first standalone float after "gap".
        gap_at = lowered.find("gap")
        value_match = re.search(r"\bto\s+(\d+(?:\.\d+)?)", lowered[gap_at:])
        if value_match is None:
            value_match = re.search(
                r"(?<![A-Za-z])(\d+(?:\.\d+)?)(?![A-Za-z])", lowered[gap_at:]
            )
        if value_match is None:
            value_match = re.search(
                r"(?<![A-Za-z])(\d+(?:\.\d+)?)(?![A-Za-z])", lowered
            )
        if value_match is not None:
            value = float(value_match.group(1))
            interfaces = data["stack"].get("interfaces") or []
            target = None
            for interface in interfaces:
                if all(cid in lowered for cid in interface["between"]):
                    target = interface
                    break
            if target is None and len(interfaces) == 1:
                target = interfaces[0]
            if target is not None:
                target["gap_A"] = value
                if (
                    len(interfaces) == 1
                    and not all(cid in lowered for cid in target["between"])
                ):
                    changes.append(f"interface gap set to {value:g} A")
                else:
                    a, b = target["between"]
                    changes.append(f"gap between {a} and {b} set to {value:g} A")

    # --- component replacement: set one component's source ----------------------
    replace_match = _REFINE_V2_REPLACE_RE.search(text)
    if replace_match is not None:
        cid = replace_match.group(1)
        material = replace_match.group(2).strip(".,;:!?()[]\"'")
        for component in data["components"]:
            if component["id"].lower() == cid.lower():
                component["source"]["value"] = material
                changes.append(f"component {cid} replaced with {material}")
                break

    if not changes:
        return (
            _refine_clarifying_v2(previous_intent, _UNPARSEABLE_QUESTION, 0.4),
            [],
        )

    data["confidence"] = 0.9
    data["clarifying_question"] = None
    try:
        return IntentV2.model_validate(data), changes
    except ValidationError as exc:
        log.warning("mock refine v2 produced an invalid intent: %s", exc)
        return _refine_clarifying_v2(previous_intent, _INAPPLICABLE_QUESTION, 0.4), []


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
    "VOYAGER_BASE_URL",
    "VOYAGER_MODEL",
    "VOYAGER_REASONING_EFFORT",
    "LLMError",
    "diagnostics_chat",
    "interpret",
    "narrate",
    "refine",
]
