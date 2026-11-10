"""Evaluation harness for interpret prompts (AGENTS.md Phase 4).

Loads ``tests/eval_prompts.yaml`` and scores ``interpret`` outputs against expected intents.
Designed to run in the cluster as a one-off Job (`k8s/eval-job.yaml`).

Usage
-----
.. code-block:: bash

    cd backend
    python -m app.eval                       # default: threshold 0.9, ./tests/eval_prompts.yaml
    python -m app.eval --threshold 0.85      # lower threshold
    python -m app.eval --yaml path/to/eval.yaml
    python -m app.eval --json                # emit JSON summary for CI

Environment
-----------
* ``DEV_MOCK=1``: Uses the mock LLM (canned intents); no network, no secrets.
* Missing ``ASU_API_KEY`` in non-DEV_MOCK mode raises ``LLMError`` (counted as fail).

Exit code
---------
* 0 if aggregated score >= threshold.
* 1 otherwise (or on critical error).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

import yaml

from app.llm import DEV_MOCK, LLMError, interpret

log = logging.getLogger(__name__)

DEFAULT_YAML = Path(__file__).resolve().parent.parent / "tests" / "eval_prompts.yaml"
DEFAULT_THRESHOLD = 0.90


def load_prompts(path: Path) -> list[dict[str, Any]]:
    """Load YAML eval prompts; raise on parse error."""
    if not path.is_file():
        raise FileNotFoundError(f"eval prompts not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        raise RuntimeError(f"failed to parse YAML: {exc}") from exc

    if not isinstance(data, list):
        raise RuntimeError(f"YAML root must be a list, got {type(data).__name__}")
    if not data:
        raise RuntimeError("empty YAML (no prompts)")
    return data


def score_entry(entry: dict[str, Any], result: dict[str, Any]) -> tuple[float, list[str]]:
    """Score one eval entry. Returns (score_0_1, list_of_reasons)."""
    reasons: list[str] = []
    score = 0.0

    expected = entry.get("expected", {})
    actual = result.get("intent", {})
    if not actual:
        reasons.append("no intent in result")
        return 0.0, reasons

    # ----- source.kind ------------------------------------------------------------
    exp_kind = expected.get("source_kind")
    act_kind = actual.get("source", {}).get("kind")
    if exp_kind is not None:
        if act_kind != exp_kind:
            reasons.append(f"source.kind: expected {exp_kind}, got {act_kind}")
        else:
            score += 1.0
    else:
        # If not specified, don't penalize; count as half credit
        score += 0.5

    # ----- source.value -----------------------------------------------------------
    exp_value = expected.get("source_value")
    act_value = actual.get("source", {}).get("value")
    if exp_value is not None:
        if (act_value or "").lower() != exp_value.lower():
            reasons.append(f"source.value: expected {exp_value}, got {act_value}")
        else:
            score += 1.0
    else:
        score += 0.5

    # ----- polymorph_hint ---------------------------------------------------------
    exp_poly = expected.get("polymorph_hint")
    act_poly = actual.get("source", {}).get("polymorph_hint")
    if exp_poly is not None:
        if act_poly != exp_poly:
            reasons.append(f"polymorph_hint: expected {exp_poly}, got {act_poly}")
        else:
            score += 1.0
    else:
        score += 0.5

    # ----- cell -------------------------------------------------------------------
    exp_cell = expected.get("cell")
    act_cell = actual.get("cell")
    if exp_cell is not None:
        if act_cell != exp_cell:
            reasons.append(f"cell: expected {exp_cell}, got {act_cell}")
        else:
            score += 1.0
    else:
        score += 0.5

    # ----- operations count & content ---------------------------------------------
    exp_ops = expected.get("operations", [])
    act_ops = actual.get("operations", [])
    if len(act_ops) != len(exp_ops):
        reasons.append(f"operations count: expected {len(exp_ops)}, got {len(act_ops)}")
    else:
        score += 1.0  # count matches

    # Per-op scoring
    if len(exp_ops) == len(act_ops):
        for i, (act_op, exp_op) in enumerate(zip(act_ops, exp_ops)):
            op_score = 0.0
            op_reasons: list[str] = []

            # op field
            if act_op.get("op") != exp_op.get("op"):
                op_reasons.append(f"op #{i} op field mismatch")
            else:
                op_score += 0.5

            # Compare keys present in expected op
            exp_keys = {k: v for k, v in exp_op.items() if k != "op"}
            for key, exp_val in exp_keys.items():
                act_val = act_op.get(key)
                # For list comparisons, normalize if possible
                if isinstance(exp_val, list) and isinstance(act_val, list):
                    if exp_val == act_val:
                        op_score += 0.5
                    else:
                        op_reasons.append(f"op #{i}.{key}: expected {exp_val}, got {act_val}")
                elif act_val != exp_val:
                    op_reasons.append(f"op #{i}.{key}: expected {exp_val}, got {act_val}")
                else:
                    op_score += 0.5

            if op_reasons:
                reasons.append(f"operation {i}: " + "; ".join(op_reasons))

            # Average op score (max 1.0)
            if exp_op:
                score += min(1.0, op_score / max(len(exp_keys) + 0.5, 1))

    # ----- clarifying_question ----------------------------------------------------
    exp_clar = expected.get("clarifying", False)
    act_clar = actual.get("clarifying_question") is not None
    if exp_clar:
        if not act_clar:
            reasons.append("expected clarifying_question but got none")
        else:
            score += 1.0
    else:
        if act_clar:
            reasons.append("unexpected clarifying_question")
        else:
            score += 1.0

    # ----- confidence -------------------------------------------------------------
    exp_min = expected.get("confidence_min", 0.0)
    act_conf = actual.get("confidence", 0.0)
    if act_conf < exp_min:
        reasons.append(f"confidence {act_conf:.2f} < {exp_min}")
    else:
        score += 1.0

    # Normalize to 0..1 (scale by max possible: ~12 items)
    max_possible = 12.0
    score = min(1.0, max(0.0, score / max_possible))
    return score, reasons


def run_eval(
    yaml_path: Path, threshold: float, emit_json: bool = False
) -> tuple[float, list[dict[str, Any]], list[dict[str, Any]]]:
    """Run evaluation and return (aggregated_score, per-entry results, failed list)."""
    prompts = load_prompts(yaml_path)
    results: list[dict[str, Any]] = []
    passed = 0
    failed_ids: list[dict[str, Any]] = []

    for entry in prompts:
        pid = entry.get("id", "<no id>")
        prompt = entry.get("prompt", "<no prompt>")
        log.info("eval: %s — %s", pid, prompt[:60])

        entry_result: dict[str, Any] = {
            "id": pid,
            "prompt": prompt,
            "pass": False,
            "score": 0.0,
            "reasons": [],
        }

        try:
            intent = interpret(prompt)
            # Build result dict that matches what we expect in score_entry
            result_dict = {
                "intent": intent.model_dump(mode="json"),
            }
        except LLMError as exc:
            entry_result["error"] = str(exc)
            log.warning("eval %s failed with LLMError: %s", pid, exc)
            # Score 0
            results.append(entry_result)
            failed_ids.append({"id": pid, "reason": "LLMError"})
            continue

        score, reasons = score_entry(entry, result_dict)
        entry_result["score"] = score
        entry_result["reasons"] = reasons
        entry_result["pass"] = score >= threshold

        results.append(entry_result)
        if entry_result["pass"]:
            passed += 1
        else:
            failed_ids.append({"id": pid, "score": score, "reasons": reasons})

    total = len(prompts)
    agg_score = passed / total if total else 0.0
    return agg_score, results, failed_ids


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Evaluate prompt interpretations against expected intents."
    )
    parser.add_argument(
        "--yaml",
        type=str,
        default=str(DEFAULT_YAML),
        help=f"Path to eval prompts YAML (default: {DEFAULT_YAML})",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"Pass threshold (default: {DEFAULT_THRESHOLD})",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON summary to stdout",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Show detailed logs",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    yaml_path = Path(args.yaml)
    if not yaml_path.is_absolute():
        # Try relative to cwd and relative to module
        candidates = [
            Path.cwd() / yaml_path,
            DEFAULT_YAML.parent / yaml_path.name,
            Path(__file__).resolve().parent.parent / yaml_path.name,
            yaml_path,
        ]
        for c in candidates:
            if c.is_file():
                yaml_path = c
                break
        else:
            print(f"ERROR: Could not find YAML file from candidates: {candidates}", file=sys.stderr)
            return 1

    if args.verbose:
        print(f"Using eval prompts: {yaml_path}", file=sys.stderr)

    try:
        agg_score, results, failed = run_eval(yaml_path, args.threshold, emit_json=args.json)
    except Exception as exc:  # noqa: BLE001
        print(f"CRITICAL: eval run failed: {exc}", file=sys.stderr)
        return 1

    # Human-readable summary
    total = len(results)
    passed_count = sum(1 for r in results if r.get("pass", False))
    print(f"\n=== Eval Summary ===", file=sys.stderr)
    print(f"Prompts: {total} | Passed: {passed_count} | Score: {agg_score:.1%}", file=sys.stderr)

    if failed:
        print("\n--- Failures ---", file=sys.stderr)
        for f in failed:
            pid = f.get("id", "<no id>")
            reason = f.get("reason") or f.get("reasons")
            print(f"  {pid}: {reason}", file=sys.stderr)

    if args.json:
        summary = {
            "total": total,
            "passed": passed_count,
            "score": agg_score,
            "threshold": args.threshold,
            "pass": agg_score >= args.threshold,
        }
        # Per-entry details as JSON lines
        for r in results:
            print(json.dumps(r))

        print(json.dumps(summary), file=sys.stderr)
    else:
        print(f"\nThreshold: {args.threshold:.0%}", file=sys.stderr)

    if agg_score >= args.threshold:
        print(f"PASS: Score {agg_score:.1%} >= threshold {args.threshold:.0%}", file=sys.stderr)
        return 0
    else:
        print(f"FAIL: Score {agg_score:.1%} < threshold {args.threshold:.0%}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
