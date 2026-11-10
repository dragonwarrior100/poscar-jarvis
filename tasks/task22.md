# Task 22: golden suite and eval sweep (after the tasks above)
1. Build a golden suite file backend/tests/golden.yaml: one row per must-have material in SPEC section 7 and each structure type in section 2: request text, expected atom count, expected layers, a range within 3 percent from SPEC section 8, expected check codes (none for a clean build). Tests read the file; they must never be edited without asking the user.
2. Extend backend/tests/eval_prompts.yaml with 80 or more natural requests covering every family and type (phrasing variants, typos, units like nm, vague requests that must become clarifying questions) and mark the expected intent. Run it in mock mode now; it runs against the real model in the cluster through the existing eval Job.
3. Add a mutation test for every check code in the SPEC table that is not already covered.
4. Report which golden rows fail and why; do not weaken them.

Standard footer: do not loosen or delete golden tests; if one fails, stop and tell the user. Run: cd backend && DEV_MOCK=1 ../.venv/bin/pytest -q (and cd frontend && npm run build for UI tasks). Any new dependency goes in backend/pyproject.toml. Report files changed, test count, and the output.
