# Task 13: intent schema v2 and refinement by component id (needs task12)
Read SPEC section 4. Keep v1 requests working.
1. Add Pydantic models for components, stack, interfaces, placements, alloys, checks, as in the SPEC JSON. schema_version 2. v1 intents are converted to v2 internally or handled by the old path.
2. Rewrite prompts/interpret.md for v2: the component and stack model, 12 or more worked examples (monolayer, bilayer with named stacking, three-layer heterostructure with a metal substrate, nanoribbon, Janus, intercalated molecule, SQS alloy batch, a vague request that must become a clarifying question). The LLM never outputs coordinates.
3. Refinement (/api/refine and the stream variant): the previous v2 intent is passed in; the LLM returns the full updated intent plus a changes list. Edits address components and interfaces by id ("increase the gap between g and m to 3.5 A", "replace m with WSe2"). A new material name means a clarifying question suggesting NEW CHAT, as now.
4. Mock-mode canned intents for the new example prompts so everything is testable offline.
5. Builder dispatch: an intent with components goes to the v2 pipeline; unfinished constructors return a clear "not implemented yet" clarifying message, never a guess.
Acceptance tests: schema round-trips; invalid component references are rejected with a clear message; refinement changes only the addressed component; v1 tests still pass unchanged.

Standard footer: do not loosen or delete golden tests; if one fails, stop and tell the user. Run: cd backend && DEV_MOCK=1 ../.venv/bin/pytest -q (and cd frontend && npm run build for UI tasks). Any new dependency goes in backend/pyproject.toml. Report files changed, test count, and the output.
