# Task 12c: use the checks in narration and the API (needs 12b)
Read tasks/task12_design.md. The narration (backend/prompts/narrate.md and the code that fills it) reads numbers only from BuildOutput.checks and the measured facts, never from the LLM intent; checks are included in the stream "done" event and in /api/jobs results. Add tests: a build with a W103 and a W106 produces a narration that mentions the dipole advice and the estimated lattice using only values from the checks. The frontend badges wait for task 21.

Standard footer: do not loosen or delete golden tests; if one fails, stop and tell the user. Run: cd backend && DEV_MOCK=1 ../.venv/bin/pytest -q. Any new dependency goes in backend/pyproject.toml. Report files changed, test count, and the output.
