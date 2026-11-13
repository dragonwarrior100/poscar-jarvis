# Task 12b: warnings and DFT hints (needs 12a)
Read tasks/task12_design.md. Implement E006, W101 to W107 and I201 in run_checks, including the real W103 (replace the stub from 12a). New mutation tests in backend/tests/test_checks.py, one per code, exactly as listed in the design. Existing tests must pass with no edits.

Standard footer: do not loosen or delete golden tests; if one fails, stop and tell the user. Run: cd backend && DEV_MOCK=1 ../.venv/bin/pytest -q. Any new dependency goes in backend/pyproject.toml. Report files changed, test count, and the output.
