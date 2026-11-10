# Task 1: fix duplicate assumptions

File: backend/app/main.py, function _make_build_result.
The assumptions list is built from the intent's assumptions plus the build output's assumptions. builder.build() already puts the intent's assumptions into the build output, so they appear twice.

Do this:
1. Use only the build output's assumptions.
2. Add a helper named _dedupe_preserve_order (remove duplicates, keep order, use dict.fromkeys) and apply it to both the assumptions list and the warnings list.
3. In backend/tests/test_api.py add test_generate_anatase_assumptions_are_not_duplicated. It posts the text "3x3x1 supercell of anatase TiO2 with one oxygen vacancy" to /api/generate using the same client the other tests use, asserts status 200, a non-empty assumptions list, and no duplicates in assumptions or warnings.
4. Do not edit any existing test.
5. Run: cd backend && DEV_MOCK=1 ../.venv/bin/pytest -q. Expect 348 passed.
6. Report the files changed and the pytest output.
