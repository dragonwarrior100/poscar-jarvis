# Task 3: measured facts and clarifying questions
1. Assumptions and the narration must report MEASURED facts (actual vacuum, layer count, atom count, lattice) computed from the final structure, never copied from the LLM intent. If intent and measurement disagree, the measured value wins and a warning is added.
2. A request that refers to missing context ("the earlier structure", "like before") or is underspecified must return a clarifying question, not a guess. Add this rule and two worked examples to prompts/interpret.md. Enforce confidence below 0.6 => clarifying question in code.
3. Add tests for both. Do not loosen existing tests. Run DEV_MOCK=1 ../.venv/bin/pytest -q from backend/ and report the output.
