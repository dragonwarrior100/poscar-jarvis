# Task 11c: split builder.py into smaller modules (pure refactor, run after task 11b)
Goal: builder.py is about 1300 lines, which wastes agent context in every later task. Split it with NO behavior change.
Rules:
1. Do not change any test file. Every existing test must pass unchanged. The public import path stays: everything that is currently importable from app.builder must still be importable from app.builder (re-export it).
2. Do not read the whole file at once. Use grep -n "^def \|^class \|^_[A-Z_]* =" to list the structure, then move groups of functions with sed -n ranges.
3. Target layout under backend/app/builder/ (a package; app/builder.py becomes app/builder/__init__.py that re-exports): cell_ops.py (conventional, primitive, supercell, strain, perturb), slab_ops.py (slab generation), defect_ops.py (substitute, vacancy, interstitial), molecule_ops.py (box_molecule), resolve.py (resolve_source and prototype fallback), facts.py (measured facts and warnings), build.py (build and apply_operation). Keep each file under about 350 lines.
4. Move code in small steps. After EACH module is moved, run the full suite; stop at the first failure and fix the import, not the test.
5. Do not rename functions, change signatures or edit logic. If something looks like a bug, write it in a note file tasks/refactor_notes.md and leave it.
6. Finish by running the full suite (the count must equal the count before you started) and print the line count of each new file.
Report files created, the before and after test counts, and the line counts.
