# Task 10: measuring foundation (fixes the wrong layer count and vacuum)
Read SPEC section 3. Create backend/app/geom/ (bonding.py, vacuum.py, layers.py) and tests.
1. scripts/make_fixtures.py builds test structures with Structure.from_spacegroup and saves them to backend/tests/fixtures/: 2H-MoS2 (P6_3/mmc, a 3.16, c 12.29, Mo at 1/3 2/3 1/4, S at 1/3 2/3 0.621; 6 atoms); graphite (P6_3/mmc, a 2.464, c 6.711, C at 0 0 1/4 and 1/3 2/3 1/4; 4 atoms); Bi2Se3 (R-3m hexagonal setting, a 4.138, c 28.64, Bi at 0 0 0.4008, Se at 0 0 0 and 0 0 0.2117; 15 atoms); black phosphorus (Cmce, a 3.3136, b 10.478, c 4.3763, P at 0 0.1017 0.0806; 8 atoms; layers stack along b, not c). If a count differs, fix the setting, not the expectation.
2. Implement bonded_components, layer_normal, measure_vacuum, layer_stats and image_distances exactly as in SPEC section 3. Verify the pymatgen dimensionality API in the installed version first.
3. Replace the old layer-count and vacuum code in validate.py and anywhere else with these functions, and delete the old helpers.
Acceptance tests:
- 2H-MoS2 bulk: 2 layers (two dimensionality-2 components); each 3 atoms; thickness 3.0 to 3.3 A.
- graphite: 2 layers of 2 atoms. Bi2Se3 hexagonal cell: 3 quintuple layers of 5 atoms. Black P: 2 layers of 4 atoms with the normal along b.
- A hand-built MoS2 monolayer with 30 A of vacuum: 1 layer, vacuum about 30 minus thickness, never above the cell height.
- measure_vacuum asserts on a deliberately wrong input; it can never return more than the cell height along the normal.
- image_distances: a monolayer with 3 A of vacuum reports a small distance; with 20 A a large one; periodic directions are ignored.
- Mutation tests: move one S atom into the Mo plane (overlap found); halve the vacuum (image distance drops); merge two layers (layer count changes).

Standard footer: do not loosen or delete golden tests; if one fails, stop and tell the user. Run: cd backend && DEV_MOCK=1 ../.venv/bin/pytest -q (and cd frontend && npm run build for UI tasks). Any new dependency goes in backend/pyproject.toml. Report files changed, test count, and the output.
