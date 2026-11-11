# Task 11a: extract_layers (geom only; do NOT open or edit builder.py)
Read SPEC section 3 and tasks/task11.md item 1. Implement geom.extract_layers(structure, n=1, start=None, vacuum=20.0) in backend/app/geom/layers.py using the existing geom functions (bonded_components, layer_stats, layer_normal, measure_vacuum). Put tests in backend/tests/test_geom_extract.py using the task 10 fixtures. Keep builder.py out of your context.
Acceptance (literal numbers, do not compute expectations from the code):
- 2H-MoS2 bulk, n=1: 3 atoms (1 Mo, 2 S), a between 3.10 and 3.22, 1 layer, thickness 3.0 to 3.3. n=2: 6 atoms, 2 layers. A 4x4x1 supercell of the monolayer: 48 atoms, still 1 layer, same vacuum.
- Graphite n=1: 2 atoms, a 2.46 plus or minus 0.05, flat. Bi2Se3 n=1: 5 atoms (2 Bi, 3 Se). Black P n=1: 4 atoms, normal rotated to z, a about 3.3 and b about 4.6.
- Requested vacuum 15 gives measured vacuum at least 15 and never above the cell height.
- The layer normal is perpendicular to the in-plane lattice vectors (dot product below 1e-6) on every 2D fixture.
- Mutation: one atom pushed 3 A off its layer breaks layer integrity.
Run: cd backend && DEV_MOCK=1 ../.venv/bin/pytest -q. Report files changed, the final pytest line, and the measured numbers per case.
