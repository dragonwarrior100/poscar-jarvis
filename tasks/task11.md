# Task 11: true monolayers, bilayers and N-layers from any bulk (needs task10)
Read SPEC sections 2, 3 and 7. Implement extract_layers in backend/app/geom/layers.py and wire it into builder.py.
1. extract_layers(structure, n=1, start=None, vacuum=20.0): pick n consecutive layers along the stacking direction, rebuild the 2D cell from the layer's own in-plane translation lattice (Gauss-reduced), put the normal along z, set c = stack thickness + vacuum, keep the original stacking between the chosen layers. Return the structure plus measured facts.
2. Builder: when the request is monolayer, bilayer or N-layer (or the name is graphene), resolve the bulk source, then call extract_layers. If the source is already one 2D layer, just set the vacuum. If the structure has no layered component, return a clarifying question suggesting a slab. Bare formulas without "monolayer" stay bulk.
3. Report measured facts: layers, atoms, a, b, gamma, thickness, vacuum.
4. Supercells of the extracted layer must keep one layer and the same vacuum.
Acceptance tests (using task10 fixtures):
- MoS2 bulk with n=1: 3 atoms (1 Mo, 2 S), a between 3.10 and 3.22, 1 layer. n=2: 6 atoms, 2 layers. 4x4x1 supercell of the monolayer: 48 atoms (16 Mo, 32 S).
- THE REGRESSION: the builder given a 6-atom WS2-like bulk cell and the request "monolayer of WS2" must return 3 atoms. "4x4x1 monolayer of WS2" must return 48.
- Graphite to graphene: 2 atoms, a 2.46 plus or minus 0.05, flat. Bi2Se3: 1 quintuple layer = 5 atoms (2 Bi, 3 Se). Black P: 4 atoms, normal rotated to z, a about 3.3 and b about 4.6.
- Vacuum requested 15 gives measured at least 15 and never more than the cell height.
- Mutation: an extracted layer with one atom pushed far from the rest triggers E003.

Standard footer: do not loosen or delete golden tests; if one fails, stop and tell the user. Run: cd backend && DEV_MOCK=1 ../.venv/bin/pytest -q (and cd frontend && npm run build for UI tasks). Any new dependency goes in backend/pyproject.toml. Report files changed, test count, and the output.
