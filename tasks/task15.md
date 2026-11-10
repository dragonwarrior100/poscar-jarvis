# Task 15: nanoribbons, flakes and edges (needs task13)
Read SPEC section 2.
1. make_ribbon(layer, direction, width, edge_type, termination, vacuum_side): cut along a lattice direction of a 2D layer. For hexagonal lattices support zigzag and armchair by name; for others a direction given as lattice indices. Width in unit-cell rows or Angstrom. The cell is periodic along the ribbon and has vacuum in the other in-plane direction and along the normal. Termination: bare, H, or a given element, placed at the correct bond length along the dangling-bond direction.
2. make_flake(layer, shape, size): finite cluster (hexagon, triangle, rectangle) with vacuum on all non-periodic sides.
3. select(structure, edge=True): label under-coordinated atoms by comparing coordination with the bulk value from the bond graph. Selection results are available to passivation and substitution (doping an edge site).
4. A ribbon on a periodic sheet is allowed: the sheet keeps periodic in-plane, the ribbon sits in part of the cell. Record each component's footprint.
5. The checker must treat the ribbon as periodic in one direction only; E002 applies to the other two.
Acceptance tests: graphene zigzag ribbon width 4 gives the expected atom count (8 carbons per cell for 4 zigzag chains) before termination, double with H passivation adds 2 H per cell edge pair; armchair width 5 has 10 carbons; E002 fires when the lateral vacuum is 3 A; edge selection finds only boundary atoms (none in the interior of a wide ribbon).

Standard footer: do not loosen or delete golden tests; if one fails, stop and tell the user. Run: cd backend && DEV_MOCK=1 ../.venv/bin/pytest -q (and cd frontend && npm run build for UI tasks). Any new dependency goes in backend/pyproject.toml. Report files changed, test count, and the output.
