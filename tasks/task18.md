# Task 18: molecules and orientation/site search (needs task 12)
1. Molecule source: ASE g2 collection plus a small YAML library (O2, N2, H2, H2O, CO, CO2, NH3, CH4, NO, Li, Na, K as atoms) and user XYZ text. Keep the molecule's internal geometry fixed.
2. place_molecule(host, molecule, target, orientation, site, height, candidates, seed): sample orientations (Fibonacci sphere for the axis plus rotations about it, or named: flat, upright, along a lattice direction), find in-plane sites (top, bridge, hollow from the host's atoms and Voronoi vertices projected on the plane), and place the molecule at a start height. Reject placements where any atom pair is closer than 0.75 x vdW sum; rank the rest by the smallest clearance margin and by whether the molecule fits. Return the top N candidates with a seed each.
3. Supercell choice: coverage is given as molecules per cell or per formula unit; otherwise choose the smallest supercell in which the distance from the molecule to its own periodic image is at least 5 A.
4. Checks: W105 when internal bond lengths change, W107 for O2 (triplet), E001 for overlaps.
Acceptance tests: O2 above graphene gives N distinct candidates, all with clearance at least the threshold; O2 bond length equals the library value within 0.01 A in every candidate; the same seed gives the same candidates; a deliberately buried placement fires E001; coverage 1 per 4x4 gives the right supercell.

Standard footer: do not loosen or delete golden tests; if one fails, stop and tell the user. Run: cd backend && DEV_MOCK=1 ../.venv/bin/pytest -q (and cd frontend && npm run build for UI tasks). Any new dependency goes in backend/pyproject.toml. Report files changed, test count, and the output.

## Cell size default
When no supercell is given, use the smallest cell with molecule-to-own-image distance at least 5 A (point defects and single adsorbates: 10 A), reduced and not skewed. Report the choice. A single S vacancy in MoS2 must pick 4x4 (48 atoms).
