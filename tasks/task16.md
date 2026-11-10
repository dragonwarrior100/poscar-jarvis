# Task 16: heterostructure assembly (needs tasks 11 to 13)
Read SPEC sections 2 and 4.
1. match_lattices(A, B, max_strain_pct, max_atoms, strain_on): enumerate integer 2x2 supercell matrices for A and B (bounded), compute the strain needed to map B's cell onto A's by polar decomposition, rank by max strain then atom count, honour the time budget. The user chooses which components absorb the strain (default: the softer or the user-named one). Report strain per component. Above the limit, return the best candidate with W101 or ask.
2. assemble_stack(components, order, interfaces, vacuum): put components in order along z using each interface's gap (plane to plane; default 3.3 A; "auto" means the nearest cross-interface atom distance at least 0.85 x vdW sum), lateral shift in fractional coordinates, optional twist (search commensurate angles with the same matcher), and a vacuum slab at the top and bottom. Respect each component's periodic flags.
3. Stacking presets by name (AA, AB, AA', 2H, 3R) as lateral shifts.
4. Bulk or metal component mixed in: if a component is a slab or bulk block, it keeps its own thickness and termination.
5. Return per-interface measured gap, strain, mismatch and the final atom count. Cache matching results.
Acceptance tests: graphene on h-BN 1x1: 4 atoms, strain about 2 percent split according to strain_on; MoS2 on WS2 (nearly matched): 6 atoms, strain under 1 percent; MoS2 and graphene needs a supercell search and respects max_atoms; three-layer stack with explicit gaps 3.3 and 3.6 measures exactly those gaps; twist 21.8 degrees on a bilayer finds the commensurate cell; mutation test: a gap of 1.5 A fires W104 and E001 where atoms overlap.

Standard footer: do not loosen or delete golden tests; if one fails, stop and tell the user. Run: cd backend && DEV_MOCK=1 ../.venv/bin/pytest -q (and cd frontend && npm run build for UI tasks). Any new dependency goes in backend/pyproject.toml. Report files changed, test count, and the output.
