# POSCAR-JARVIS structure engine v2: spec

Read this before working on any of tasks/task10.md to tasks/task22.md. AGENTS.md rules still apply.

## 0. What the deployed app got wrong
- "monolayer of WS2" returned mp-224 unchanged: 6 atoms, c = 12.978 A, P6_3/mmc. That is the BULK 2H cell (two layers), not a monolayer.
- The assumptions claimed "vacuum along c enforced by the builder", and the checker reported "6 layers, 29.33 A vacuum". Both numbers are impossible: the cell is 12.978 A tall, and 6 "layers" for 6 atoms means every atom was counted as a layer. The MEASURING code is wrong, not only the builder.
- Required fix: layers are found from BONDING (connected components of the periodic bond graph), never by clustering atom heights. Vacuum is measured along the true layer normal, in Angstrom, and can never exceed the cell height along that normal.

## 1. Principles
1. The LLM only describes intent. Geometry comes from deterministic code. Every fact shown in assumptions, narration or the UI is MEASURED from the final structure.
2. Generic machinery plus data. No per-material numbers in Python. Materials knowledge lives in YAML under backend/app/data/. Adding a material means a data entry plus a golden test, not new code.
3. Every constructor is a pure function: (inputs, seed) -> (Structure, facts, assumptions). Same inputs and seed give the same structure.
4. Every structure goes through the physicality checker (section 6). Errors block the result. Warnings travel with it.
5. All outputs are unrelaxed starting geometries. Say so wherever a lattice, gap or bond length was estimated.
6. Long searches (lattice matching, orientation search, SQS) have time budgets, stream progress events over the existing SSE endpoints, and return the best valid result found, with a note if the budget ran out.

## 2. Structure types
| Type | Periodic dims | Definition |
|---|---|---|
| bulk | 3 | 3D crystal |
| monolayer | 2 | exactly one bonded 2D component per cell, vacuum along the normal |
| bilayer | 2 | exactly two components; stacking named (AA, AB, 2H, 3R...) or given as a lateral shift; gap explicit or auto |
| N-layer | 2 | N components, same rules |
| slab | 2 | cut from bulk by Miller index; terminations enumerated; thickness in layers or A; symmetric or not; optional passivation and fixed layers |
| surface | 2 | a slab with a labelled top surface plus adsorbate, defect or intercalant components |
| nanoribbon | 1 | periodic along one in-plane axis, finite width, vacuum on the other two; edge type (zigzag, armchair, or a cut direction) and edge termination (bare, H, custom) |
| edge | selection | not a separate geometry: a label on under-coordinated atoms of a ribbon or flake, usable for passivation or doping |
| heterostructure | per component | ordered stack of components, each with its own periodic dims (a periodic sheet under a finite ribbon, for example) |
| substrate-supported | 2 | heterostructure whose bottom component is a slab with a defined termination, passivation and fixed layers |

Each component carries its own `periodic: [a, b, c]` flags, and the cell must have vacuum or separation along every non-periodic direction.

## 3. Geometry primitives (backend/app/geom/, pure functions, fully tested)
- `bonded_components(structure)`: periodic bond graph, then connected components, each with dimensionality 0 to 3, site ids, and layer normal for 2D components. Use pymatgen.analysis.dimensionality (get_structure_components, get_dimensionality_larsen) on a CrystalNN bonded structure. Verify function signatures against the pymatgen installed in .venv. Fall back to a covalent-radius cutoff (1.25 x sum of radii) with union-find that tracks cell translations when CrystalNN is too slow (over about 200 atoms).
- `layer_normal(component)`: unit Cartesian normal of a 2D component. It need NOT be along c (black phosphorus stacks along b).
- `measure_vacuum(structure, normal)`: project atoms onto the normal, treat the axis as periodic with period h = V / |a x b| (height of the cell along the normal), return the largest gap in Angstrom, including the wrap-around gap. Assert gap <= h.
- `layer_stats(structure)`: number of 2D layers, thickness of each (unwrapped through the bond graph), interlayer gaps (plane to plane, and nearest atom to atom).
- `image_distances(structure, periodic)`: smallest distance between any atom and a periodic image of any atom along displacements that cross a NON-periodic direction. This is the spurious-interaction check.
- `extract_layers(structure, n, start, vacuum)`: cut n consecutive layers from a bulk or layered structure and rebuild a 2D cell: in-plane vectors from the layer's own translation lattice (Gauss-reduced), c along the normal with height = stack thickness + vacuum, atoms placed from Cartesian coordinates, normal rotated to z.
- `stacking_registry` and `twist`: lateral shifts and in-plane rotations for building bilayers and stacks.

## 4. Intent v2 (backward compatible: v1 requests keep working)
```jsonc
{
  "schema_version": 2,
  "components": [
    {"id": "sub", "kind": "slab", "source": {"kind": "mp_id|formula|registry|prototype|molecule|xyz", "value": "Au"},
     "miller": [1,1,1], "n_layers": 4, "termination": "auto", "passivation": null,
     "fixed_bottom_layers": 2, "periodic": [true,true,false]},
    {"id": "g", "kind": "layer", "source": {"kind": "registry", "value": "graphene"}, "n_layers": 1},
    {"id": "m", "kind": "layer", "source": {"kind": "registry", "value": "MoS2", "phase": "1H"}, "n_layers": 1},
    {"id": "o2", "kind": "molecule", "source": {"kind": "molecule", "value": "O2"}, "orientation": "search", "site": "search"}
  ],
  "stack": {
    "order": ["sub", "g", "m"],
    "interfaces": [
      {"between": ["sub","g"], "gap_A": 3.3, "shift_frac": [0,0], "twist_deg": 0},
      {"between": ["g","m"], "gap_A": "auto", "shift_frac": "search", "twist_deg": 0}
    ],
    "match": {"max_strain_pct": 5, "max_atoms": 400, "strain_on": ["g"]},
    "vacuum_A": 20
  },
  "placements": [{"component": "o2", "into": {"interface": ["g","m"]}, "coverage": {"per_cell": 1}, "candidates": 5}],
  "alloys": [{"component": "m", "sublattice": {"element": "Mo"}, "species": {"Mo": 0.5, "W": 0.5},
              "mode": "sqs|random", "n_structures": 10, "seed_base": 100, "shells": 3}],
  "operations": [],
  "checks": {"min_image_distance_A": 10},
  "output": {},
  "assumptions": [], "clarifying_question": null, "confidence": 0.0
}
```
Components are addressed by `id`, so refinements can say "increase the gap between g and m to 3.5 A" or "replace m with WSe2" and edit only that part. The LLM never outputs coordinates.

## 5. Constructors (each pure, seeded, returns Structure + measured facts + assumptions)
from_source (Materials Project first, then registry template, then prototype, then analog substitution with a warning) / extract_layers / cleave_slab / passivate / make_ribbon / make_flake / substitute_plane (Janus) / functionalize (graphane, fluorographene) / assemble_stack / place_molecule / intercalate / alloy (random and SQS). Algorithms are in the task files.

## 6. Physicality checker v2
Every check returns {code, severity, message, measured, threshold, atoms}. The UI shows them and the narration reads them.
| Code | Severity | Check |
|---|---|---|
| E001 | error | atoms overlap (distance below 0.6 x sum of covalent radii) |
| E002 | error | periodic-image distance across a non-periodic direction below the limit (default 10 A, 15 A when polar or asymmetric) |
| E003 | error | an intended layer is not one connected 2D component, or intended layer count differs from measured |
| E004 | error | composition differs from the request |
| E005 | error | atom count above the limit, or degenerate cell |
| W101 | warning | strain above the limit, reported per component |
| W102 | warning | skewed cell (in-plane angle outside 30 to 150 degrees) |
| W103 | warning | polar or asymmetric slab: dipole correction advised (LDIPOL, IDIPOL = 3, DIPOL near the center of charge) |
| W104 | warning | interlayer distance below 0.75 x vdW sum (overlap) or above 1.4 x (detached) |
| W105 | warning | molecule bond lengths changed by more than 2 percent |
| W106 | warning | lattice, gap or geometry estimated and unrelaxed |
| W107 | warning | magnetic hint (O2 is a triplet; commonly magnetic 3d transition metals such as V, Cr, Mn, Fe, Co, Ni) |
| I201 | info | DFT hints: 1 k-point along vacuum directions, suggested DIPOL center, suggested MAGMOM |

Testing rule for the checker: MUTATION TESTS. Take a good structure, corrupt it (move an atom into a neighbour, shrink the vacuum, merge two layers, bend a molecule), and assert the specific code fires. Tests written only against the code that was just written have already let bugs through twice.

## 7. Material registry (data, backend/app/data/*.yaml)
One generic template per structural family with parameters, plus a list of entries that fill the parameters.
- Families: MX2 (phases 1H, 1T, 1T'), honeycomb (flat and buckled), puckered (phosphorene), MX monochalcogenides (X-M-M-X layers), quintuple layers (Bi2Se3 type), Bi2O2X, perovskite ABX3, rocksalt, zincblende, wurtzite, fcc/bcc/hcp, diamond, corundum, fluorite, quartz.
- Entry fields: id, aliases, family, mp hints (formula, spacegroup, layered true or false), phase, typical a (and c or thickness), `source: typical|mp`, and optional `derive` (Janus is a derived entry: take a base entry and substitute one plane).
- Resolution order: explicit user request, then Materials Project (prefer lowest energy above hull among entries matching polytype and dimensionality), then registry template, then analog substitution (estimated lattice, warned), then a clarifying question.
- Layered materials whose layers are held by electrostatics, not covalent bonds (Bi2O2Se), may be reported as 3D by bond-graph analysis. Their registry entry declares `cleave: {plane: [0,0,1], units: 1}` and extraction uses slab cleaving with a termination choice instead.
- Must-have entries: TMDs (MoS2, MoSe2, MoTe2, WS2, WSe2, WTe2), Janus TMDs (all six MoSSe-type pairs), h-BN, graphene, phosphorene, silicene, germanene, GaS, GaSe, GaTe, InS, InSe, InTe, Bi2O2S, Bi2O2Se, Bi2O2Te (plus mixed Se/Te), SnS2, SnSe2, HfS2, HfSe2, ZrS2, ZrSe2, PtS2, PtSe2, Bi2Se3, Bi2Te3, Sb2Te3, fluorographene, graphane, SiO2 (alpha and beta quartz), Al2O3, HfO2, TiO2, MgO, Si, Ge, SiC, GaAs, GaN, Au, Ag, Cu, Pt, Pd, Ni, Ti, Al, Co, SrTiO3, BaTiO3, LaAlO3, diamond, graphite, NaCl.

## 8. Reference values for sanity tests (tolerance 3 percent; replace with the user's own DFT values when supplied)
Approximate, from memory: use them only as sanity ranges and as fallbacks, and prefer Materials Project values in the cluster.
- 2D in-plane a (A): MoS2 3.18, WS2 3.18, MoSe2 3.32, WSe2 3.32, MoTe2 3.55, graphene 2.46, h-BN 2.51, phosphorene a 3.30 and b 4.62, silicene 3.87 (buckling about 0.45), germanene 4.06 (buckling about 0.69), GaS 3.64, GaSe 3.82, InSe 4.09, SnS2 3.70, SnSe2 3.85, HfS2 3.65, HfSe2 3.77, ZrS2 3.68, ZrSe2 3.79, PtS2 3.57, PtSe2 3.75, Bi2Se3 4.19, Bi2Te3 4.40, Sb2Te3 4.28, Bi2O2Se 3.90.
- Bulk cubic a (A, experiment): Si 5.43, Ge 5.66, GaAs 5.65, NaCl 5.64, MgO 4.21, diamond 3.57, Au 4.08, Ag 4.09, Cu 3.61, Pt 3.92, Pd 3.89, Ni 3.52, Al 4.05, SrTiO3 3.905. hcp: Ti a 2.95 c 4.68, Co a 2.51 c 4.07. GaN wurtzite a 3.19 c 5.19.
- Atom counts: one MX2 monolayer 3, one graphene or h-BN cell 2, one phosphorene cell 4, one GaSe layer 4, one Bi2Se3 quintuple layer 5.
- Interlayer plane-to-plane gap default for van der Waals interfaces: 3.3 A, always overridable by the user.

## 9. Not supported (the app must say so plainly, never produce garbage)
- Amorphous structures (including amorphous SiO2): needs a melt-quench MD workflow. Return a clear message and offer crystalline alternatives.
- Relaxation, energies, charged cells, defect formation energies.
- Anything whose lattice cannot be estimated from MP, the registry or an analog: ask a clarifying question.

## 10. Infrastructure rules
- Any new import must be declared in backend/pyproject.toml (the interstitial dependency was missed once and the deployed image lacked it). Add a clean-install test.
- Add a CI test job to .github/workflows/build.yml (edit it on the GitHub website, because the access token cannot push workflow files):
```yaml
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: "3.12"}
      - run: pip install ./backend[dev]
      - run: cd backend && DEV_MOCK=1 python -m pytest -q
```
and make the build job `needs: test`, so an image with a missing dependency is never published.
- Random choices are seeded and the seed is recorded in the result and in the POSCAR comment line.
- Time budgets: matching 20 s, orientation search 10 s, SQS 30 s per structure; batches run in the background with progress events.

## 11. Build order
10 measuring, 11 extraction, 12 checker v2, 13 schema v2, then in any order 14 families, 15 ribbons, 16 heterostructures, 17 substrates, 18 molecules, 20 alloys; 19 intercalation needs 16 and 18; 21 UI needs the backend tasks it exposes; 22 final golden and eval sweep. Every task adds its own golden and mutation tests.

## 12. Default cell size rule (when the user gives no size)
Generate candidate cells smallest-first by atom count. Each must satisfy every hard constraint for the construction: matching strain at or below the limit; molecule or intercalant image distance at least 5 A; point defect or single adsorbate image distance at least 10 A; composition exactly achievable; in-plane angle between 30 and 150 degrees using an LLL-reduced cell (ties: least skewed). For strain use two tiers: the smallest cell with every component at 2 percent or below if one exists within 200 atoms (default cap, user can raise, hard cap 400), else the smallest under the limit, else ask. Always report the chosen cell and the alternatives passed over. User overrides: "smallest possible", "minimal strain", "at most N atoms", "at least NxM".
