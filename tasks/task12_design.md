# Task 12 design (reviewed and corrected). Read SPEC section 6 too.

## Contract (do not break)
- validate_structure(...) keeps its exact signature and behavior: it raises ValueError with today's message texts and returns the warning strings. Existing tests (test_validate.py, test_geom.py, test_builder_core.py) must pass with NO edits.
- Add run_checks(structure, *, ...) -> list[Check] in validate.py. It never raises except TypeError for a non-Structure. validate_structure becomes a thin wrapper: call run_checks, raise ValueError for the first error check using the legacy message text (same substrings as today), return the warning strings as today.
- Check is a frozen dataclass: code, severity ("error", "warning", "info"), message, measured, threshold, atoms (list of site indices or None), with as_dict(). One name, no aliases, no dict-style access.
- builder/build.py calls run_checks, stores BuildOutput.checks, raises the same ValueError as now when an error check fires, and derives warning strings from non-error checks. main.py BuildResult gets a checks field (as_dict list).
- New tests go in a NEW file backend/tests/test_checks.py. Do not edit existing tests.

## Kwargs of run_checks (all optional)
- max_atoms (2000), warn_above (500), slab_vacuum_ang (existing).
- periodic: [a, b, c] flags of PERIODIC CRYSTAL directions. 3D crystal [T,T,T]; slab or monolayer [T,T,F]; ribbon [T,F,F]; molecule or cluster in a box [F,F,F]. If absent, skip E002.
- intended_layers: only for monolayer, bilayer or N-layer requests (drives E003). Slabs of 3D crystals pass None.
- expected_counts: dict element -> int, computed by the builder from the operations (parent counts x supercell, minus vacancies, plus substitutions and interstitials). E004 compares full element counts, never the reduced formula.
- strain_report (list of per-component dicts with max_abs_pct), max_strain_pct (5), strain_authorized (False): no-op when absent (task 16 supplies it).
- molecule_reference (reference bond lengths), geometry_estimated (False), normal override (default geom.c_star_normal).

## Codes
E001 overlap (below 0.6 x covalent sum or 0.7 A floor). E002 image distance: the smallest atom to periodic-image-atom distance for lattice shifts with a component along a NON-periodic direction; below 10 A (15 A when W103 applies, 12 A for molecule guest boxes). E003 layer count differs from intended or a layer is not one connected 2D component (geom.layer_stats). E004 element counts differ. E005 atom count above the limit or degenerate cell (volume <= 0, lattice vector < 1 A). E006 strain above the limit and not authorized.
W101 strain above 2 percent per component. W102 in-plane angle outside 30 to 150 degrees. W103 asymmetric or polar (below). W104 interlayer distance below 0.75 or above 1.4 x vdW sum (geom.layer_stats gaps). W105 molecule bond length changed by more than 2 percent. W106 estimated, unrelaxed geometry. W107 magnetic hint (O2 triplet, commonly magnetic 3d metals V/Cr/Mn/Fe/Co/Ni). I201 DFT hints: 1 k-point along every non-periodic direction, ISPIN = 2 and a MAGMOM hint when W107 applies, the W103 dipole advice.
Order of evaluation: W103 first, because E002's threshold depends on it.

## W103
Fire when the top and bottom outer planes differ in species (species of atoms within 0.5 A of the min and max projection along the normal), or when oxidation-state guesses give a charge center away from the geometric center along the normal. Also fire for stacks and heterostructures whose two outer faces differ. Message: the suggested DIPOL (center of charge, fractional coordinate along c, an ESTIMATE; geometric center when oxidation states fail), LDIPOL = .TRUE., IDIPOL = 3. If alpha or beta differs from 90 degrees by more than 1 degree, add: the dipole correction assumes the surface normal is along the third lattice vector, so use a cell with c perpendicular to the surface (check the VASP wiki for LDIPOL and IDIPOL before stating this as fact).
Janus MoSSe (bottom S plane substituted by Se in a monolayer fixture) fires W103; plain MoS2 does not. A one-sided H-passivated slab fires it.

## Tests (new file, mutation style, literal expectations)
One test per code, each corrupting a good structure and asserting that exact code fires and that no other ERROR does: E001 (S moved into the Mo plane), E002 (3 A vacuum monolayer fires, 20 A does not; a molecule box with 5 A fires, 12 A does not), E003 (merge two layers; bilayer request on one layer), E004 (a missing vacancy), E005 (volume zero), E006 and W101 (strain_report with 6 and 3 percent), W102 (gamma 20 degrees), W103 (Janus fires, MoS2 not), W104 (gap 1.5 A and 5 A), W105 (bent O2), W106 (flag), W107 (O2), I201 (hints present for a monolayer).
