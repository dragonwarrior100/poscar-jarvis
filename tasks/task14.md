# Task 14: material registry, families, Janus, functionalization (needs task13)
Read SPEC sections 7 and 8. Create backend/app/data/registry.yaml and backend/app/registry.py.
1. Implement the generic family templates (MX2 with phases 1H, 1T, 1T'; honeycomb flat and buckled; puckered; MX monochalcogenide layers; quintuple layers; Bi2O2X) taking parameters from the YAML. No per-material numbers in Python.
2. Fill the registry with every must-have 2D and layered entry from the SPEC (values from SPEC section 8 where given; for the rest mark source: mp and leave the lattice to Materials Project, with a clearly flagged estimate only as fallback).
3. Resolution order in the SPEC. Layered materials go through extract_layers; entries with a cleave field use cleave_slab instead.
4. substitute_plane(structure, plane, from, to): replace the atoms of one plane (top, bottom, or n-th along the normal) with another element, set the lattice to the Vegard average with a W106 estimated warning. Janus entries use it (MoSSe, MoSTe, MoSeTe, WSSe, WSTe, WSeTe).
5. functionalize(structure, species, coverage, pattern): add atoms above or below the sheet at bond-length distance from a table in the YAML. Graphane (H, chair pattern) and fluorographene (F). Keep the buckled geometry reasonable and run the checker.
Acceptance tests: each registry entry builds a monolayer with the right atom count (MX2 3, graphene 2, phosphorene 4, GaSe 4, quintuple layer 5, Bi2O2Se 5) and a within 3 percent of the SPEC value; every Janus is polar (W103) and has 3 atoms; graphane is 4 atoms; unknown names return a clarifying question.

Standard footer: do not loosen or delete golden tests; if one fails, stop and tell the user. Run: cd backend && DEV_MOCK=1 ../.venv/bin/pytest -q (and cd frontend && npm run build for UI tasks). Any new dependency goes in backend/pyproject.toml. Report files changed, test count, and the output.
