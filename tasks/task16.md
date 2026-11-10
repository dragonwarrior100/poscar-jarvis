# Task 16: heterostructure assembly and strain (needs tasks 11 to 13)
Read SPEC sections 2 and 4. Put all strain logic in backend/app/strain.py (pure functions) and the stiffness data in backend/app/data/stiffness.yaml.

## Strain definitions (all code uses exactly these)
- Reference lattice of a component = its own unstrained in-plane lattice (Materials Project or registry value). Record its source: mp, registry-typical or estimated. An estimated reference fires W106 ("strain is only as good as this reference").
- Deformation gradient F = T * L^-1, where L is the component's supercell in-plane lattice (2x2, columns are the vectors) and T is the common target lattice. Polar decomposition F = R * U (R rotation, U stretch). Strain tensor e = U - I.
- Report per component: principal strains e1 and e2 in percent (tensile positive, compressive negative), area strain det(U) - 1, max_abs = max(|e1|, |e2|), and the rotation angle from R (must be 0 unless a twist was requested).
- Limit rule: max_abs of EVERY component must be at most max_strain_pct. Default 5. The user can change it per request ("allow up to 8 percent"). Info for any nonzero strain, W101 above 2 percent (per component), E006 above the limit unless the user raised it.

## Strain split between components
- Rigid components (substrates, slabs, bulk, anything the user names as rigid) are never strained.
- The remaining 2D layers share the mismatch so that the elastic energy is smallest: choose T to minimize sum_i k_i * A_i * |e_i|^2 with k_i the in-plane stiffness in N/m from stiffness.yaml (approximate starting values: graphene 340, h-BN 270, MoS2 130, WS2 140, MoSe2 105; unknown means equal weights plus a note). The user can override with strain_on: [ids] or explicit weights.

## Search
1. Candidates: 2D supercell matching with integer matrices (use pymatgen ZSLGenerator if available, else our own enumeration), bounded by max_atoms and the time budget. Default is no rotation beyond the requested twist.
2. Rank by max_abs strain, then atom count. Return the best candidate under the limit.
3. If none is under the limit within max_atoms: do NOT build. Return a clarifying question showing the best candidate (strain per component, atom count) and the options: allow more strain, allow more atoms, allow rotation, change layers or materials.

## Applying strain
- Apply F affinely to each component's in-plane vectors. Fractional coordinates stay unchanged. z coordinates are not scaled (no Poisson thickness change; an optional Poisson option from the YAML defaults to off and adds W106 when on). Remove the rotation R unless a twist was requested.
- User-requested strain (the existing uniaxial, biaxial and hydrostatic operation, in percent) uses the same code and adds to the mismatch strain. Report both and the total relative to the reference.
- After building, RECOMPUTE the strain from the final structure's in-plane lattice and the reference, and report THAT. If it differs from the search value by more than 0.01 percent, raise an internal error.

## Reporting
- BuildResult.strain: list of {component, reference_source, principal_pct: [e1, e2], area_pct, max_abs_pct, rotation_deg, applied_by: mismatch|user|both}.
- Checker: the codes above. The UI stack panel and the narration say, for example, "MoS2 stretched 1.2 percent, graphene compressed 0.4 percent". The POSCAR comment line carries a short strain summary.

## Stack assembly
1. assemble_stack(components, order, interfaces, vacuum): put components in order along z using each interface's gap (plane to plane; default 3.3 A; "auto" means the nearest cross-interface atom distance is at least 0.85 x vdW sum), a lateral shift in fractional coordinates, optional twist (commensurate angle search with the same matcher) and vacuum at the top and bottom. Respect each component's periodic flags.
2. Stacking presets by name (AA, AB, AA', 2H, 3R) as lateral shifts. shift "search" is not supported because there are no energies: list the named stackings and ask.
3. A slab or bulk block in the stack keeps its own thickness and termination.
4. Return per-interface measured gap, strain and the final atom count. Cache matching results.

## Acceptance tests
- Graphene (2.46) on h-BN (2.51), 1x1 cell, default stiffness split: graphene tensile 0.7 to 1.1 percent, h-BN compressive 0.9 to 1.3 percent, h-BN absorbs more. With h-BN named rigid: graphene tensile 2.0 plus or minus 0.1, h-BN 0.
- MoS2 on WS2: both strains under 0.5 percent. MoS2 on graphene: a candidate with max_abs at most 5 percent and at most 120 atoms is found (about a 4x4 MoS2 on 5x5 graphene), with strain reported per component.
- Graphene on MoS2 with max_atoms = 8: no candidate under the limit, so no structure is built, and a clarifying question shows the best candidate. Saying "allow up to 8 percent" lets a larger-strain candidate through with W101 but no E006.
- A 2 percent biaxial strain on a monolayer scales a by exactly 1.02 and leaves fractional coordinates and z unchanged. The round-trip recomputation matches the reported strain to 0.01 percent. Tampering with the final lattice after the build must be caught.
- A three-layer stack with explicit gaps 3.3 and 3.6 measures exactly those gaps. Twist 21.8 degrees on a hexagonal bilayer finds the commensurate cell and reports rotation 21.8 on one component. A gap of 1.5 A fires W104 and E001 where atoms overlap.

Standard footer: do not loosen or delete golden tests; if one fails, stop and tell the user. Run: cd backend && DEV_MOCK=1 ../.venv/bin/pytest -q. Any new dependency goes in backend/pyproject.toml. Report files changed, test count, and the output.

## Cell size override (supersedes "Rank by max_abs strain, then atom count" in Search)
Follow SPEC section 12: smallest cell first, in two strain tiers (2 percent, then the limit), default cap 200 atoms. Report the chosen cell and the alternatives passed over. Support the overrides "smallest possible", "minimal strain", "at most N atoms", "at least NxM". Tests: graphene on h-BN picks 1x1 (4 atoms); MoS2 on graphene picks 3x3 MoS2 on 4x4 graphene (59 atoms) with MoS2 stretched about 2.2 percent and graphene compressed about 0.9; "minimal strain" picks a larger, lower-strain cell; "at most 40 atoms" returns the clarifying question.
