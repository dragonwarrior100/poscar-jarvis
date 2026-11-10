# Task 24: binding energy suite download from the chat
Needs: task 13 (intent v2), task 18 (molecules) for part A; task 16 (stacks) for part B; task 19 (intercalation) for part C; task 23 (stored results) for downloads. Dispatch one part at a time and report after each. Backend items to @backend-coder, UI items to @frontend-coder.

## What the user asks for
After iterating on a structure in the chat, the user types for example "give me the binding energy suite for this", "adsorption energy suite, 5 orientations", "interlayer binding suite with a gap scan from 2.8 to 5.0 A", "intercalation energy suite for the O2". The suite is built from the CURRENT version of the chat (the same intent and seeds), never from a new material. One zip comes back.

## Suite kinds
- adsorption: guest = molecule or atom on the outer face of a host.
- interlayer or interface binding: partition the stack at a named interface or between named components (A below, B above). Also covers adhesion of a layer to a substrate.
- intercalation: guest inside an interface of a host stack.
If the partition is ambiguous (several interfaces, several guests), ask a clarifying question listing the options.

## Contents of the zip
suite_<name>/ containing:
- complex_<label>/POSCAR for each configuration (site, orientation, seed; N candidates from the existing placement search).
- host/POSCAR: the host ALONE in exactly the complex's cell, with exactly the host atoms' positions from the complex (frozen reference). For interlayer binding, A and B are each placed alone in the same cell as the complex.
- guest/POSCAR: the molecule or atom in a box, at least 12 A of vacuum on every side, slightly unequal box edges to avoid spurious symmetry. Spin-polarized species (O2 triplet, atoms) are marked in the manifest.
- scan_<value>/POSCAR (optional): rigid scan of the interface gap or the adsorbate height with the given values or start, stop and step; the reference for a scan is either the isolated pieces or a large-separation member (user choice, default isolated). Scans are not offered for an intercalated guest; say so.
- manifest.json: every member with role, label, seed, cell, atom count, strain report, checks and the formula E_bind = [E(complex) - E(host) - n*E(guest)] / n (n guests per cell; for interlayer binding E(complex) - E(A) - E(B)).
- README.txt: what each folder is, the formula, and the consistency rules below.
- analysis.py: reads the final energy and convergence flag from each member directory's vasprun.xml (pymatgen Vasprun, no DOS or eigenvalues) or from a given energies.json, flags unconverged runs, prints and saves a CSV of E_bind per configuration, and for a scan the curve with its minimum.

## Consistency rules (checked in code, mismatch blocks the suite)
- Composition of complex equals host plus n*guest. Host and complex have identical lattice (1e-8) and identical host atom positions (1e-6) in the frozen reference. Species order is the same everywhere.
- Every member passes the checker with no errors. Warnings are aggregated across the suite. If any member is polar or asymmetric (W103), the README advises the SAME dipole settings (LDIPOL = .TRUE., IDIPOL = 3, per-member DIPOL near its center of charge) in all members.
- README states the common settings the user must use for a meaningful E_bind: same functional, ENCUT, smearing and k-mesh for host and complex (guest at the Gamma point, converged separately), ISPIN = 2 in every member if any member is magnetic, the same vdW treatment in all members (for example IVDW = 12 for D3-BJ; check the VASP version), and that a frozen reference gives an interaction energy, not a relaxed binding energy (relax pieces separately for the latter).
- Seeds are recorded per member and in each POSCAR comment line. Same chat version plus same seeds gives the same zip.

## Backend
POST /api/suite and /api/suite/stream (progress events per member; budget per member as in the spec). Intent v2 gets a suite block: {kind, partition, configurations: {candidates}, scan: {kind: interface_gap|adsorbate_height, values or start/stop/step}, reference: isolated|large_separation, box_A}. Write the zip to storage (task 23) and return a job id and download link; GET /api/jobs/{id} lists the members. Update prompts/interpret.md with examples and with synonyms: binding energy, adsorption energy, interaction energy, adhesion, intercalation energy.

## UI
A suite card in the chat transcript: members with role badges, total atom count, aggregated checks, a DFT hints block, click a member to preview it in the viewer, and a DOWNLOAD SUITE button. Progress through the existing stream HUD.

## Acceptance tests (offline, mock MP)
- O2 on graphene, 5 candidates: 5 complexes plus 1 host plus 1 guest; host cell and atoms identical to each complex's host part; guest box at least 12 A from every side; composition conserved; E_bind formula correct in the manifest.
- Bilayer MoS2 interlayer suite with a gap scan 3.0 to 5.0 step 0.5: 5 scan members plus A and B; each member's measured gap equals its label.
- Intercalated O2 in bilayer MoS2: complexes plus host plus guest, scan refused with the message.
- analysis.py with an energies.json fixture returns the expected E_bind table, flags an unconverged entry, and finds the scan minimum.
- Mutation tests: move one host atom in a complex by 0.1 A and the consistency check blocks the suite; a guest box with 5 A vacuum is rejected; a missing member makes the manifest check fail.
- Same seeds give an identical zip (compare hashes).

Standard footer: do not loosen or delete golden tests; if one fails, stop and tell the user. Run cd backend && DEV_MOCK=1 ../.venv/bin/pytest -q and cd frontend && npm run build. Any new dependency goes in pyproject.toml or package.json. Report files changed, test count, and the output.
