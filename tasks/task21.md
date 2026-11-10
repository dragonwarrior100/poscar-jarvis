# Task 21: UI for the new capabilities (needs the backend tasks it uses)
Keep the existing dark cyan/teal monospace HUD style. Nobody can see the UI while building, so keep each piece simple and report the component names for screenshots.
1. Stack panel: a vertical list of components (id, material, n layers, periodic flags) in order, with inline controls for the gap, lateral shift, twist and strain policy per interface. Editing a control sends a refinement for that interface and shows the new measured values.
2. Checks panel: replace the flat warnings list with the structured checks, a severity badge per code (error, warning, info), measured value against threshold, and click-to-highlight of the affected atoms in the viewer.
3. Candidate gallery: for molecule placements and intercalation show the N candidates as small cards (orientation, gap, clearance); clicking one loads it in the viewer.
4. Batch dialog: choose n structures and a seed base, run through the stream endpoint with progress, then offer the zip download and show the summary statistics.
5. Show the DFT hints (I201) and the dipole advice (W103) in a clearly labelled collapsible "DFT hints" block with a copy button.
6. Viewer: draw the unit cell, show vacuum extents, and color atoms by component.
7. Run: cd frontend && npm run build. Report component names, files and any errors.

Standard footer: do not loosen or delete golden tests; if one fails, stop and tell the user. Run: cd backend && DEV_MOCK=1 ../.venv/bin/pytest -q (and cd frontend && npm run build for UI tasks). Any new dependency goes in backend/pyproject.toml. Report files changed, test count, and the output.
