# Task 12: physicality checker v2 (needs tasks 10 and 11)
Read SPEC section 6. Rebuild backend/app/validate.py around structured results.
1. Each check returns {code, severity, message, measured, threshold, atoms}. Implement E001 to E005, W101 to W107 and I201 from the SPEC table, using the geom functions. Checks that need an intended layer count or vacuum take them from the build request, never from the LLM's claims.
2. W103: flag a slab as asymmetric when top and bottom surface species or terminations differ (use composition of the outer planes), or when oxidation-state guesses give a net dipole. Include a suggested DIPOL position (center of charge along the normal in fractional coordinates, estimated from oxidation states when available, else the geometric center) and the advice LDIPOL = .TRUE., IDIPOL = 3. This matters for Janus TMDs, H-passivated one-sided slabs, and one-sided adsorbates.
3. I201: suggest 1 k-point along every non-periodic direction, ISPIN = 2 and a MAGMOM hint when O2, O-containing radicals or transition metals are present.
4. The API result carries the list of checks. Errors block the build and return the reason. The frontend warnings panel shows code and severity (add a small severity badge, keep the style).
5. The narration reads from this list and never invents numbers.
Acceptance tests: one mutation test per code (E001 to E005, W101 to W106), each corrupting a good structure and asserting that exact code fires and no other error does. Janus MoSSe (substitute the bottom S plane with Se in a monolayer fixture) fires W103; plain MoS2 does not. A 3 A vacuum monolayer fires E002; 20 A does not.

Standard footer: do not loosen or delete golden tests; if one fails, stop and tell the user. Run: cd backend && DEV_MOCK=1 ../.venv/bin/pytest -q (and cd frontend && npm run build for UI tasks). Any new dependency goes in backend/pyproject.toml. Report files changed, test count, and the output.

Strain addendum (from task 16): W101 now means a component's strain above 2 percent. Add E006: strain above the limit (default 5 percent) and not authorized by the user. Both read the per-component strain report that task 16 computes from the final structure. Add mutation tests for each.
