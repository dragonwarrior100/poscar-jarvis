# Task 8: themed build animation, frontend (needs task7 done)
1. While building, show a HUD overlay in the viewer area in the existing dark cyan/teal monospace style: a slowly rotating wireframe lattice (canvas or SVG), a scanning line, and a stage checklist that lights up as each stream event arrives, with per-stage timings.
2. Add a CANCEL button that aborts the request. If streaming fails, fall back to a timed simulated sequence. Respect prefers-reduced-motion. Never block the UI.
3. Run: cd frontend && npm run build, and report any errors.
