# POSCAR-JARVIS — Master Spec for the Agent Team

You are building **POSCAR-JARVIS**: a web app where a user types or *speaks* a plain-English
request ("give me a 3x3x1 supercell of anatase TiO2 with one oxygen vacancy") and gets a
validated VASP POSCAR they can preview in 3D and download with one click. It runs as a single
container on Kubernetes.

Read this whole file before writing code. Do not invent architecture outside it. If something
here is wrong or impossible, stop and report it to the orchestrator instead of improvising.

---

## 1. The one rule that makes this robust

**The LLM never writes coordinates or POSCAR text.** The LLM only translates English into a
strict JSON *intent* (Section 4). Deterministic Python code (pymatgen / ASE / mp-api) does all
structure building. This is what makes the output trustworthy: the AI interprets, the physics
libraries construct, and a validator checks the result.

```
English/voice ──► LLM (Voyager) ──► Intent JSON ──► Pydantic validation ──► Builder (pymatgen)
                       ▲                  │ invalid?                              │
                       └── error fed back ┘ (max 2 retries)                       ▼
                                                                         Validator ──► POSCAR + 3D view
                                                                              │
                                                                     S3 (cache + saved POSCARs)
```

---

## 2. Stack (fixed — do not substitute)

| Layer | Choice |
|---|---|
| Backend | Python 3.12, FastAPI, Uvicorn, Pydantic v2 |
| Materials | `pymatgen`, `mp-api` (`from mp_api.client import MPRester`), `ase`, `spglib` |
| LLM | ASU Voyager API via `httpx` (see Section 6) |
| Storage | S3-compatible bucket via `boto3` (endpoint from `AWS_ENDPOINT_URL`) |
| Frontend | React + Vite + TypeScript + Tailwind, 3Dmol.js for crystal rendering |
| Voice | Browser Web Speech API: `SpeechRecognition` (input) + `speechSynthesis` (output) |
| Deploy | One Docker image (backend serves the built frontend as static files), one k8s Deployment |

---

## 3. Environment variables (injected by Kubernetes — never hardcode, never log values)

From secret `materials-project-keys`: `ASU_API_KEY`, `MP_API_KEY`
From secret `s3-workspace`: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`,
`AWS_ENDPOINT_URL`, `S3_BUCKET`, `S3_PREFIX`
From ConfigMap `poscar-jarvis-config`: `VOYAGER_BASE_URL`, `VOYAGER_MODEL`, `LOG_LEVEL`

**Local development has NO secrets.** The real keys exist only in the Kubernetes secrets. Locally the
app runs with `DEV_MOCK=1`: Materials Project lookups come from saved fixtures in
`backend/tests/fixtures/`, the LLM is replaced by canned intents for the example prompts, and S3 is
in-memory. `/readyz` skips the key check when `DEV_MOCK=1`. Never ask the user for keys and never
write code that needs a live key to pass its tests. All live-service testing happens in the cluster.

The app must start and serve `/healthz` even if S3 is unreachable (degrade to in-memory cache
and log a warning). `/readyz` returns 503 if `MP_API_KEY` or `ASU_API_KEY` is missing.

---

## 4. The Intent schema (the contract between AI and builder)

Implement in `backend/app/intent.py` as Pydantic models. This exact JSON shape is what the LLM
must return. Use `Literal` types and `Field` constraints so bad output fails validation loudly.

```json
{
  "source": {
    "kind": "mp_id | formula | chemsys | prototype | molecule",
    "value": "mp-149 | TiO2 | Li-Fe-P-O | rocksalt | H2O",
    "polymorph_hint": "anatase | null",
    "spacegroup": "I4_1/amd | 141 | null",
    "elements_for_prototype": {"A": "Na", "B": "Cl"},
    "lattice_constant_ang": null,
    "selection": "ground_state | lowest_ehull_matching_hint | exact_id"
  },
  "cell": "conventional | primitive | as_is",
  "operations": [
    {"op": "supercell", "scaling": [3, 3, 1]},
    {"op": "slab", "miller": [1, 0, 1], "min_thickness_ang": 12, "vacuum_ang": 15,
     "symmetric": true, "termination_hint": null},
    {"op": "substitute", "from_el": "Ti", "to_el": "Nb", "count": 1, "fraction": null},
    {"op": "vacancy", "element": "O", "count": 1},
    {"op": "interstitial", "element": "Li", "count": 1},
    {"op": "strain", "percent": [2, 2, 0]},
    {"op": "perturb", "max_disp_ang": 0.05},
    {"op": "box_molecule", "padding_ang": 10}
  ],
  "output": {
    "selective_dynamics": "none | fix_bottom_fraction",
    "fix_fraction": 0.5,
    "coords": "direct | cartesian",
    "comment": "string for POSCAR line 1"
  },
  "assumptions": ["Interpreted 'anatase TiO2' as mp-390 ground state"],
  "clarifying_question": null,
  "confidence": 0.0
}
```

Rules:
- Operations run **in list order**. Supercell before defects unless the user said otherwise.
- `count` and `fraction` are mutually exclusive. Random choices (which site gets a vacancy) use a
  fixed seed returned in the response so results are reproducible.
- If `confidence < 0.6` or the request is truly ambiguous (e.g. "carbon" — graphite? diamond?),
  the LLM fills `clarifying_question` and the frontend asks it (spoken, in voice mode) instead
  of building.

---

## 5. Coverage — what "works for essentially all materials" means

**Phase 1 (must work):**
1. Any material in Materials Project by mp-id, formula, or formula + polymorph name/spacegroup.
   Polymorph names → match by spacegroup symbol/number. Default pick = lowest `energy_above_hull`.
2. Conventional/primitive conversion (`SpacegroupAnalyzer`).
3. Supercells (diagonal and full 3x3 matrix).
4. Surface slabs (`pymatgen.core.surface.SlabGenerator`, `center_slab=True`).
5. Substitutional doping, vacancies (count or fraction), simple interstitials
   (pymatgen `VoronoiInterstitialGenerator` or largest-void heuristic).
6. Strain (biaxial/uniaxial/hydrostatic), small random perturbation.
7. Common prototypes when MP has no entry: rocksalt, zincblende, wurtzite, fcc, bcc, hcp,
   diamond, perovskite (cubic ABX3), rutile, fluorite, spinel, CsCl — via `ase.build.bulk` or
   `pymatgen` `Structure.from_spacegroup`.
8. Isolated molecules boxed in vacuum (`ase.build.molecule`, then pymatgen).
9. 2D materials (graphene, MoS2, hBN): use MP 2D entries or `ase.build.mx2` / `graphene`,
   enforce vacuum along c.

**Phase 2 (nice to have):** adsorbates on slabs, magnetic moment hints in comments, special
quasirandom structures for alloys, heterostructures/interfaces.

**Out of scope:** amorphous structures, proteins, anything needing MD or DFT relaxation.
The app must say so clearly instead of producing garbage.

---

## 6. Voyager LLM client

`backend/app/llm.py`. **Phase 0 task: verify the API shape before building on it.** Assume an
OpenAI-compatible `POST {VOYAGER_BASE_URL}/chat/completions` with header
`Authorization: Bearer {ASU_API_KEY}`. The Voyager check lives in `/api/diagnostics` and runs in
the cluster; it reports the real HTTP status and response shape. If the shape differs, adapt the
client only — nothing else in the app may know about Voyager's wire format. Until the user reports
diagnostics results, treat the Voyager request format as unconfirmed.

Client requirements: 30 s timeout, 2 retries with backoff on 429/5xx, request JSON-only output
(use `response_format` if supported, otherwise strip code fences and parse), system prompt in
`backend/app/prompts/interpret.md` containing the schema, 10+ worked examples, and the rule
"never output coordinates."

Second prompt, `prompts/narrate.md`: given the built structure summary, produce a 1–2 sentence
spoken-style description for the voice assistant ("Done. Anatase TiO2, 3 by 3 by 1 supercell,
107 atoms, one oxygen vacancy. Ready to download.").

---

## 7. Validation (backend/app/validate.py) — run on every built structure

- Minimum interatomic distance ≥ 0.7 Å (error), < 0.5 × sum of covalent radii (warning).
- Atom count ≤ 2000 (configurable); warn above 500.
- Cell volume positive, no lattice vector < 1 Å.
- Slabs: vacuum along c ≥ requested value.
- Report oxidation-state charge neutrality guess (`composition.oxi_state_guesses`) as info only.
- Species sorted and grouped (VASP requirement); POSCAR written with `pymatgen.io.vasp.Poscar`.
- Round-trip: parse the written POSCAR back and assert composition matches.

---

## 8. API contract (backend/app/main.py)

| Method | Path | Body / Returns |
|---|---|---|
| POST | `/api/interpret` | `{text}` → `{intent, assumptions, clarifying_question}` |
| POST | `/api/build` | `{intent}` → `BuildResult` |
| POST | `/api/generate` | `{text}` → interpret + build in one call → `BuildResult` |
| GET | `/api/candidates?formula=TiO2` | MP polymorph list: mp_id, spacegroup, e_above_hull, nsites |
| GET | `/api/download/{job_id}` | `text/plain`, `Content-Disposition: attachment; filename=POSCAR_{formula}_{job_id}` |
| GET | `/api/diagnostics` | Live self-test, meant to run in the cluster. Checks: Materials Project (fetch mp-149), Voyager (one tiny chat call, report HTTP status and response shape), S3 (write, read, delete a test object). Returns pass/fail and error text per check. NEVER returns key values. |
| GET | `/healthz`, `/readyz` | probes |

`BuildResult`: `job_id, poscar, formula, nsites, spacegroup, lattice {a,b,c,alpha,beta,gamma},
mp_id, assumptions[], warnings[], narration, cif` (CIF is for 3Dmol rendering only).

Caching: MP query results cached in S3 under `{S3_PREFIX}/cache/mp/{hash}.json` (TTL 30 days)
plus an in-process LRU. Built POSCARs saved at `{S3_PREFIX}/poscars/{job_id}/POSCAR`.

---

## 9. Frontend — "JARVIS for materials"

Single page, dark HUD aesthetic: near-black background, cyan/teal glow accents, thin
monospace readouts, subtle animated grid. Layout:

- **Center:** 3Dmol.js viewer (ball-and-stick, unit cell box drawn, slow auto-rotate, toggle
  to show supercell repeats). Element legend overlay.
- **Bottom:** command bar — text input + large circular mic button. While listening, the button
  pulses and shows a live audio-level ring (Web Audio `AnalyserNode`). Interim transcript
  appears as you speak.
- **Right panel:** "Analysis" readout — formula, spacegroup, atoms, lattice params, mp-id
  link, assumptions (AI's interpretation, editable), warnings in amber.
- **Top right:** big **Download POSCAR** button + Copy button + "View raw" drawer.
- **Left panel:** history of this session's builds (click to reload).

Voice behavior:
- Push-to-talk (click or hold Space). Auto-submit after 1.2 s of silence.
- After a build, speak `narration` via `speechSynthesis` (pick an English voice, rate 1.05).
  Mute toggle persisted in `localStorage`.
- If `clarifying_question` is returned, speak it and auto-reopen the mic.
- Feature-detect: if `SpeechRecognition` is missing (Firefox), hide the mic, keep text input.
- Mic requires a secure context: works on `localhost` (kubectl port-forward) or HTTPS ingress.

---

## 10. Repo layout

```
poscar-jarvis/
  AGENTS.md
  Dockerfile
  k8s/deployment.yaml
  backend/
    pyproject.toml
    app/{main.py, intent.py, llm.py, mp_client.py, builder.py, prototypes.py,
         validate.py, storage.py, prompts/interpret.md, prompts/narrate.md}
    tests/{test_intent.py, test_builder.py, test_validate.py, test_api.py, fixtures/}
  frontend/
    package.json, vite.config.ts, src/{App.tsx, components/, hooks/useVoice.ts, api.ts}
  scripts/voyager_smoke_test.py
  README.md
```

---

## 11. Build phases and who does what

Each phase ends with **code-critic** review. Do not start the next phase until its tests pass.

| Phase | Owner | Deliverable |
|---|---|---|
| 0. Verify | quick-draft | Project scaffold + `/api/diagnostics` endpoint (§8) + `DEV_MOCK` mode. No live calls locally. The user runs diagnostics in the cluster and reports back. |
| 1. Contracts | api-designer | `intent.py` Pydantic models, FastAPI route stubs, OpenAPI schema, `BuildResult` |
| 2. Builder | backend-coder | `mp_client.py`, `builder.py`, `prototypes.py`, `validate.py` + unit tests for every op in §5 Phase 1 using fixtures (no network in unit tests) |
| 3. AI layer | backend-coder | `llm.py`, both prompts, retry-with-validation-error loop, `/api/generate` |
| 4. Eval | quick-draft | `tests/eval_prompts.yaml`: 40+ English requests with expected intents (polymorphs, slabs, doping, typos, units like "nm", vague requests that must trigger a clarifying question). `python -m app.eval` scores the LLM, plus `k8s/eval-job.yaml` (a Job using the same image and the same secrets) so it runs in the cluster. The user pastes the score back. Target ≥ 90%. |
| 5. Frontend | frontend-coder | Full UI per §9 |
| 6. UI review | visual-critic | Screenshot review against §9; list concrete fixes |
| 7. Ship | backend-coder | Dockerfile verified, image builds, k8s manifest applied, probes green |
| 8. Docs | docs-writer | README: run locally, build image, deploy, example prompts, troubleshooting |

Code standards: type hints everywhere, no secrets in code or logs, every builder operation is a
pure function `(Structure, OpSpec, rng) -> Structure`, tests with `pytest`.

---

## 12. Team constraints (from opencode.json — orchestrator, plan around these)

- **orchestrator** cannot edit files or run commands. It delegates everything with the task tool.
  Subagents do not see the conversation, so every dispatch must name the AGENTS.md sections
  that apply, the exact file paths, and what "done" means.
- **Step budgets are small** (backend-coder 15, frontend-coder 15, api-designer 12,
  quick-draft 8). Split every phase into tasks of 1–3 files each. Never dispatch
  "build the whole builder" as one task. Good split for Phase 2: (a) mp_client.py + tests,
  (b) builder.py supercell/slab/cell ops + tests, (c) defect ops + tests,
  (d) strain/perturb/molecule + prototypes.py + tests, (e) validate.py + tests.
- **backend-coder, quick-draft and frontend-coder can run commands without approval** (inside
  the locked WSL environment, §13). Scaffolding (`npm create vite`, `npm install`, adding 3dmol/tailwind) still
  goes to quick-draft first so frontend-coder spends its steps on source files.
- **visual-critic needs screenshots** supplied by the user. Ask for: empty state, listening
  state, a built structure, a clarifying-question state, an error state, and a narrow window.
- **docs-writer runs last**, only after code-critic approves.

---

## 13. Development environment (where all commands run)

Agents run inside Fedora 43 on WSL2, locked off from Windows: no `/mnt/c`, no Windows programs.
The project lives at `~/poscar-jarvis`.

- Python: always use the project virtualenv at `.venv` (Python 3.12, matching production).
  Run `source .venv/bin/activate` first, or call `.venv/bin/python` / `.venv/bin/pip` directly.
  Do not use the system `python3` (it is a newer version that pymatgen may not support yet).
- Node and npm come from Fedora's packages.
- **No sudo.** If a system package is missing, stop and tell the user the exact
  `sudo dnf install ...` command to run.
- WSL forwards ports to Windows, so the user opens `http://localhost:5173` (Vite) and
  `http://localhost:8000` (backend) in their normal browser. Bind servers to `0.0.0.0`:
  `uvicorn app.main:app --host 0.0.0.0 --port 8000` and `vite --host 0.0.0.0`.
  In dev, Vite proxies `/api` to `http://localhost:8000`.
- No `docker` or `kubectl` here. For Phase 7, write the exact build, push and deploy commands
  for the user to run.
- No secrets exist here. Run the backend locally with `DEV_MOCK=1`. Live testing happens in the
  cluster (§3, §8 diagnostics).
- Deploy loop (the user runs these in Windows, since this environment has no docker/kubectl):
  build image, push, `kubectl apply -f k8s/`, open `/api/diagnostics`, report results back.
  After every phase that changes backend behavior, tell the user the exact commands to redeploy.

---

## 14. Structure engine v2 (tasks 10 to 22)
Read SPEC_STRUCTURES_V2.md before working on tasks/task10.md onward.
- No per-material numbers in Python. Materials knowledge lives in backend/app/data/*.yaml.
- Layers are found by bonding (dimensionality analysis), never by clustering atom heights. Vacuum is measured along the layer normal in Angstrom and can never exceed the cell height along that normal.
- Every constructor returns (Structure, facts, assumptions). Facts are MEASURED from the final structure. The LLM intent is never a source of facts.
- Every constructor ships with golden tests (reference values are in the task) and mutation tests (corrupt a good structure; the checker must fire the specific code).
- Any new import must be declared in backend/pyproject.toml.
- Never loosen or delete a golden test without asking the user.
- Random choices are seeded; the seed is recorded in the result and in the POSCAR comment line.
