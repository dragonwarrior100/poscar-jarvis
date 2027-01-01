# POSCAR-JARVIS

POSCAR-JARVIS is a web application that translates natural language requests into validated VASP POSCAR files for crystal structures. You can speak or type a request like "give me a 3x3x1 supercell of anatase TiO2 with one oxygen vacancy" and get a ready-to-download POSCAR with a 3D preview.

The LLM only interprets your request into a structured intent; deterministic Python code using `pymatgen`, `mp-api`, and `ase` builds the actual structure. This ensures reliable, physics-aware outputs.

---

## Iterative materials workflows

Open **Workflow** for single structures, catalyst composition sweeps, uploaded folders, Gaudi pre-relaxation and VASP preparation. New runs can use [cited VASP settings](WORKFLOWS.md#literature-review-for-vasp) and tune the number of structures per HPU in [Gaudi Studio](WORKFLOWS.md#four-hpus-on-voyager). The [export](WORKFLOWS.md#vasp-and-asu-handoff) puts INCAR, KPOINTS, POTCAR.spec and an optional Slurm script beside each selected POSCAR. Review generated Phoenix drafts or supply your own scripts. The web app never submits to Slurm. In mock mode choose **Use example**, then type **use 3 orderings** to revise it.

## Running locally (development)

1. **Set up the environment**

   ```bash
   cd poscar-jarvis
   python3.12 -m venv .venv
   source .venv/bin/activate
   cd backend
   pip install -e '.[dev]'
   cd ../frontend
   npm ci
   ```

2. **Start the backend (mock mode)**

   In one terminal:

   ```bash
   export DEV_MOCK=1
   cd poscar-jarvis/backend
   ../.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

   When `DEV_MOCK=1`, the app:
   - Uses saved fixtures for Materials Project lookups (no network call)
   - Replaces Voyager with canned responses for example prompts
   - Uses in-memory S3 cache (no AWS credentials required)
   - `/readyz` passes without key validation

3. **Start the frontend (Vite)**

   In another terminal:

   ```bash
   cd poscar-jarvis/frontend
   npm run dev -- --host 127.0.0.1
   ```

4. **Open the app**

   Visit `http://localhost:5173` (Vite) and `http://localhost:8000` (backend API).

   Voice input requires a secure context, so use `localhost` (kubectl port-forward works) or deploy behind HTTPS.

---

## Environment variables

In Kubernetes, these are injected via secrets and ConfigMaps (see `k8s/`). Locally, `DEV_MOCK=1` makes live keys optional.

| Variable | Source | Description |
|----------|--------|-------------|
| `DEV_MOCK` | ConfigMap | Set to `1` for mock mode (fixtures + in-memory cache) |
| `MP_API_KEY` | Secret | Materials Project API key (live cluster only) |
| `ASU_API_KEY` | Secret | ASU Voyager API key (live cluster only) |
| `AWS_ACCESS_KEY_ID` | Secret | S3 credentials |
| `AWS_SECRET_ACCESS_KEY` | Secret | S3 credentials |
| `AWS_DEFAULT_REGION` | Secret | S3 region |
| `AWS_ENDPOINT_URL` | Secret | S3 endpoint (minio/other) |
| `S3_BUCKET` | Secret | Bucket name for cache and POSCARs |
| `S3_PREFIX` | Secret | Prefix for stored objects |
| `VOYAGER_BASE_URL` | ConfigMap | Voyager endpoint URL |
| `VOYAGER_MODEL` | ConfigMap | Voyager model name |
| `LOG_LEVEL` | ConfigMap | `debug`, `info`, `warning`, `error` |

---

## Tests

Run backend tests in mock mode:

```bash
cd poscar-jarvis/backend
DEV_MOCK=1 ../.venv/bin/pytest -q
```

Unit tests use fixtures (no network). Phase 4 evaluation (LLM accuracy) runs inside the cluster with real keys.

---

## Voyager preview

Paste [POSCAR-JARVIS-Voyager.yaml](k8s/preview/POSCAR-JARVIS-Voyager.yaml) in the private Voyager project. It pulls the tested GitHub Container Registry preview image on startup. See the [preview instructions](WORKFLOWS.md#run-the-test-version-beside-your-existing-app) for private access, connection tests and refresh steps. The commands below update production.

## Deploy loop

Because the deployment uses `imagePullPolicy: Always`, updates are simple:

1. **Push a new image**

   ```bash
   docker build -t ghcr.io/dragonwarrior100/poscar-jarvis:latest .
   docker push ghcr.io/dragonwarrior100/poscar-jarvis:latest
   ```

2. **Restart the pod**

   ```bash
   kubectl rollout restart deployment/poscar-jarvis
   kubectl rollout status deployment/poscar-jarvis
   ```

   The pod pulls the latest image and starts with the new code.

3. **Config-only changes**

   If you only change environment configuration (e.g. `LOG_LEVEL`, `VOYAGER_BASE_URL`):

   ```bash
   kubectl edit configmap/poscar-jarvis-config
   kubectl rollout restart deployment/poscar-jarvis
   ```

   A ConfigMap edit doesn’t trigger automatic restart; you must restart the deployment.

---

## Live verification (cluster-only)

The real Materials Project client and Voyager calls are **only verified in the cluster**, where secrets are mounted:

- `/api/diagnostics` checks MP connectivity (fetch `mp-149`), Voyager (one chat call), and S3 (write/read/delete).
- Locally, `/api/diagnostics` skips live calls when `DEV_MOCK=1`.

Do not rely on live API behavior during local development.
