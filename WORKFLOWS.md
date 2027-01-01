# Materials workflows

**Builder** still handles one structure, with voice commands, history, Undo, the 3D viewer and POSCAR tools. Open **Workflow** to work with one or many cases. This is a private, single-user application. Keep both the web app and Studio behind a private connection. Anyone with access to the app and a run ID can read its files.

## Try a batch without credentials

In the repository root, use Python 3.12 and Node 20 or later. For a quick local preview with Docker, run the following.

```bash
docker build -t poscar-jarvis:workflow-preview .
docker run --rm -e DEV_MOCK=1 -p 127.0.0.1:8000:8000 poscar-jarvis:workflow-preview
```

Open [localhost:8000](http://localhost:8000). The [development instructions](README.md#running-locally-development) also work without Docker.

1. Select **Workflow → Use example → Run**. The offline fixture builds a 4×4×3 Ni(111) slab with one fixed bottom layer, five Cu fractions, and two seeds each.
2. Inspect the rows. Both pure endpoints have identical repeats, leaving eight distinct inputs out of ten requests. Select a mixed composition, then inspect **Analysis**, **VASP** and the original POSCAR.
3. Type **use 3 orderings**. The new revision requests 15 cases and prepares 11 distinct inputs. Use **Previous revision** to branch from an earlier result. Empty-command **Rerun** uses the stored plan and current settings, skipping the planner. It can launch a new Studio job.
4. Download **Export ZIP**. Mock mode has no live AI, paper retrieval, Materials Project or HPU calls. It also accepts uploaded VASP 5/6 POSCARs unchanged and can verify Studio results supplied manually. Arbitrary English edits require Voyager.

## Run the test version beside your existing app

Use [POSCAR-JARVIS-Voyager.yaml](k8s/preview/POSCAR-JARVIS-Voyager.yaml). This small manifest has just a Deployment and a Service. GitHub Actions builds and tests the app from the `codex/materials-workflow` branch and publishes the image as `ghcr.io/dragonwarrior100/poscar-jarvis:workflow-preview`. Kubernetes pulls the image at startup. The YAML contains no app source, build steps, Git credentials or API key values. It stays under Voyager's 128 KB limit.

1. Connect to the ASU VPN. In Voyager, select the Kubernetes project and namespace that hold `materials-project-keys`, `s3-workspace` and, for automatic pre-relaxation, the `gaudi-studio-web` Service.
2. For automatic batching or four HPUs, [upgrade Studio first](#four-hpus-on-voyager). Confirm the [preview image build](https://github.com/dragonwarrior100/poscar-jarvis/actions/workflows/voyager-preview.yml?query=branch%3Acodex%2Fmaterials-workflow) passed. In **YAML Manifest**, paste the entire JARVIS file including the `---` separator. Use the project's existing registry access or uncomment `imagePullSecrets` and use your existing registry Secret name. Validate and deploy. The Deployment and Service are both named `poscar-jarvis-test`. Both JARVIS preview variants request 4 CPUs and 2 GiB RAM.
3. Open the test Service on port **8888** using the private application link. If the portal has no link and you have kubectl access, run the port-forward below and open [localhost:8888](http://localhost:8888). The app has no built-in login. Use an isolated project with restricted network access. Do not expose this Service publicly.
4. Select **Workflow → Connection checks → Test connections**. Check for **Live results**. **Present** only confirms a Secret value was injected. The next rows test the actual services. **Copy summary** gives the check results without the prompt or credentials.
5. Leave **Gaudi MLIP** on **Skip** and turn literature review off for the first request. Try “Use Materials Project mp-149 to make a 2×2×2 supercell of bulk silicon. Prepare one VASP relaxation.” Inspect the structure and VASP tab. Turn on literature review and rerun to check the returned references.
6. When Studio is ready, select **Pre-relax all**, **Fixed cell**, a force target of **0.03 eV/Å**, and **Rerun** on the one-case plan. This starts actual Gaudi work. The cap is 1,000 FIRE steps, with early stopping on convergence. Verify the force, geometry and convergence status before VASP. **Export ZIP** before deleting or replacing the pod. The standard preview keeps server files on temporary storage. No Slurm job is submitted by the app.

```bash
kubectl -n YOUR_NAMESPACE port-forward service/poscar-jarvis-test 8888:8888
```

The checks make short model requests for Builder, Planner and Research, embed test text when enabled, look up silicon directly through Materials Project, query OpenAlex, check the Studio session page and test a disposable S3 object when storage is configured. They use fixed public inputs and never call the Studio launch or Slurm endpoints. A successful check does not establish scientific accuracy, HPU availability, full-text coverage or model quality. Both preview manifests allow five seconds per `/healthz` probe to check the web app even when keys are missing. `/readyz` still returns HTTP 503 without both keys.

- **Missing keys** — Confirm the namespace and the `ASU_API_KEY` and `MP_API_KEY` entries of `materials-project-keys`. Restart the test pod after changing Secrets. Never paste values into the chat or manifest.
- **S3 error** — Check the existing endpoint, bucket, access key ID and secret access key. Builder downloads use the POSCAR that is already displayed. The server writes a private copy under `POSCAR_DIR` (default `/tmp/poscar-jarvis-poscars`) before attempting an optional S3 backup. If disk writes fail the server falls back to worker memory. S3 backups do not include Workflow runs.
- **Studio unavailable** — Check the separate Studio Service on port 8888. In **Run → Tool activity**, look for the failed operation and HTTP code. If an upload lost its connection, check Studio for an accepted job before retrying.
- **ImagePullBackOff** — Check that the preview build published `workflow-preview` and that the pod references that tag.
- **Cleanup** — Delete only the `poscar-jarvis-test` Deployment and Service. If you deployed the old bundled pilot, its `poscar-jarvis-test-<digest>-<part>` ConfigMaps are unused after the new pod starts. Preserve all Secrets, Studio, and the production app.

### Refresh the preview

The [preview build](.github/workflows/voyager-preview.yml) runs on changes to app sources and build inputs on the workflow branch. It publishes the tested image under the `workflow-preview` tag in the public package. It leaves production tags alone. After a successful build, export your ZIP and restart the test Deployment in Voyager. A running pod keeps its existing image until replaced. With kubectl the equivalent commands are

```bash
kubectl -n YOUR_NAMESPACE rollout restart deployment/poscar-jarvis-test
kubectl -n YOUR_NAMESPACE rollout status deployment/poscar-jarvis-test
```

Use the checked-in YAML directly. For a reproducible copy with a specific image digest or a registry Secret name, use the optional helper with Python and PyYAML

```bash
python scripts/voyager_preview.py ../POSCAR-JARVIS-Voyager.yaml
# Optional flags: --digest sha256:<published-image-digest> --pull-secret <existing-name>
```

## Live setup on Voyager

The supplied [manifest](k8s/deployment.yaml) expects one application replica and two web workers sharing the same local workspace. It uses the existing `materials-project-keys` and `s3-workspace` Secrets. Keep the service private and use a port-forward. Avoid putting secrets in prompts, filenames, scripts or the browser.

| Configuration | Purpose |
| --- | --- |
| `ASU_API_KEY`, `VOYAGER_BASE_URL` | Server-side Voyager credentials and OpenAI-compatible base URL. |
| `VOYAGER_MODEL` | Existing Builder model, currently `glm-5-3`. |
| `WORKFLOW_PLANNER` | `kimi-k3-1-pro` selects materials tools for live natural-language workflow requests. |
| `WORKFLOW_RESEARCH` | `deepseek-v4-1-flash` summarizes retrieved evidence. |
| `WORKFLOW_EMBEDDING` | `qwen3-embedding-8b` reranks papers. Use `off` for lexical ranking. |
| `MP_API_KEY`, S3 configuration | Existing Materials Project lookup and single-build storage. |
| `OPENALEX_API_KEY` | Optional Secret entry for available open methods text. Check the account quota before enabling. |
| `GAUDI_STUDIO_URL` | Private service root, default in the manifest is `http://gaudi-studio-web:8888`. Set to an empty string for manual Studio transfer. |
| `WORKFLOW_DIR` | Private writable directory, default `/tmp/poscar-jarvis-workflows`. |

Model choices are configurable starting points. Test them on the target account. Missing or incompatible services surface in run notes. Use **Workflow → Connection checks** to test all configured workflow services. The older diagnostics page covers only the core services.

The following commands target the existing deployment **after** an approved merge and successful image build on main. Check the cluster context and namespace first. For a preview, use the separate test manifest or local container above. The repository's existing image workflow publishes production tags.

```bash
kubectl config current-context
kubectl get service gaudi-studio-web
kubectl apply -f k8s/deployment.yaml
kubectl rollout restart deployment/poscar-jarvis
kubectl rollout status deployment/poscar-jarvis
kubectl port-forward service/poscar-jarvis 8000:80
```

Leave `DEV_MOCK` unset for live operation. Start with a small known parent and **Skip**, inspect the generated inputs, then test one Studio case. Setting a Studio URL enables **Screen** by default when opening Workflow unless `WORKFLOW_DEFAULT_MODE=off` is set, as in the test manifest. Running it dispatches real HPU work. The app never calls Slurm itself.

## Keeping work across restarts

The browser keeps up to 50 Builder versions and 40 recent Workflow IDs on this device and site. Use a private browser profile. Saved data includes prompts, structures, settings, seeds and results. Browser storage can be disabled, full or cleared. Save valuable files separately.

- **Download POSCAR** uses the exact displayed structure, even when S3 is down.
- Workflow saves the last status while you watch. Keep the page open until **Saved in this browser** appears for a finished run. It saves case previews and VASP details. It can also save the ZIP, including generated Phoenix drafts, when no user profiles were supplied. Export archives containing uploaded scripts yourself. Profile storage remains opt-in.
- The browser can fetch 64 small case previews at a time. It saves them in the same groups of eight as earlier releases. Large structures and older servers use the smaller requests.
- **Reconnecting** means JARVIS is retrying the same run. A generic HTTP 404 can interrupt status checks without establishing whether the job exists. A missing case preview affects only that preview. Use **Check server** to retry immediately.
- If the server confirms the run is missing, **Saved copy** shows the read-only browser snapshot when available. Check Studio for an active job before starting another. **Use request** opens a draft with the original prompt and seed, with Gaudi off. Reattach any files and supply missing context for a revision.
- Older entries can contain just an ID. **Forget this run** removes an unavailable entry. **Clear** in Builder or Workflow removes that history from this browser. It leaves files on the server untouched.

For full revision history on the server across pod replacements, use the [persistent preview](k8s/preview/POSCAR-JARVIS-Persistent.yaml) instead of the standard preview. Apply the complete file in your private namespace. Both target the same Deployment and Service. Export existing temporary files before switching. They are not migrated automatically.

This optional manifest requests a 2 GiB ReadWriteOnce volume from the default StorageClass. It must support file locks, UID 1000 ownership and private file modes (0700 directories and 0600 POSCAR files). It mounts separate directories for Builder and Workflow. Keep the claim when restarting or upgrading. Run folders include uploaded scripts and have no automatic expiry. Monitor capacity and clean up inactive revisions as needed. If the claim cannot bind in your namespace, the standard preview can still use browser history.

When JARVIS restarts while monitoring a Studio job, reopen that run in **Workflow**. A status check can reconnect if the server still has the request, the validated inputs and the accepted Studio job ID. A single worker checks the same job and verifies its output. This works across pod replacement with the persistent preview. A browser snapshot alone cannot restore server files. Studio must still have the job. An interrupted literature review is flagged for review.

Recovery never resubmits a job. If the server stopped before saving the ID, check Studio directly before retrying. Earlier runs already marked failed or cancelled stay closed.

## Working in English

Start with a prompt, select the current Builder structure, or add POSCARs individually or as a folder. Builder replays its recipe and seed unless overridden. Upload the precise POSCAR if you need an exact historical file. Refer to files in the displayed order, starting with **upload 1**.

### Run a bulk alloy sweep

Open a new Workflow without attachments or a selected Builder parent. Set **Gaudi MLIP** to **Skip** and turn off **Literature review** to test generation alone. Click **FeNiZnCr · 2×2×2 FCC · 19,635 requested cases** to fill the editable prompt.

> build a 2x2x2 Ni FCC base structure then replace with FeNiZnCr for all compositions and do 3 arrangements per composition

Press Enter for the full run. For a shorter first test, append **in 25% steps** before pressing Enter. This gives 35 compositions and 105 requests. After a run, try **full grid**, **25% steps** or **use 2 replicas** as a revision.

Python builds a conventional 32-site Ni cell and counts the integer Fe, Ni, Zn and Cr populations that sum to 32. Zero counts are allowed. The full grid has 6,545 compositions × 3 orderings = 19,635 attempts. Each of the four pure endpoints has a single possible ordering, leaving at most 19,627 distinct inputs. The app skips exact repeats. Some remaining arrangements may be symmetry equivalent. All start on the same unrelaxed Ni lattice.

JARVIS checks every candidate and parses each generated POSCAR back into a structure. It reuses a bond graph analysis when the cell, site count and periodic bonds match. When the shortest bonds alone connect every site in three dimensions, additional bonds cannot change that classification. A mixture whose possible oxidation states are all strictly positive or all strictly negative has no charge-neutral assignment in that model. JARVIS can report that directly. Consecutive unrelaxed grid orderings with identical cell, species groups, counts and site positions can share VASP settings. Every arrangement keeps its own coordinates and validation record.

### What speeds up other workflows

- For substitutions on a fixed parent, JARVIS can reuse site replacements. It reruns the chemistry checks on every candidate. Within a batch, nearest-neighbor distances can be reused only for exactly matching lattice vectors, periodic boundaries and ordered fractional coordinates.
- With Gaudi set to **Skip**, JARVIS uses the validated POSCAR directly. When literature review is on, it waits for published methods before preparing the final VASP inputs.
- For Studio jobs, the original file stays available for recovery. Bulk preflight parses each input once. On import, JARVIS checks the returned geometry, constraints and selection. It reuses the input parse only when the returned POSCAR is identical. Screening groups still come from the original inputs.
- These changes affect preparation, import and export. They leave the MLIP force target, step count and VASP settings unchanged.

In a live Workflow, Voyager interprets the request and returns a short recipe. In offline demo mode a narrower parser handles simple FCC grids. A live run requires access to the configured model. Explicit file passthrough, repeating a saved plan and reusing Studio results can skip the model. Python expands the grid as it builds. The case list shows 50 rows per page and searches across generated cases. The entire grid runs as one workflow. Allow enough memory, disk space and time for the results and ZIP.

### How Workflow uses tools

Open **Run → Tool activity** to follow the planner, tool checks, retries and export. Expand earlier entries to see how the run started. Voyager can choose several tools in one turn, inspect measured results, then change or finish the plan.

For example, on the same 32-site parent, asking for every Fe/Ni/Zn/Cr/Co composition with two arrangements each requests 58,905 compositions and 117,810 attempts. Five pure endpoints have only one ordering. Inspect the measured count before using the results. The planner can retry if it drops explicit elements, repeats or replica counts from a recognized full grid. The app keeps large case records on disk and sends new rows to the browser during the build. The completed ZIP and browser copy still need space proportional to the number of cases.

1. **Choose a parent.** Use a Materials Project ID or search for a phase, select a prototype, construct a surface with ASE, match layers or reuse a previous series.
2. **Measure and check.** Python uses ASE and pymatgen to apply operations in order, count eligible sites and check that fractions give whole atoms. For model-planned batches it tests each adsorption alternative on the first ordering. A failed tool turn rolls back to the last good draft. The planner can repair the request or ask for clarification.
3. **Generate and review.** Python expands the validated recipe, checks each case and records individual failures. Use **Settings** to choose literature, Gaudi, VASP and script options. Planning cannot start an HPU job. The workflow can dispatch one after building if you enabled Studio. Slurm submission stays on the cluster.

Voyager may see the prompt, previous plan summary, Builder recipe, file names, phase candidates, measured cell lengths, composition and site counts. The planner receives neither uploaded coordinates nor submission scripts.

### Build a matched interface

In a new Builder chat or Workflow run, click **WS₂ on O-terminated quartz · 99 atoms** and press Enter. For a geometry test leave Gaudi on Skip and turn off literature review. Builder and the offline demo can use the bundled crystal data directly. In live Workflow, Voyager plans the stack and pymatgen checks the resulting geometry.

The example puts a 3×3 WS₂ monolayer on a 2×2 α-quartz (001) slab two oriented unit cells thick. Both materials can strain by up to 3%. The resulting 99-atom geometry has about −1.46% in-plane strain in quartz and +1.51% in WS₂. The exported cell contains 24 Si, 48 O, 9 W and 18 S atoms. Both exposed quartz planes contain four O atoms each. The 3.3 Å plane gap, 20 Å vacuum, unpassivated cleavage and lateral alignment are starting assumptions. Inspect the termination, relax the atoms and test slab thickness and vacuum convergence before using energies.

- Use “O-terminated” to select the top plane of a slab, or “both:O-terminated” to require oxygen on both faces. A stoichiometric cut keeps every atom and favors the same termination on the opposite face where available. This does not guarantee mirror symmetry or chemical stability. Mixed planes such as SrO and TiO2 use their reduced formula. An impossible request reports available faces.
- In Workflow, attach ordered, unconstrained POSCARs using Files. For example, with a bulk substrate first and a layered parent second, try “upload 2 on O-terminated upload 1 (001) with shared strain matching”. File numbers start at 1. Check the file order and Miller indices in the supplied lattice setting. Use explicit repeats and “exactly 99 atoms” to require a particular final count. For structures with adsorbates the parent and final checks must both pass, so use a maximum instead of an exact count when adding atoms.
- Try “increase the vacuum to 24 Å” or “set the gap to 3.5 Å” to revise the stack. When the Builder parent is selected in Workflow, “use current structure” reuses the intent.
- “WS2 on alpha-quartz (001) with max strain 3%” keeps the substrate rigid. The small 2×2 / 3×3 match needs about 3.0126% in the film, so the strict 3% test fails. Decide whether to allow more strain or share it.
- The interface builder supports two to four untwisted ordered sheets and slabs. Its bounded integer search has a 400-atom ceiling per matched structure and a 20-second search budget. A missed match does not prove no supercell exists. Use explicit MP IDs and surface indices for other crystals, or supply an already assembled POSCAR for disordered interfaces, special passivation, reconstructed surfaces or twist.

### Troubleshoot planning

If the run stops at zero cases, check **Run → Tool activity** and **Run notes**. A timeout here can occur while interpreting the prompt or checking a parent. The planner allows up to five turns and two validation retries. A 90-second inactivity timer resets on each tool or model progress event. There is no shared 90-second deadline for the whole conversation. The model can put a valid output block next to its build intent or inside it. Conflicting settings must be corrected. Free-text assumptions can exceed the 120-character label limit. For other schema errors JARVIS sends the failing field and accepted argument names back to the model. A request already sent upstream may still finish. Temporary service errors, timeouts or empty responses can trigger one fallback to the Builder model per attempt. For HTTP 401 or 403, check Voyager access and the deployment Secret. **Edit request** opens a fresh draft. Reattach files and reselect Gaudi if needed.

### Try a catalyst or defect study

**Catalyst screen**

> Use ASE to build a 4×4×3 Ni(111) slab with 20 Å total vacuum. Fix the bottom layer. Replace 0, 25, 50, 75 and 100 percent of the top Ni plane with Cu. Generate three random orderings per composition. For each ordering include a clean reference and C-bound CO on top site zero at 1.9 Å.

**Follow-up**

> Keep the same cell and bottom layer. Only repeat 25 and 50 percent Cu. Add a bridge CO alternative at 1.8 Å. Preserve each adsorption-site type as a separate screening family.

**Other requests**

- Find anatase TiO2 in Materials Project. Use pymatgen to build a 3×3×1 supercell and remove one oxygen. Make four vacancy realizations.
- Stack monolayer MoS2 and WS2 with at most 3 percent in-plane strain, a 3.2 Å gap and 20 Å total vacuum.
- In upload 1 and upload 2, replace half the Mo with W and generate six orderings per parent.

Inspect the plan and case assumptions in the export. A difficult request may require clarification, an explicit polymorph or a prebuilt parent. Generated slabs retain the host lattice across compositions. Surface plane selection groups host sites within 0.4 Å along +z. Explicit indices are zero-based before POSCAR species grouping. Adsorbates are separate alternatives with a specified anchor and initial height. Molecular orientation and metastability require physical review. The same ordering seed is used for each clean/adsorbed pair. Random draws may produce symmetry-equivalent structures and carry no SQS guarantee. Identical generated inputs within a family are skipped. Uploaded duplicates are retained for archive reconciliation.

The limits of 2,000 sites per case and 32 MiB of uploaded POSCAR text per run still apply. Fractions must correspond to integer counts. A 25% substitution on ten sites is rejected. Increase the cell or change the fraction. Amorphous generation, charge-state workflows, NEB, MD and catalytic activity prediction are outside this planner. For complex geometries, use your own ordered parent POSCARs.

## Gaudi and literature

### Four HPUs on Voyager

Let active jobs finish and export the results before replacing either pod. Apply the updated standalone `Gaudi-VASP-Studio-Voyager-Batch.yaml` to `gaudi-studio-web` first. A restart alone keeps the previous Studio code and resource requests. Once Studio is ready, [refresh the JARVIS preview](#refresh-the-preview) and reload the page. Some older Studio versions still reject uploads over 6,000 files.

Studio reserves four Gaudi HPUs, 12 CPUs and 112 GiB of host RAM on one node, even when idle. Each worker has a three-thread CPU budget. The separate JARVIS preview brings the combined requests to 16 CPUs and 114 GiB. Check allocatable resources and namespace quotas if either pod stays Pending.

JARVIS reads `X-Studio-HPUs` from the Studio session response before submitting. It uses up to four workers, one per HPU, bounded by the input count. An absent or invalid header defaults to one. Studio balances distinct structures by atom count, then merges results before shortlisting. Watch **Run → Tool activity** for worker progress.

**Batch per HPU → Auto** starts at up to three structures per worker. Each worker times real relaxation steps separately for each atom count and cell mode. It tests larger and smaller groups, counts useful steps only until each structure converges, and periodically retests nearby sizes. Small runs may finish before there is enough work to compare sizes.

- The worker tries up to 16 structures and 512 atoms together. An individual larger structure runs alone. When peak memory readings are available, it estimates a size with 20% headroom. Otherwise it uses timing and the same size limits. A recoverable out-of-memory error splits the group and lowers the worker's ceiling for that size and cell mode. A failed numerical cross-check stops the job.
- **Run → Auto batch** shows each worker's recent best size for its latest group and how many splits occurred. The Studio ZIP records per-case batch sizes and a worker summary. Tuning leaves precision, the force target and FIRE step limit unchanged.
- Use **Manual** to request a fixed batch size. Older Studio deployments without the `X-Studio-Auto-Batch` capability run the fixed size instead. JARVIS flags unconfirmed tuning in the run notes.

To measure throughput, run the same large input set in Studio with **Gaudi chips** set to **1**, then **4**. Keep the model, cell policy, force target, step limit and batch per HPU identical. Compare elapsed time and structures per minute after warm-up. Check convergence, final forces, energies, geometries and shortlist membership by input. One structure uses one HPU. Uneven convergence, startup, transfers and serial processing mean a 4× speedup is not guaranteed.

### Relaxation and transfer

- **Skip** prepares original geometries. For a manual transfer that fits one Studio upload, unpack the export, select only its `studio/` directory in Studio, keep the same cell policy and import its downloaded ZIP under **Run**. Manual import requires one archive covering the full original input set. For larger runs, enable **Screen** or **Pre-relax all** so JARVIS can submit and reconcile multiple batches automatically. The importer checks original byte hashes, coordinates of frozen atoms, species order, constraints, cell policy, shortlist consistency and force convergence.
- **Pre-relax all** retains every valid converged Studio result. **Screen** uses Studio's within-group shortlist, including any diversity selections. Keep is a per-group low-energy target. Studio may add a diverse structure. Use separate families for competing controls that must survive. The simple unchanged-upload path uses one family, with additional grouping by Studio. For mandatory controls, use **Pre-relax all** or separate runs.
- Choose a model that covers the chemistry. Fixed cells are the default. Cell relaxation requires unconstrained bulk input. JARVIS requests up to 1,000 FIRE steps per structure, with early stopping at the force target. Local cancel stops subsequent processing and polling. Check the Studio job ID for already launched work. JARVIS has no elapsed time limit for waiting on a busy HPU or following an accepted job. The former `GAUDI_TIMEOUT_SECONDS` setting is ignored. Studio and cluster policies still apply.
- Studio can explicitly report that the HPU is busy. JARVIS waits longer between submission attempts, up to 30 seconds. An interrupted or ambiguous submission is never automatically repeated. JARVIS retries temporary connection errors on status checks and downloads, with up to 30 seconds between attempts. Individual network operations still have a 50-second timeout. **Cancel** stops local retries.
- **Studio uploads** have no file-count limit in the updated versions. The Studio web page accepts up to 60 MiB of selected files. The server accepts up to 64 MiB per encoded JSON request. JARVIS targets 20 MiB per automatic upload and sends larger runs in sequence. **Screen** keeps each family and composition together even if the group exceeds the target. If a single group exceeds 64 MiB, use **Pre-relax all** or reduce the orderings for that group.
- **Example** — A 2×2×1 conventional FCC Ni cell has 16 eligible sites. For Fe/Ni/Zn/Cr/Co, **Run notes** report 4,845 compositions and 9,690 requested cases at two arrangements each. Each pure endpoint has only one ordering. Skipping those five duplicates leaves 9,685 structures. Their `POSCAR` and `case.json` files fit in one automatic upload of 19,370 files.
- Each downloaded ZIP is limited to 64 MiB and 256 MiB when expanded. The importer rejects duplicate names and allows 64 entries plus eight per submitted case. The limit for `plan.json` is the larger of 4 MB and 1 KiB per case. For `results.json` it is the larger of 8 MB and 2 KiB per case. Exact result sizes are unknown until download.
- Batch numbers appear in **Tool activity**. **No Studio result** means JARVIS has no verified result to stage for that case. Verified batches can still be exported if a later one fails. After a restart JARVIS can recheck earlier downloads and reconnect to a known accepted job. Recovery never sends new submissions. Check remaining inputs and Studio job IDs before starting another run.
- A failed Studio transfer leaves the validated originals available and withholds unverified VASP starts. Nonconverged or chemically flagged cases are held for review. Check for reconstruction and compare representative cases with DFT. MLIP energies are only comparable inside a compatible group. Never rank different compositions by total energy or infer activity from a screening rank.
- For a completed Studio run, **Settings → VASP settings → Reuse Studio results** reapplies the VASP settings and script profiles to the validated selection without a planner or HPU call. This keeps the original seed and geometries. Use **Revise** for structural changes.

### Literature review for VASP

New **Workflow** runs search for VASP methods after validating the inputs and before any Studio dispatch. This also works with **Gaudi MLIP → Skip**. Importing results or reusing Studio results can reuse the sources for those inputs. The research agent does not analyze relaxation energies or geometries in this mode. Studio still checks convergence and screens results independently.

1. Enable **Literature review**. JARVIS groups independent element sets in pairs for separate searches. A composition sweep over one alloy family shares one study across the grid. Each study searches up to four terms on OpenAlex and the first two on Europe PMC. Ranking selects up to six papers. Available open Europe PMC text works without a key. An optional `OPENALEX_API_KEY` enables up to three additional OpenAlex full-text lookups among the selected papers.
2. Open **Papers** for reported values, sources and excerpts. Public queries contain formulas, element symbols and fixed terms. Disable literature review for confidential compositions. ASU services receive topic and prompt context and bibliographic text or passages for ranking and summaries. Numeric inputs come from matching source text, never from model prose or a title alone. A search can miss a relevant paper. Service failures can mark the run partial while preserving the inputs.
3. Select a case and open **VASP**. The source numbers identify values actually used. For each parameter, an exact stoichiometric match takes priority over a chemical family with the same elements. A shared alloy sweep uses family evidence across its endpoints, so a paper about one composition cannot set that composition's cutoff alone. Check the phase, PAW datasets, functional and calculation type against the original paper.

**User choices take priority.** Leave ENCUT and Δk blank for automatic settings. Conflicting known geometries are excluded. An unknown geometry can inform only the cutoff and electronic tolerance. Among eligible values at the same match level, JARVIS prefers the stricter value. Without a compatible paper it keeps the calculation defaults.

| Parameter | Default | Automatic use of reported values |
| --- | --- | --- |
| ENCUT | Larger of 500 eV and 1.3 × maximum supplied batch ENMAX, rounded up | At least this floor and at most 1,500 eV |
| EDIFF | 10⁻⁶ eV | 10⁻¹⁰ to 10⁻⁶ eV |
| EDIFFG | −0.03 eV/Å for ionic relaxation | Force magnitude 0.001 to 0.03 eV/Å, written as a negative value |
| KSPACING | 0.22 Å⁻¹ | 0.05 to 0.22 Å⁻¹ for periodic systems, used to calculate the explicit mesh |

JARVIS builds a Γ-centered KPOINTS mesh from the final reciprocal vectors including 2π, with one point along vacuum axes. A reported mesh is for reference only because it depends on the original cell. Automatic geometry uses an 8 Å empty-gap heuristic. Verify porous cells, spin order, dispersion, dipoles, U, SOC and convergence. The starting calculation uses PBE and keeps the cell fixed for ionic relaxation. Set common PAW labels and ENMAX values from the licensed datasets for the entire batch. Missing values are flagged.

For API clients, the new web defaults are `research: true`, `research_mode: "vasp"`, `auto_batch: true` and `settings.generate_submit: true`. Set `settings.spacing_locked: true` to pin the default 0.22 Å⁻¹ explicitly. For compatibility, omitting these new fields from a direct API request retains the legacy advisory review with optional post-relaxation comparisons, manual batching and no generated script.

## VASP and ASU handoff

With no uploaded profiles, **Slurm scripts → Generate Phoenix CPU script** adds an editable `submit.sh` to each selected case. The draft requests 1, 2, 4 or 8 Broadwell nodes based on atom count and estimated workload. It assumes 28 MPI ranks and 64 GiB per node, a 24-hour allocation, Omni-Path and `vasp/oneapi-6.5.1`. Confirm your account, partition, runtime, resources and installed binary against the [ASU Phoenix guidance](https://docs.rc.asu.edu/vasp/). The script checks for required files and earlier outputs. Review it before submission.

Upload your own single-case Slurm scripts with Unix line endings, a shebang and SBATCH directives. Each runs from the case folder. Set inclusive atom, full mesh point, ENCUT and optional relative work bounds using the range you benchmarked. The work estimate scales with atom count, full mesh, estimated plane waves and spin channels. It is not a walltime or memory guarantee. Unset limits are unrestricted. The tightest matching bounds win, with input order breaking ties. Direct `vasp_gam` commands are excluded for multi-point meshes. Leave no ambiguity around wrappers. Supplying profiles disables the generated fallback. If nothing matches the final settings, the app exports inputs without a script.

In the exported ZIP, use `cases.csv` to locate a case ID.

- `VASP/<id>/` contains the selected POSCAR, INCAR, KPOINTS, POTCAR.spec and a generated or matched submit.sh when enabled and available.
- `all/<id>/` preserves the original, case record and any `recommendation.json` with settings, reasons, warnings and applied source numbers.
- `review.md` and `workflow.json` preserve the citations and research results. `studio/` holds the separate MLIP inputs. No licensed POTCAR is included.

Unpack to a clean private directory on the cluster. Use Python 3.10 or later and point `PAW_ROOT` at the directory containing each `<label>/POTCAR`. Set `APPROVED_SCRIPTS` to a separate directory of reviewed .sh, .slurm or .sbatch files. Run the bundled helper from the extraction root.

```bash
python3 jarvis_stage.py VASP --potentials "$PAW_ROOT" --trusted "$APPROVED_SCRIPTS" --check
```

This verifies the entire batch without writing or submitting. Omit `--trusted` to check only inputs and potentials when scripts are missing. Remove `--check` to assemble local POTCARs. The following separate command also submits every case, so use it only after reviewing the batch and resource budget.

```bash
python3 jarvis_stage.py VASP --potentials "$PAW_ROOT" --trusted "$APPROVED_SCRIPTS" --submit
```

Submission requires byte-identical approved scripts, including generated drafts. Review each distinct script and keep the approved copy outside the extracted directory. If you edit a draft, use the same reviewed bytes in each applicable case and the trusted directory. The helper records attempts in `.jarvis-sbatch` per folder. If submission is interrupted, check the scheduler receipts before retrying. An earlier submission can succeed even if a later one fails.
