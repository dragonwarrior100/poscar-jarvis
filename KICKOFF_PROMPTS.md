# Prompts to paste into opencode (one phase at a time)

Paste these into the **orchestrator** agent. Wait for each phase to finish and pass review
before sending the next one. If something breaks, paste the error and say "fix it".

---

**Phase 0**
> Read AGENTS.md fully. Execute Phase 0: @quick-draft scaffolds backend/ (FastAPI, pyproject.toml)
> with /healthz, /readyz, DEV_MOCK mode and the /api/diagnostics endpoint exactly as described
> in AGENTS.md §3 and §8. Do not make any live API calls; there are no keys on this machine.
> Run only the offline tests. Then tell me the exact commands to build the image, push it, and
> deploy to Kubernetes, and what to paste back from /api/diagnostics.

**Phase 1**
> Phase 0 passed (results below). Execute Phase 1 with @api-designer per AGENTS.md §4 and §8.
> Then have @code-critic review it against the spec.

**Phase 2**
> Execute Phase 2 with @backend-coder, split into the five tasks listed in AGENTS.md §12.
> Every operation in §5 Phase 1 needs a unit test using saved fixtures, no network.
> Run pytest after each task and show me the results. @code-critic reviews each task.

**Phase 3**
> Execute Phase 3 with @backend-coder. The interpret prompt must include at least 10 worked
> examples. Implement the validation-error retry loop. Then @code-critic reviews.

**Phase 4**
> Execute Phase 4 with @quick-draft: write the eval set, `python -m app.eval`, and k8s/eval-job.yaml.
> Tell me how to run the Job in the cluster and read its logs. I'll paste the score and failures
> back, and you improve prompts/interpret.md until the score is ≥ 90%.

**Phase 5**
> Execute Phase 5. First @quick-draft scaffolds frontend/ (Vite + React + TS, Tailwind,
> 3dmol) and runs npm install. Then @frontend-coder builds the UI per AGENTS.md §9 in small
> tasks: layout shell, viewer, command bar + useVoice hook, panels. Then tell me how to run
> backend + frontend locally so I can try it.

**Phase 6**
> I've attached screenshots. @visual-critic, review them against §9 and list fixes;
> then @frontend-coder applies them.

**Phase 7–8**
> Execute Phase 7 then Phase 8. Give me the exact docker build/push and kubectl commands.
