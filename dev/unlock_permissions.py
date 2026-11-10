"""Let the coding agents run commands without asking. Edits the config INSIDE the container only."""
import json
import pathlib
import sys

path = pathlib.Path.home() / ".config" / "opencode" / "opencode.json"
if not path.exists():
    sys.exit("opencode.json not found. Run the Voyager install command first.")

cfg = json.loads(path.read_text())
cfg.setdefault("permission", {})["bash"] = "allow"
for name in ("backend-coder", "quick-draft", "frontend-coder"):
    agent = cfg.get("agent", {}).get(name)
    if agent is not None:
        agent.setdefault("permission", {})["bash"] = "allow"
path.write_text(json.dumps(cfg, indent=2))
print("Done. backend-coder, quick-draft and frontend-coder can now run commands without asking.")
print("The orchestrator still only plans and delegates.")
