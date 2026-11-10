#!/usr/bin/env bash
# One-time setup inside Fedora 43 on WSL. Run AFTER installing the opencode RPM.
# Usage:  bash setup-fedora.sh            (Windows username defaults to "aiden")
#         bash setup-fedora.sh otheruser
set -euo pipefail
WINUSER="${1:-aiden}"
WINHOME="/mnt/c/Users/$WINUSER"

[ -d "$WINHOME" ] || { echo "Can't see $WINHOME. Run this BEFORE locking WSL down."; exit 1; }

echo "==> Installing system packages (asks for your Fedora password)"
sudo dnf install -y git nodejs npm gcc gcc-c++ make python3 python3-pip
HAVE312=0
if sudo dnf install -y python3.12; then HAVE312=1; else
  echo "python3.12 not in Fedora's repo, will use uv to get it instead"
  sudo dnf install -y uv
fi

echo "==> Copying project from your Windows Desktop"
SRC=""
for d in "$WINHOME/OneDrive/Desktop" "$WINHOME/Desktop"; do
  [ -d "$d/poscar-jarvis" ] && { SRC="$d/poscar-jarvis"; break; }
done
[ -n "$SRC" ] || { echo "Couldn't find poscar-jarvis on your Windows Desktop."; exit 1; }
mkdir -p ~/poscar-jarvis
cp -r "$SRC"/. ~/poscar-jarvis/
cd ~/poscar-jarvis
# Docker sandbox files aren't needed in WSL
rm -f start-agent.ps1 dev/Dockerfile.agent dev/entrypoint.sh dev/welcome.sh
rm -f deployment.yaml  # stray copy, the real one is in k8s/

echo "==> Copying Voyager plugin + agent team from Windows opencode"
WINCFG="$WINHOME/.config/opencode"
mkdir -p ~/.config/opencode/plugins
cp "$WINCFG/opencode.json" ~/.config/opencode/
cp "$WINCFG/plugins/voyager.ts" ~/.config/opencode/plugins/
[ -f "$WINCFG/package.json" ] && cp "$WINCFG/package.json" ~/.config/opencode/

echo "==> Letting coding agents run commands without asking"
python3 dev/unlock_permissions.py

echo "==> Python 3.12 virtualenv + git"
if [ "$HAVE312" = "1" ]; then python3.12 -m venv .venv; else uv venv --python 3.12 .venv; fi
git init -q

echo "==> Locking WSL off from Windows (takes effect after: wsl --shutdown)"
sudo python3 - << 'PY'
import configparser, os
p = "/etc/wsl.conf"
c = configparser.ConfigParser()
c.optionxform = str
if os.path.exists(p):
    c.read(p)
for sec, kv in {"automount": {"enabled": "false", "mountFsTab": "false"},
                "interop": {"enabled": "false", "appendWindowsPath": "false"}}.items():
    if not c.has_section(sec):
        c.add_section(sec)
    for k, v in kv.items():
        c.set(sec, k, v)
with open(p, "w") as f:
    c.write(f)
PY

cat << 'MSG'

All set. Now:
  1. Type: exit
  2. In Windows PowerShell:  wsl --shutdown
  3. Reopen Fedora and check:  ls /mnt/c     (should be empty or "No such file")
  4. cd ~/poscar-jarvis
  5. opencode auth login     (choose ASU Voyager, paste the link into your browser)
  6. opencode
MSG
