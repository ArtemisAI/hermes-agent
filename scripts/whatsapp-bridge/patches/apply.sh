#!/usr/bin/env bash
# Apply ArtemisAI Baileys patches to the installed node_modules tree.
#
# Idempotent: checks whether each patch is already applied before re-applying,
# so repeated runs (e.g. from npm postinstall) are safe.
#
# Why this exists: Baileys 7.0.0-rc.9 — which hermes-agent currently pins via
# commit sha — has three auth handshake bugs that break pairing and login.
# See patches/baileys-rc9-auth.patch and openclaw#19907 for the full writeup.
#
# Run manually:  bash scripts/whatsapp-bridge/patches/apply.sh

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bridge_dir="$(dirname "$here")"
baileys_dir="$bridge_dir/node_modules/@whiskeysockets/baileys"

if [[ ! -d "$baileys_dir" ]]; then
  echo "[patches] Baileys not found at $baileys_dir — nothing to patch yet."
  exit 0
fi

patch_file="$here/baileys-rc9-auth.patch"

# --dry-run -R succeeds only when the patch is already applied.
if (cd "$bridge_dir" && patch -p1 --dry-run -R --silent <"$patch_file") >/dev/null 2>&1; then
  echo "[patches] baileys-rc9-auth already applied — skipping."
  exit 0
fi

echo "[patches] Applying baileys-rc9-auth.patch ..."
(cd "$bridge_dir" && patch -p1 --silent <"$patch_file")
echo "[patches] ✓ baileys-rc9-auth applied."
