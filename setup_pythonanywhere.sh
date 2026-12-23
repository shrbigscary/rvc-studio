#!/usr/bin/env bash
# RVC Studio — one-shot PythonAnywhere setup helper.
#
# Run this in a PythonAnywhere bash console AFTER you:
#   1. uploaded/synced the rvc-studio folder to ~/rvc-studio
#   2. created a virtualenv and activated it:
#        mkvirtualenv rvc-studio --python=python3.12
#
# Usage:
#   bash setup_pythonanywhere.sh                    # random keys
#   bash setup_pythonanywhere.sh --site-key SECRET  # protect the web UI
#
# It installs the dependencies, creates instance/config.json, verifies the
# app, and prints the exact WSGI snippet for the PythonAnywhere Web tab.

set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -f "$here/app.py" ]; then
  echo "error: app.py not found in $here — run this from the rvc-studio folder" >&2
  exit 1
fi

echo "==> installing dependencies"
pip install -r "$here/requirements.txt"

echo "==> configuring (python app.py setup "$*")"
python "$here/app.py" setup "$@"

echo
echo "Done. Next: PythonAnywhere Web tab -> Add a new web app -> Manual"
echo "configuration -> paste the WSGI snippet printed above -> Reload."
echo "Then verify:  python app.py selftest --url https://YOURNAME.pythonanywhere.com"
