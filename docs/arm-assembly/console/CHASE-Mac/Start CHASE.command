#!/bin/bash
set -e
cd "$(dirname "$0")"
PY="../.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "Place CHASE-Mac inside Desktop/CHASE-Arm beside .venv. See README.md."
  exit 1
fi
exec "$PY" chase.py
