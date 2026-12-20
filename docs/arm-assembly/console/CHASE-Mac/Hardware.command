#!/bin/bash
set -e
cd "$(dirname "$0")"
PY="../.venv/bin/python"
if [ ! -x "$PY" ]; then
  echo "Place CHASE-Mac inside Desktop/CHASE-Arm beside .venv. See README.md."
  exit 1
fi
PORT="${1:-${CHASE_PORT:-}}"
if [ -z "$PORT" ]; then
  echo 'Pass the verified device path as the first argument.'
  exit 2
fi
"$PY" chase.py --dry --port "$PORT"
exec "$PY" chase.py --hardware --port "$PORT"
