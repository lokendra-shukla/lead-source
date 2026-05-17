#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

python_cmd=""
if command -v python3 >/dev/null 2>&1; then
  python_cmd="python3"
elif command -v python >/dev/null 2>&1; then
  python_cmd="python"
else
  echo "Python 3.11+ is required, but Python was not found."
  exit 1
fi

major_minor="$($python_cmd - <<'PY'
import sys
print(f"{sys.version_info.major}.{sys.version_info.minor}")
PY
)"

version_ok="$($python_cmd - <<'PY'
import sys
print("yes" if sys.version_info >= (3, 11) else "no")
PY
)"

if [ "$version_ok" != "yes" ]; then
  echo "Python 3.11+ is required. Found Python $major_minor."
  exit 1
fi

echo "Using Python $major_minor"

if [ ! -f ".env" ]; then
  echo ".env not found. Creating it from .env.example. Update it if your MySQL credentials differ."
  cp .env.example .env
fi

mkdir -p data/uploads data/processed data/validation_reports logs
[ -f logs/app.log ] || touch logs/app.log

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment in .venv"
  "$python_cmd" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt

echo "Starting Lead Quality Dashboard"
streamlit run app.py
