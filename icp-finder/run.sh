#!/usr/bin/env bash
# Start ICP Finder locally.
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

pip install -q -r requirements-local.txt

if [[ ! -f .env ]]; then
  cp .env.example .env
  echo ""
  echo "Created .env from .env.example."
  echo "Edit icp-finder/.env and set NVIDIA_API_KEY=nvapi-... then re-run."
  echo "Get a key at: https://build.nvidia.com/"
  exit 1
fi

if grep -qE '^NVIDIA_API_KEY=(nvapi-your-key-here)?[[:space:]]*$' .env \
  || grep -qE '^NVIDIA_API_KEY=$' .env; then
  echo "NVIDIA_API_KEY is missing or still a placeholder in .env."
  echo "Paste a real key from https://build.nvidia.com/ into icp-finder/.env"
  exit 1
fi

echo "Starting Streamlit UI at http://localhost:8501"
echo "Vercel / API entrypoint is app.py (FastAPI)."
exec streamlit run streamlit_app.py --server.headless true
