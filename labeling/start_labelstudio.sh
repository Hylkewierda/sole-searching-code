#!/usr/bin/env bash
# Start Label Studio from labeling/.venv, serving images from data/ in this repo.
# Its database lives in labeling/ls-data, separate from any other Label Studio install.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/label-studio ]; then
  echo "labeling/.venv missing; run:" >&2
  echo "  uv venv --python 3.11 labeling/.venv && uv pip install --python labeling/.venv/bin/python -r labeling/requirements.txt" >&2
  exit 1
fi

mkdir -p ../data
export LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true
export LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT="$(cd ../data && pwd)"
export LABEL_STUDIO_BASE_DATA_DIR="$(pwd)/ls-data"

exec .venv/bin/label-studio start --port "${LS_PORT:-8081}" "$@"
