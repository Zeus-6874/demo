#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD"
export DF_DATA_DIR="${DF_DATA_DIR:-$(cd .. && pwd)/data}"
mkdir -p "$DF_DATA_DIR/jobs" "$DF_DATA_DIR/models"
exec uvicorn main:app --host "${DF_HOST:-0.0.0.0}" --port "${DF_PORT:-8000}"
