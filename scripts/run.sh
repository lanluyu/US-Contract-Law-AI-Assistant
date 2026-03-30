#!/usr/bin/env bash
# Run the US Law AI Assistant using the 'lang' conda environment
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo "Starting US Law AI Assistant..."
conda run -n lang python -m uvicorn src.main:app \
  --host 0.0.0.0 \
  --port 8010 \
  --reload \
  --log-level info
