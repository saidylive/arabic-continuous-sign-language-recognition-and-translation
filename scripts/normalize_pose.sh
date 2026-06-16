#!/usr/bin/env bash
# Normalize pose sequences for a split into data/processed/normalized/.
# Optional: training also normalizes on-the-fly, so this is for caching/inspection.
# Run from project root.
set -euo pipefail
cd "$(dirname "$0")/.."

SPLIT="${1:-train}"
LIMIT="${LIMIT:-}"

CMD=(python src/features/normalize_pose.py --split "$SPLIT")
if [[ -n "$LIMIT" ]]; then
  CMD+=(--limit "$LIMIT")
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"
