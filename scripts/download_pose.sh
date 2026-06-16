#!/usr/bin/env bash
# Download / inspect the Isharah Pose subset and materialize pose .npy + metadata.
# Run from the project root.
set -euo pipefail
cd "$(dirname "$0")/.."

SUBSET="${SUBSET:-Isharah-1000}"
LIMIT="${LIMIT:-}"

CMD=(python src/data/download_pose_dataset.py --subset "$SUBSET")
if [[ -n "$LIMIT" ]]; then
  CMD+=(--limit "$LIMIT")
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"
