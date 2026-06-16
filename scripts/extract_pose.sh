#!/usr/bin/env bash
# Extract MediaPipe Holistic keypoints for a split. Run from project root.
set -euo pipefail
cd "$(dirname "$0")/.."

SPLIT="${1:-train}"
LIMIT="${LIMIT:-}"

CMD=(python src/features/extract_pose.py --split "$SPLIT")
if [[ -n "$LIMIT" ]]; then
  CMD+=(--limit "$LIMIT")
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"
