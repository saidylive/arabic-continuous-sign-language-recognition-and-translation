#!/usr/bin/env bash
# Load & standardize the Isharah-2000 pose PKL. Run from the project root.
#   PKL=path/to/pose.pkl LABELS=path/to/labels.csv LIMIT=20 bash scripts/load_pose.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PKL="${PKL:-data/raw/pose_data_isharah2000_hands_lips_body.pkl}"
LABELS="${LABELS:-}"
LIMIT="${LIMIT:-}"

CMD=(python src/data/load_pose_pkl.py --input "$PKL")
if [[ -n "$LABELS" ]]; then
  CMD+=(--labels "$LABELS")
fi
if [[ -n "$LIMIT" ]]; then
  CMD+=(--limit "$LIMIT")
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"
