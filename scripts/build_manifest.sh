#!/usr/bin/env bash
# Build train/dev/test pose manifests from pose_metadata.csv. Run from project root.
set -euo pipefail
cd "$(dirname "$0")/.."

LIMIT="${LIMIT:-}"
LABELS="${LABELS:-data/raw/labels.csv}"
CMD=(python src/data/build_manifest.py)
if [[ -f "$LABELS" ]]; then
  CMD+=(--labels "$LABELS")
fi
if [[ -n "$LIMIT" ]]; then
  CMD+=(--limit "$LIMIT")
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"

# Build the gloss vocabulary from the freshly written train manifest.
python src/utils/vocab.py --train data/manifests/train.csv --out data/processed/gloss_vocab.json
