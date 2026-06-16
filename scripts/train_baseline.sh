#!/usr/bin/env bash
# Train the BiLSTM+CTC baseline. Run from project root.
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG="${CONFIG:-configs/baseline.yaml}"
echo "Training with config: $CONFIG"
python src/training/train_ctc.py --config "$CONFIG"
