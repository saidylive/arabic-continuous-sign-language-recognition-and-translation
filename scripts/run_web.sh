#!/usr/bin/env bash
# Launch the web UI (webcam + video upload -> gloss -> Arabic). Run from project root.
#   RECOG_CKPT=checkpoints/best_conformer.pt TRANSLATOR=small_transformer bash scripts/run_web.sh
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONPATH=.
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
RECOG_CKPT="${RECOG_CKPT:-checkpoints/best.pt}"
TRANSLATOR="${TRANSLATOR:-small_transformer}"

echo "Recognizer: $RECOG_CKPT | Translator: $TRANSLATOR | http://$HOST:$PORT"
RECOG_CKPT="$RECOG_CKPT" TRANSLATOR="$TRANSLATOR" \
  python -m uvicorn src.web.app:app --host "$HOST" --port "$PORT"
