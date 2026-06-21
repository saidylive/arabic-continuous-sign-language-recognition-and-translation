"""FastAPI web app: webcam / video-upload -> pose -> gloss (CTC) -> Arabic.

Pose extraction runs server-side with the same MediaPipe Holistic 86-joint layout the
models were trained on, so the browser only uploads video (a recorded webcam clip or a
file). The recognizer architecture (bilstm_ctc / conformer_ctc) is auto-detected from the
checkpoint; the translator backend is selectable (small_transformer / mt5).

Run:
    pip install -r requirements.txt        # fastapi, uvicorn, python-multipart, opencv, mediapipe
    RECOG_CKPT=checkpoints/best_conformer.pt uvicorn src.web.app:app --reload
    # open http://127.0.0.1:8000

Env config:
    RECOG_CKPT        recognizer checkpoint (default checkpoints/best.pt)
    TRANSLATOR        small_transformer | mt5   (default small_transformer)
    TRANSLATOR_CKPT   small-transformer checkpoint (default checkpoints/translation_small_transformer.pt)
    USE_LIPS          1/0 — include FaceMesh lips in pose (default 1)
"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Isharah Realtime Translator")
STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

RECOG_CKPT = os.environ.get("RECOG_CKPT", "checkpoints/best.pt")
TRANSLATOR = os.environ.get("TRANSLATOR", "small_transformer")
TRANSLATOR_CKPT = os.environ.get("TRANSLATOR_CKPT", "checkpoints/translation_small_transformer.pt")
USE_LIPS = os.environ.get("USE_LIPS", "1") != "0"

_STATE: dict = {}

# 86-joint layout (slices into the per-frame 172-d vector reshaped to [86, 2]).
POSE_LAYOUT = {"right_hand": [0, 21], "left_hand": [21, 42], "lips": [42, 61], "body": [61, 86]}


def _pose_payload(pose, max_frames: int = 24):
    """Downsample raw [T, 172] pose to a small [n, 86, 2] list for the browser overlay."""
    import numpy as np

    t = int(pose.shape[0])
    if t == 0:
        return []
    n = min(t, max_frames)
    idx = np.linspace(0, t - 1, n).round().astype(int)
    sub = pose[idx].reshape(n, -1, 2)
    return np.round(sub, 4).tolist()


def get_recognizer():
    """Lazy-load and cache the recognizer model + vocab + config."""
    if "model" not in _STATE:
        if not Path(RECOG_CKPT).exists():
            raise HTTPException(503, f"Recognizer checkpoint not found: {RECOG_CKPT}. "
                                     "Set RECOG_CKPT to your trained best.pt.")
        from src.app.inference import load_model

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, vocab, cfg = load_model(RECOG_CKPT, device)
        _STATE.update(model=model, vocab=vocab, cfg=cfg, device=device)
    return _STATE["model"], _STATE["vocab"], _STATE["cfg"], _STATE["device"]


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC / "index.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health() -> dict:
    arch = _STATE.get("cfg", {}).get("model", {}).get("name") if "cfg" in _STATE else None
    return {
        "status": "ok",
        "recognizer_checkpoint": RECOG_CKPT,
        "recognizer_loaded": "model" in _STATE,
        "recognizer_arch": arch,
        "translator_default": TRANSLATOR,
        "device": str(_STATE.get("device", "cpu")),
    }


@app.post("/api/translate")
def translate(file: UploadFile = File(...), backend: str = Form(None)):
    """Video clip (webcam recording or upload) -> {gloss, arabic, frames, seconds}."""
    data = file.file.read()
    if not data:
        raise HTTPException(400, "Empty upload.")

    model, vocab, cfg, device = get_recognizer()
    from src.app.inference import predict_gloss_from_pose
    from src.features.extract_pose_live import extract_video
    from src.translation.gloss_to_arabic import translate as to_arabic

    suffix = Path(file.filename or "clip.webm").suffix or ".webm"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name

        t0 = time.time()
        try:
            pose = extract_video(tmp_path, use_lips=USE_LIPS)
        except ImportError as e:
            raise HTTPException(503, f"Pose extraction unavailable: {e}")
        if pose is None or pose.shape[0] == 0:
            return JSONResponse(
                {"gloss": "", "arabic": "", "frames": 0,
                 "note": "No frames / pose detected (hands not visible, or unreadable video)."}
            )

        gloss = predict_gloss_from_pose(pose, model, vocab, cfg, device)
        be = backend or TRANSLATOR
        arabic = to_arabic(gloss, backend=be, checkpoint=TRANSLATOR_CKPT) if gloss.strip() else ""
        return {
            "gloss": gloss,
            "arabic": arabic,
            "frames": int(pose.shape[0]),
            "backend": be,
            "seconds": round(time.time() - t0, 2),
            "pose": _pose_payload(pose),
            "pose_layout": POSE_LAYOUT,
        }
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
