# Web app: video/webcam -> pose -> gloss (CTC) -> Arabic. CPU image.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app \
    ISHARAH_MP_MODELS=/app/data/models/mediapipe \
    RECOG_CKPT=checkpoints/best.pt \
    TRANSLATOR=small_transformer \
    TRANSLATOR_CKPT=checkpoints/translation_small_transformer.pt \
    USE_LIPS=1

# System libs for OpenCV + MediaPipe + video decoding.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU PyTorch first (its own wheel index), then the rest.
COPY requirements-serve.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-serve.txt

# App code + config (checkpoints are mounted at runtime, NOT baked in).
COPY src ./src
COPY configs ./configs

# Pre-fetch the MediaPipe Tasks .task models so the container runs offline.
RUN python -c "from src.features.extract_pose_tasks import _ensure_model; [_ensure_model(k) for k in ('hand','pose','face')]"

EXPOSE 8000
# 1 worker = 1 model copy in memory; scale with a load balancer, not --workers.
CMD ["uvicorn", "src.web.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
