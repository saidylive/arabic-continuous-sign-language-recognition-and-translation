"""Real-time CSLR over a live pose stream.

Pipeline:
    camera -> live pose stream -> 64-frame sliding window -> BiLSTM+CTC -> gloss -> Arabic

This module is transport-agnostic about *where* the pose frames come from: it consumes
an iterator/generator that yields per-frame pose vectors of shape [F]. A `PoseStreamer`
abstraction lets you plug in:
  * a real pose source (e.g. an on-device pose estimator publishing keypoints), or
  * a file replayer (`--replay <pose.npy>`) for testing without a camera.

The model never sees raw video — only pose vectors. Display shows partial gloss,
Arabic subtitle, and a confidence score.

Usage (replay a saved pose sequence as if it were live):
    python src/inference/realtime_pose_stream.py --checkpoint checkpoints/best.pt \
        --replay data/processed/poses/<id>.npy
"""
from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path
from typing import Iterable, Iterator, List, Optional

import numpy as np
import torch

from src.features.normalize_pose import process as normalize_process
from src.models.bilstm_ctc import BiLSTMCTC
from src.training.decode import greedy_decode_ids
from src.utils.vocab import Vocab

WINDOW = 64  # frames per inference window


def load_model(checkpoint: str, device: torch.device):
    ckpt = torch.load(checkpoint, map_location=device)
    cfg = ckpt["config"]
    vocab = Vocab(ckpt["vocab"])
    m = cfg["model"]
    model = BiLSTMCTC(
        input_dim=ckpt["input_dim"], vocab_size=len(vocab), proj_dim=m["proj_dim"],
        hidden_dim=m["hidden_dim"], num_layers=m["num_layers"],
        dropout=m["dropout"], bidirectional=m["bidirectional"],
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, vocab, cfg


class PoseStreamer:
    """Yields per-frame pose vectors [F].

    Replace `from_camera` with a real pose source. `from_npy` replays a saved
    sequence at a target FPS for offline testing.
    TODO: wire `from_camera` to the project's chosen on-device pose estimator.
    """

    @staticmethod
    def from_npy(path: str, fps: float = 25.0) -> Iterator[np.ndarray]:
        seq = np.load(path).astype(np.float32)
        delay = 1.0 / fps if fps > 0 else 0.0
        for frame in seq:
            if delay:
                time.sleep(delay)
            yield frame

    @staticmethod
    def from_camera() -> Iterator[np.ndarray]:  # pragma: no cover - hardware dependent
        raise NotImplementedError(
            "Connect a live pose source here (yield [F] pose vectors per frame). "
            "The model consumes poses only — no raw video frames."
        )


@torch.no_grad()
def _infer_window(model, frames: List[np.ndarray], cfg, vocab, device):
    """Run CTC on the current window; return (gloss_ids, mean_confidence)."""
    pose = np.stack(frames).astype(np.float32)
    # Live pose frames are raw -> always normalize (see app/inference.py for rationale).
    feats = cfg.get("features", {})
    pose = normalize_process(
        pose,
        num_dims=feats.get("num_dims", 2),
        left_idx=feats.get("shoulder_left_idx", 72),
        right_idx=feats.get("shoulder_right_idx", 73),
        smooth_window=feats.get("smooth_window", 3),
    )
    x = torch.from_numpy(pose)[None].to(device)
    in_lens = torch.tensor([pose.shape[0]], dtype=torch.long)
    log_probs = model(x, in_lens.to(device))            # [T, 1, C]
    ids = greedy_decode_ids(log_probs, in_lens, blank=vocab.blank_id)[0]
    # Confidence: mean top-1 probability across timesteps.
    conf = float(log_probs.exp().max(dim=-1).values.mean().item())
    return ids, conf


def run_stream(
    stream: Iterable[np.ndarray],
    checkpoint: str,
    window: int = WINDOW,
    stride: int = 16,
    translate: bool = True,
    device: Optional[torch.device] = None,
) -> None:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, cfg = load_model(checkpoint, device)

    translator = None
    if translate:
        try:
            from src.translation.gloss_to_arabic import GlossToArabicTranslator

            translator = GlossToArabicTranslator()
        except Exception as e:  # noqa: BLE001
            print(f"[realtime] translation disabled ({e})")

    buf: deque = deque(maxlen=window)
    last_gloss = ""
    since_infer = 0

    for frame in stream:
        buf.append(np.asarray(frame, dtype=np.float32))
        since_infer += 1
        # Run once the window is full, then every `stride` frames (sliding window).
        if len(buf) < window or since_infer < stride:
            continue
        since_infer = 0

        ids, conf = _infer_window(model, list(buf), cfg, vocab, device)
        gloss = " ".join(vocab.id_to_gloss(i) for i in ids)
        if gloss == last_gloss:
            continue
        last_gloss = gloss
        arabic = translator.translate(gloss) if translator else gloss
        _render(gloss, arabic, conf)

    print("\n[stream ended]")


def _render(partial_gloss: str, arabic: str, confidence: float) -> None:
    """Minimal console HUD: partial gloss, Arabic subtitle, confidence.

    TODO: replace with an on-screen overlay (OpenCV/Qt) for a real demo.
    """
    print(
        f"\r[conf {confidence:4.2f}] gloss: {partial_gloss:<40} | عربي: {arabic:<40}",
        end="",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time pose-stream CSLR + Arabic.")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--replay", default=None, help="Replay a pose .npy as a live stream.")
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--window", type=int, default=WINDOW)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--no-translate", action="store_true")
    args = parser.parse_args()

    if args.replay:
        if not Path(args.replay).exists():
            raise FileNotFoundError(args.replay)
        stream = PoseStreamer.from_npy(args.replay, fps=args.fps)
    else:
        stream = PoseStreamer.from_camera()

    run_stream(
        stream,
        checkpoint=args.checkpoint,
        window=args.window,
        stride=args.stride,
        translate=not args.no_translate,
    )


if __name__ == "__main__":
    main()
