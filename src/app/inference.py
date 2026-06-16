"""Single-video inference: video -> pose -> BiLSTM+CTC -> predicted gloss.

This ties together pose extraction, the trained model, and greedy decoding for a
single clip. It is the seed of a real-time translator; the Gloss -> Arabic stage
is a documented TODO below.

Usage:
    python src/app/inference.py --video path/to/clip.mp4 --checkpoint checkpoints/best.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.features.extract_pose import DEFAULT_POSE_INDICES, extract_video
from src.models.bilstm_ctc import BiLSTMCTC
from src.training.decode import greedy_decode_strings
from src.utils.vocab import Vocab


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


def predict_gloss(video: str, checkpoint: str, device: torch.device) -> str:
    import mediapipe as mp

    model, vocab, cfg = load_model(checkpoint, device)
    pose_indices = cfg["features"].get("pose_upper_body_indices", DEFAULT_POSE_INDICES)

    with mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=1) as holistic:
        arr = extract_video(video, holistic, pose_indices)
    if arr is None:
        raise RuntimeError(f"Could not extract keypoints from {video}")

    x = torch.from_numpy(arr.astype(np.float32))[None].to(device)  # [1, T, F]
    in_lens = torch.tensor([arr.shape[0]], dtype=torch.long)
    with torch.no_grad():
        log_probs = model(x, in_lens.to(device))
    return greedy_decode_strings(log_probs, in_lens, vocab)[0]


def gloss_to_arabic(gloss: str) -> str:
    """Placeholder for the Gloss -> Arabic translation stage.

    TODO: implement a seq2seq (e.g. mBART / MarianMT / a small Transformer) trained
    on (gloss_text, arabic_text) pairs from the manifest. For now returns the gloss.
    """
    return gloss


def main() -> None:
    parser = argparse.ArgumentParser(description="Run inference on a single video.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--translate", action="store_true", help="Also run gloss->Arabic (placeholder).")
    args = parser.parse_args()

    if not Path(args.video).exists():
        raise FileNotFoundError(args.video)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gloss = predict_gloss(args.video, args.checkpoint, device)
    print(f"Predicted gloss: {gloss}")
    if args.translate:
        print(f"Arabic (placeholder): {gloss_to_arabic(gloss)}")


if __name__ == "__main__":
    main()
