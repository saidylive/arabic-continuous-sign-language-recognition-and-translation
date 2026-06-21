"""Single-sample inference: pose sequence -> BiLSTM+CTC -> gloss -> Arabic.

Consumes a pose `.npy` of shape [T, F] directly (no video / MediaPipe). For live
camera streaming see src/inference/realtime_pose_stream.py.

Usage:
    python src/app/inference.py --pose data/processed/poses/<id>.npy --checkpoint checkpoints/best.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.features.normalize_pose import process as normalize_process
from src.models.factory import build_model
from src.training.decode import greedy_decode_strings
from src.utils.vocab import Vocab


def load_model(checkpoint: str, device: torch.device):
    ckpt = torch.load(checkpoint, map_location=device)
    cfg = ckpt["config"]
    vocab = Vocab(ckpt["vocab"])
    model = build_model(cfg["model"], ckpt["input_dim"], len(vocab)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, vocab, cfg


def predict_gloss_from_pose(pose: np.ndarray, model, vocab, cfg, device: torch.device) -> str:
    """Run CSLR on a single [T, F] pose array."""
    # Live/file input is raw, so always normalize here (the train-time `features.normalize`
    # flag only controls dataset re-normalization of pre-normalized training poses).
    feats = cfg.get("features", {})
    pose = normalize_process(
        pose,
        num_dims=feats.get("num_dims", 2),
        left_idx=feats.get("shoulder_left_idx", 72),
        right_idx=feats.get("shoulder_right_idx", 73),
        smooth_window=feats.get("smooth_window", 3),
    )
    x = torch.from_numpy(pose.astype(np.float32))[None].to(device)  # [1, T, F]
    in_lens = torch.tensor([pose.shape[0]], dtype=torch.long)
    with torch.no_grad():
        log_probs = model(x, in_lens.to(device))
    return greedy_decode_strings(log_probs, in_lens, vocab)[0]


def gloss_to_arabic(gloss: str, backend: str = "mt5", checkpoint: str = None) -> str:
    """Gloss -> Arabic. backend = 'mt5' (default) or 'small_transformer' (from-scratch)."""
    from src.translation.gloss_to_arabic import SMALL_TF_DEFAULT_CKPT, translate

    return translate(gloss, backend=backend, checkpoint=checkpoint or SMALL_TF_DEFAULT_CKPT)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pose/video -> gloss (-> Arabic) inference.")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--pose", help="Path to a pre-extracted pose .npy of shape [T, F].")
    src.add_argument("--video", help="Path to a video file (poses extracted via MediaPipe Holistic).")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--translate", action="store_true", help="Also run gloss->Arabic.")
    parser.add_argument("--translator", default="mt5", choices=["mt5", "small_transformer"],
                        help="Translation backend for --translate.")
    parser.add_argument("--translator-checkpoint", default="checkpoints/translation_small_transformer.pt",
                        help="Checkpoint for the small_transformer backend.")
    parser.add_argument("--no-lips", action="store_true", help="Zero the lip block (video only).")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, cfg = load_model(args.checkpoint, device)

    if args.video:
        if not Path(args.video).exists():
            raise FileNotFoundError(args.video)
        from src.features.extract_pose_live import extract_video

        pose = extract_video(args.video, use_lips=not args.no_lips)
        if pose is None:
            raise RuntimeError(f"No frames decoded from {args.video}")
        print(f"Extracted poses {pose.shape} from {args.video}")
    else:
        if not Path(args.pose).exists():
            raise FileNotFoundError(args.pose)
        pose = np.load(args.pose).astype(np.float32)

    gloss = predict_gloss_from_pose(pose, model, vocab, cfg, device)
    print(f"Predicted gloss: {gloss}")
    if args.translate:
        print(f"Arabic: {gloss_to_arabic(gloss, backend=args.translator, checkpoint=args.translator_checkpoint)}")


if __name__ == "__main__":
    main()
