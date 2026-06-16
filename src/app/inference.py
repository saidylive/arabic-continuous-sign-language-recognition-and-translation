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


def gloss_to_arabic(gloss: str) -> str:
    """Gloss -> Arabic via the preserved translation stage (mT5-small)."""
    from src.translation.gloss_to_arabic import gloss_to_arabic as _translate

    return _translate(gloss)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pose -> gloss (-> Arabic) inference.")
    parser.add_argument("--pose", required=True, help="Path to a pose .npy of shape [T, F].")
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--translate", action="store_true", help="Also run gloss->Arabic.")
    args = parser.parse_args()

    if not Path(args.pose).exists():
        raise FileNotFoundError(args.pose)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, cfg = load_model(args.checkpoint, device)
    pose = np.load(args.pose).astype(np.float32)

    gloss = predict_gloss_from_pose(pose, model, vocab, cfg, device)
    print(f"Predicted gloss: {gloss}")
    if args.translate:
        print(f"Arabic: {gloss_to_arabic(gloss)}")


if __name__ == "__main__":
    main()
