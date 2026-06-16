"""Evaluate a trained checkpoint on dev/test and save predictions.

Usage:
    python src/training/evaluate.py --config configs/baseline.yaml --split test
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import IsharahKeypointDataset, collate_fn
from src.models.bilstm_ctc import BiLSTMCTC
from src.training.decode import greedy_decode_strings
from src.utils.metrics import wer
from src.utils.vocab import Vocab


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BiLSTM+CTC checkpoint.")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--split", default="test", choices=["dev", "test"])
    parser.add_argument("--checkpoint", default=None, help="Defaults to <checkpoints>/best.pt")
    args = parser.parse_args()

    cfg = load_config(args.config)
    paths = cfg["paths"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(args.checkpoint) if args.checkpoint else Path(paths["checkpoints_dir"]) / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint {ckpt_path} not found. Train first.")
    ckpt = torch.load(ckpt_path, map_location=device)

    vocab = Vocab(ckpt["vocab"]) if "vocab" in ckpt else Vocab.load(paths["vocab"])
    input_dim = ckpt["input_dim"]

    m = cfg["model"]
    model = BiLSTMCTC(
        input_dim=input_dim, vocab_size=len(vocab), proj_dim=m["proj_dim"],
        hidden_dim=m["hidden_dim"], num_layers=m["num_layers"],
        dropout=m["dropout"], bidirectional=m["bidirectional"],
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    manifest = paths[f"{args.split}_manifest"]
    ds = IsharahKeypointDataset(manifest, paths["keypoints_dir"], vocab)
    loader = DataLoader(ds, batch_size=cfg["training"]["batch_size"], shuffle=False, collate_fn=collate_fn)

    refs: List[str] = []
    hyps: List[str] = []
    with torch.no_grad():
        for xs, targets, in_lens, tgt_lens in loader:
            xs = xs.to(device)
            log_probs = model(xs, in_lens.to(device))
            decoded = greedy_decode_strings(log_probs, in_lens, vocab)
            offset = 0
            for i, L in enumerate(tgt_lens.tolist()):
                ids = targets[offset : offset + L].tolist()
                offset += L
                refs.append(" ".join(vocab.id_to_gloss(t) for t in ids))
                hyps.append(decoded[i])

    score = wer(refs, hyps)
    print(f"{args.split} WER: {score:.4f}  (n={len(refs)})")

    out_dir = Path(paths["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"predictions_{args.split}.csv"
    pd.DataFrame({"reference": refs, "hypothesis": hyps}).to_csv(out_csv, index=False)
    print(f"Saved predictions -> {out_csv}")


if __name__ == "__main__":
    main()
