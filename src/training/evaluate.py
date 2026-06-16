"""Evaluate a trained checkpoint on dev/test pose sequences.

Reports WER, CER and gloss accuracy, saves predictions and an evaluation.json.

Usage:
    python src/training/evaluate.py --config configs/baseline.yaml --split test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import IsharahPoseDataset, collate_fn
from src.features.normalize_pose import process as normalize_process
from src.models.factory import build_model
from src.training.decode import beam_search_decode_strings, greedy_decode_strings
from src.utils.metrics import compute_all
from src.utils.vocab import Vocab


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_eval_transform(cfg: dict):
    feats = cfg.get("features", {})
    if not feats.get("normalize", True):
        return None

    def transform(seq):
        return normalize_process(
            seq,
            num_dims=feats.get("num_dims", 3),
            left_idx=feats.get("shoulder_left_idx", 1),
            right_idx=feats.get("shoulder_right_idx", 2),
            smooth_window=feats.get("smooth_window", 3),
            subsample_factor=feats.get("subsample", 1),
            max_len=feats.get("max_len", None),
        )

    return transform


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BiLSTM+CTC pose checkpoint.")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--split", default="test", choices=["dev", "test"])
    parser.add_argument("--checkpoint", default=None, help="Defaults to <checkpoints>/best.pt")
    parser.add_argument("--decode", default="greedy", choices=["greedy", "beam"],
                        help="CTC decoder. 'beam' is slower but usually lowers WER.")
    parser.add_argument("--beam-width", type=int, default=10)
    parser.add_argument("--beam-topk", type=int, default=25, help="Per-frame symbol pruning for beam.")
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

    # Build the architecture the checkpoint was trained with (bilstm_ctc / conformer_ctc),
    # falling back to the passed config's model block.
    model_cfg = ckpt.get("config", {}).get("model", cfg["model"])
    model = build_model(model_cfg, input_dim, len(vocab)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    manifest = paths[f"{args.split}_manifest"]
    ds = IsharahPoseDataset(manifest, vocab, transform=make_eval_transform(cfg))
    loader = DataLoader(ds, batch_size=cfg["training"]["batch_size"], shuffle=False, collate_fn=collate_fn)

    print(f"Decoding: {args.decode}" + (f" (beam_width={args.beam_width}, topk={args.beam_topk})"
                                          if args.decode == "beam" else ""))
    refs: List[str] = []
    hyps: List[str] = []
    with torch.no_grad():
        for batch in loader:
            pose = batch["pose"].to(device)
            in_lens = batch["input_lengths"]
            log_probs = model(pose, in_lens.to(device))
            if args.decode == "beam":
                decoded = beam_search_decode_strings(
                    log_probs, in_lens, vocab, beam_width=args.beam_width, topk=args.beam_topk
                )
            else:
                decoded = greedy_decode_strings(log_probs, in_lens, vocab)
            offset = 0
            for i, L in enumerate(batch["target_lengths"].tolist()):
                ids = batch["labels"][offset : offset + L].tolist()
                offset += L
                refs.append(" ".join(vocab.id_to_gloss(t) for t in ids))
                hyps.append(decoded[i])

    metrics = compute_all(refs, hyps)
    print(f"[{args.split}] WER={metrics['wer']:.4f}  CER={metrics['cer']:.4f}  "
          f"GlossAcc={metrics['gloss_accuracy']:.4f}  (n={metrics['num_samples']})")

    out_dir = Path(paths["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_csv = out_dir / f"predictions_{args.split}.csv"
    pd.DataFrame({"reference": refs, "hypothesis": hyps}).to_csv(pred_csv, index=False)

    eval_json = out_dir / "evaluation.json"
    payload = {"split": args.split, "checkpoint": str(ckpt_path), **metrics}
    with open(eval_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Saved predictions -> {pred_csv}")
    print(f"Saved metrics     -> {eval_json}")


if __name__ == "__main__":
    main()
