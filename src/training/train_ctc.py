"""Train the BiLSTM+CTC baseline on Isharah keypoints.

Usage:
    python src/training/train_ctc.py --config configs/baseline.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import IsharahKeypointDataset, collate_fn
from src.models.bilstm_ctc import BiLSTMCTC
from src.training.decode import greedy_decode_strings
from src.utils.metrics import wer
from src.utils.seed import set_seed
from src.utils.vocab import Vocab, build_vocab


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_device(pref: str) -> torch.device:
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(pref)


def references_from_dataset(ds: IsharahKeypointDataset) -> List[str]:
    return [rec["gloss"] for rec in ds.records]


@torch.no_grad()
def evaluate_split(model, loader, ds, vocab, device) -> float:
    """Return WER over a loader. Relies on collate NOT shuffling order vs ds.records
    is not guaranteed, so we decode batch-by-batch and compare against the batch's
    own targets reconstructed from target tensors."""
    model.eval()
    refs: List[str] = []
    hyps: List[str] = []
    for xs, targets, in_lens, tgt_lens in loader:
        xs = xs.to(device)
        log_probs = model(xs, in_lens.to(device))
        decoded = greedy_decode_strings(log_probs, in_lens, vocab)

        # Reconstruct reference strings from the flattened target tensor.
        offset = 0
        for i, L in enumerate(tgt_lens.tolist()):
            ids = targets[offset : offset + L].tolist()
            offset += L
            refs.append(" ".join(vocab.id_to_gloss(t) for t in ids))
            hyps.append(decoded[i])
    return wer(refs, hyps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BiLSTM+CTC baseline.")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--limit", type=int, default=None, help="Override: cap samples for a quick run.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    device = resolve_device(cfg["training"].get("device", "auto"))
    print(f"Device: {device}")

    paths = cfg["paths"]

    # ---- vocab -------------------------------------------------------------
    vocab_path = Path(paths["vocab"])
    if vocab_path.exists():
        vocab = Vocab.load(vocab_path)
        print(f"Loaded vocab ({len(vocab)}) from {vocab_path}")
    else:
        print("Vocab not found; building from train manifest.")
        vocab = build_vocab(paths["train_manifest"])
        vocab.save(vocab_path)
        print(f"Saved vocab ({len(vocab)}) -> {vocab_path}")

    # ---- data --------------------------------------------------------------
    train_ds = IsharahKeypointDataset(paths["train_manifest"], paths["keypoints_dir"], vocab)
    dev_ds = IsharahKeypointDataset(paths["dev_manifest"], paths["keypoints_dir"], vocab)
    input_dim = train_ds.feature_dim()
    print(f"Train: {len(train_ds)} | Dev: {len(dev_ds)} | feature_dim={input_dim}")

    bs = cfg["training"]["batch_size"]
    nw = cfg["training"].get("num_workers", 0)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, collate_fn=collate_fn, num_workers=nw)
    dev_loader = DataLoader(dev_ds, batch_size=bs, shuffle=False, collate_fn=collate_fn, num_workers=nw)

    # ---- model -------------------------------------------------------------
    m = cfg["model"]
    model = BiLSTMCTC(
        input_dim=input_dim,
        vocab_size=len(vocab),
        proj_dim=m["proj_dim"],
        hidden_dim=m["hidden_dim"],
        num_layers=m["num_layers"],
        dropout=m["dropout"],
        bidirectional=m["bidirectional"],
    ).to(device)

    criterion = nn.CTCLoss(blank=vocab.blank_id, zero_infinity=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["training"]["lr"], weight_decay=cfg["training"]["weight_decay"]
    )
    grad_clip = cfg["training"].get("grad_clip", 5.0)
    log_every = cfg["training"].get("log_every", 10)

    ckpt_dir = Path(paths["checkpoints_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_wer = float("inf")
    for epoch in range(1, cfg["training"]["epochs"] + 1):
        model.train()
        running = 0.0
        for step, (xs, targets, in_lens, tgt_lens) in enumerate(train_loader, 1):
            xs, targets = xs.to(device), targets.to(device)
            log_probs = model(xs, in_lens.to(device))   # [T, B, C]

            # CTC requires input_lengths <= T and >= target_lengths.
            loss = criterion(log_probs, targets, in_lens.to(device), tgt_lens.to(device))

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            running += loss.item()
            if step % log_every == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.4f}")

        avg_loss = running / max(1, len(train_loader))
        dev_wer = evaluate_split(model, dev_loader, dev_ds, vocab, device)
        print(f"[epoch {epoch}] train_loss={avg_loss:.4f} dev_WER={dev_wer:.4f}")

        # checkpoint
        torch.save(
            {"model": model.state_dict(), "config": cfg, "input_dim": input_dim, "vocab": vocab.id_to_gloss_list},
            ckpt_dir / "last.pt",
        )
        if dev_wer < best_wer:
            best_wer = dev_wer
            torch.save(
                {"model": model.state_dict(), "config": cfg, "input_dim": input_dim,
                 "vocab": vocab.id_to_gloss_list, "dev_wer": dev_wer, "epoch": epoch},
                ckpt_dir / "best.pt",
            )
            print(f"  ** new best dev_WER={dev_wer:.4f} -> {ckpt_dir / 'best.pt'}")

    print(f"\nTraining done. Best dev WER: {best_wer:.4f}")


if __name__ == "__main__":
    main()
