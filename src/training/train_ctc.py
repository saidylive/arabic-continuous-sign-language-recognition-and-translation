"""Train the BiLSTM+CTC baseline on Isharah **pose** sequences.

Pose pipeline: [B, T, F] pose -> BiLSTM+CTC -> gloss. No frame/image loading.

Usage:
    python src/training/train_ctc.py --config configs/baseline.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import IsharahPoseDataset, collate_fn
from src.features.normalize_pose import process as normalize_process
from src.models.bilstm_ctc import BiLSTMCTC
from src.training.augment_pose import PoseAugment
from src.training.decode import greedy_decode_strings
from src.utils.metrics import wer
from src.utils.seed import set_seed
from src.utils.vocab import Vocab, build_vocab


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_device(pref: str) -> torch.device:
    # NOTE: `aten::_ctc_loss` is not implemented on Apple MPS, so `auto` never selects
    # MPS for this CTC baseline (CUDA -> CPU). To force it anyway, set device: mps in
    # the config and export PYTORCH_ENABLE_MPS_FALLBACK=1.
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(pref)


class _PoseTransform:
    """Picklable per-sample transform: optional normalization, then optional augmentation.

    Must be a top-level class (not a closure) so DataLoader workers can pickle it under
    Python 3.13's spawn start method.
    """

    def __init__(self, norm_kwargs: Optional[Dict], aug: Optional[PoseAugment]):
        self.norm_kwargs = norm_kwargs
        self.aug = aug

    def __call__(self, seq: np.ndarray) -> np.ndarray:
        if self.norm_kwargs is not None:
            seq = normalize_process(seq, **self.norm_kwargs)
        if self.aug is not None:
            seq = self.aug(seq)
        return seq


def make_transform(cfg: Dict, training: bool) -> Optional[Callable]:
    """Build the per-sample pose transform: optional normalization, then (train) augmentation."""
    feats = cfg.get("features", {})
    do_norm = feats.get("normalize", True)
    norm_kwargs = (
        dict(
            num_dims=feats.get("num_dims", 3),
            left_idx=feats.get("shoulder_left_idx", 1),
            right_idx=feats.get("shoulder_right_idx", 2),
            smooth_window=feats.get("smooth_window", 3),
            subsample_factor=feats.get("subsample", 1),
            max_len=feats.get("max_len", None),
        )
        if do_norm
        else None
    )

    aug = None
    if training and cfg["training"].get("augment", {}).get("enabled", False):
        a = cfg["training"]["augment"]
        aug = PoseAugment(
            enabled=True,
            temporal_jitter_max=a.get("temporal_jitter_max", 2),
            frame_drop_prob=a.get("frame_drop_prob", 0.1),
            gaussian_sigma=a.get("gaussian_sigma", 0.01),
            seed=cfg.get("seed", 42),
        )

    if norm_kwargs is None and aug is None:
        return None
    return _PoseTransform(norm_kwargs, aug)


@torch.no_grad()
def evaluate_split(model, loader, vocab, device) -> float:
    model.eval()
    refs: List[str] = []
    hyps: List[str] = []
    for batch in loader:
        pose = batch["pose"].to(device)
        in_lens = batch["input_lengths"]
        log_probs = model(pose, in_lens.to(device))
        decoded = greedy_decode_strings(log_probs, in_lens, vocab)

        offset = 0
        for i, L in enumerate(batch["target_lengths"].tolist()):
            ids = batch["labels"][offset : offset + L].tolist()
            offset += L
            refs.append(" ".join(vocab.id_to_gloss(t) for t in ids))
            hyps.append(decoded[i])
    return wer(refs, hyps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BiLSTM+CTC pose baseline.")
    parser.add_argument("--config", default="configs/baseline.yaml")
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
    train_tf = make_transform(cfg, training=True)
    eval_tf = make_transform(cfg, training=False)
    train_ds = IsharahPoseDataset(paths["train_manifest"], vocab, transform=train_tf)
    dev_ds = IsharahPoseDataset(paths["dev_manifest"], vocab, transform=eval_tf)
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
        for step, batch in enumerate(train_loader, 1):
            pose = batch["pose"].to(device)
            targets = batch["labels"].to(device)
            in_lens = batch["input_lengths"]
            tgt_lens = batch["target_lengths"]

            log_probs = model(pose, in_lens.to(device))   # [T, B, C]
            loss = criterion(log_probs, targets, in_lens.to(device), tgt_lens.to(device))

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            running += loss.item()
            if step % log_every == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} loss {loss.item():.4f}")

        avg_loss = running / max(1, len(train_loader))
        dev_wer = evaluate_split(model, dev_loader, vocab, device)
        print(f"[epoch {epoch}] train_loss={avg_loss:.4f} dev_WER={dev_wer:.4f}")

        ckpt = {
            "model": model.state_dict(),
            "config": cfg,
            "input_dim": input_dim,
            "vocab": vocab.id_to_gloss_list,
        }
        torch.save(ckpt, ckpt_dir / "last.pt")
        if dev_wer < best_wer:
            best_wer = dev_wer
            torch.save({**ckpt, "dev_wer": dev_wer, "epoch": epoch}, ckpt_dir / "best.pt")
            print(f"  ** new best dev_WER={dev_wer:.4f} -> {ckpt_dir / 'best.pt'}")

    print(f"\nTraining done. Best dev WER: {best_wer:.4f}")


if __name__ == "__main__":
    main()
