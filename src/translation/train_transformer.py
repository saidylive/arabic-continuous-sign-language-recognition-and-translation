"""Train the small gloss->Arabic Transformer (teacher forcing, CPU-friendly).

Usage:
    python src/translation/train_transformer.py
    python src/translation/train_transformer.py --epochs 50 --batch-size 32 --device cpu
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.translation.dataset import TranslationDataset, make_collate
from src.translation.small_transformer import SmallTransformerSeq2Seq
from src.translation.vocab import PAD_ID, Vocab
from src.utils.seed import set_seed

# Model architecture (stored in the checkpoint so eval/predict can rebuild it).
MODEL_CONFIG: Dict = {
    "d_model": 192,
    "nhead": 4,
    "num_encoder_layers": 2,
    "num_decoder_layers": 2,
    "dim_feedforward": 768,
    "dropout": 0.2,
    "max_len": 64,
}


def resolve_device(pref: str) -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def run_epoch(model, loader, criterion, device, optimizer=None, grad_clip=1.0) -> float:
    train = optimizer is not None
    model.train() if train else model.eval()
    total, n = 0.0, 0
    torch.set_grad_enabled(train)
    for src, tgt in loader:
        src, tgt = src.to(device), tgt.to(device)
        tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]          # teacher forcing (shifted target)
        logits = model(src, tgt_in)                         # [N, T, V]
        loss = criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        if train:
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        total += loss.item()
        n += 1
    torch.set_grad_enabled(True)
    return total / max(1, n)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train small gloss->Arabic Transformer.")
    parser.add_argument("--data-dir", default="data/translation")
    parser.add_argument("--out", default="checkpoints/translation_small_transformer.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    data = Path(args.data_dir)
    for f in ("src_vocab.json", "tgt_vocab.json", "train.csv", "dev.csv"):
        if not (data / f).exists():
            raise FileNotFoundError(f"{data / f} missing. Run build_translation_data.py first.")

    src_vocab = Vocab.load(data / "src_vocab.json")
    tgt_vocab = Vocab.load(data / "tgt_vocab.json")
    max_len = MODEL_CONFIG["max_len"]
    collate = make_collate(PAD_ID)
    train_ds = TranslationDataset(data / "train.csv", src_vocab, tgt_vocab, max_len)
    dev_ds = TranslationDataset(data / "dev.csv", src_vocab, tgt_vocab, max_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              collate_fn=collate, num_workers=args.num_workers)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False,
                            collate_fn=collate, num_workers=args.num_workers)
    print(f"device={device} | train={len(train_ds)} dev={len(dev_ds)} "
          f"| src_vocab={len(src_vocab)} tgt_vocab={len(tgt_vocab)}")

    model = SmallTransformerSeq2Seq(len(src_vocab), len(tgt_vocab), pad_id=PAD_ID, **MODEL_CONFIG).to(device)
    print(f"params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_dev = float("inf")
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, criterion, device, optimizer, args.grad_clip)
        dv = run_epoch(model, dev_loader, criterion, device)
        flag = ""
        if dv < best_dev:
            best_dev = dv
            torch.save(
                {
                    "model": model.state_dict(),
                    "model_config": MODEL_CONFIG,
                    "src_itos": src_vocab.itos,
                    "tgt_itos": tgt_vocab.itos,
                    "epoch": epoch,
                    "dev_loss": dv,
                },
                out_path,
            )
            flag = "  ** best"
        print(f"[epoch {epoch:3d}] train_loss={tr:.4f} dev_loss={dv:.4f}{flag}")

    print(f"\nDone. Best dev_loss={best_dev:.4f} -> {out_path}")


if __name__ == "__main__":
    main()
