"""Translate a gloss sequence to Arabic with the trained small Transformer (greedy).

Usage:
    python src/translation/predict.py --gloss "أنا جامعة يذهب"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.translation.small_transformer import load_model
from src.translation.vocab import UNK_ID


def translate(gloss: str, model, src_vocab, tgt_vocab, device, max_len: int) -> str:
    ids = src_vocab.encode(gloss) or [UNK_ID]
    src = torch.tensor([ids], dtype=torch.long, device=device)   # [1, S]
    gen = model.greedy_decode(src, max_len=max_len)
    return tgt_vocab.decode(gen[0].tolist(), strip_special=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gloss -> Arabic (small Transformer).")
    parser.add_argument("--gloss", required=True, help="Whitespace-separated gloss tokens.")
    parser.add_argument("--checkpoint", default="checkpoints/translation_small_transformer.pt")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        raise FileNotFoundError(f"{ckpt} not found. Train first with train_transformer.py.")
    device = torch.device(args.device)
    model, src_vocab, tgt_vocab, meta = load_model(str(ckpt), device)
    max_len = meta["model_config"]["max_len"]

    arabic = translate(args.gloss, model, src_vocab, tgt_vocab, device, max_len)
    print(f"GLOSS : {args.gloss}")
    print(f"ARABIC: {arabic}")


if __name__ == "__main__":
    main()
