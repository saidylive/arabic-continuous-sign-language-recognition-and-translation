"""Evaluate the small gloss->Arabic Transformer on the test split.

Metrics: BLEU, chrF (sacrebleu), CER (jiwer), Exact Match.
Outputs: outputs/translation_eval.json, outputs/translation_predictions.csv

Usage:
    python src/translation/evaluate_transformer.py
    python src/translation/evaluate_transformer.py --split dev
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.translation.dataset import TranslationDataset, make_collate
from src.translation.small_transformer import load_model
from src.translation.vocab import PAD_ID, Vocab

try:
    import sacrebleu
except ImportError:  # pragma: no cover
    sacrebleu = None
try:
    import jiwer
except ImportError:  # pragma: no cover
    jiwer = None


def char_error_rate(refs: List[str], hyps: List[str]) -> float:
    if jiwer is None:
        raise ImportError("jiwer is required for CER (`pip install jiwer`).")
    r = [x if x.strip() else "<empty>" for x in refs]
    return float(jiwer.cer(r, list(hyps)))


def exact_match(refs: List[str], hyps: List[str]) -> float:
    if not refs:
        return 0.0
    return sum(1 for r, h in zip(refs, hyps) if r.strip() == h.strip()) / len(refs)


@torch.no_grad()
def translate_dataset(model, ds, device, batch_size: int, max_len: int) -> List[str]:
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=make_collate(PAD_ID))
    tgt_vocab: Vocab = ds.tv
    hyps: List[str] = []
    for src, _ in loader:
        gen = model.greedy_decode(src.to(device), max_len=max_len)
        for row in gen:
            hyps.append(tgt_vocab.decode(row.tolist(), strip_special=True))
    return hyps


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate small gloss->Arabic Transformer.")
    parser.add_argument("--checkpoint", default="checkpoints/translation_small_transformer.pt")
    parser.add_argument("--data-dir", default="data/translation")
    parser.add_argument("--split", default="test", choices=["dev", "test"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out-eval", default="outputs/translation_eval.json")
    parser.add_argument("--out-pred", default="outputs/translation_predictions.csv")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if sacrebleu is None:
        raise ImportError("sacrebleu is required (`pip install sacrebleu`).")
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"{ckpt_path} not found. Train first.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))

    model, src_vocab, tgt_vocab, ckpt = load_model(str(ckpt_path), device)
    max_len = ckpt["model_config"]["max_len"]

    data = Path(args.data_dir)
    csv = data / f"{args.split}.csv"
    if not csv.exists():
        raise FileNotFoundError(f"{csv} not found. Run build_translation_data.py first.")
    ds = TranslationDataset(csv, src_vocab, tgt_vocab, max_len)

    refs = ds.tgt
    hyps = translate_dataset(model, ds, device, args.batch_size, max_len)

    metrics = {
        "split": args.split,
        "checkpoint": str(ckpt_path),
        "num_samples": len(refs),
        "bleu": float(sacrebleu.corpus_bleu(hyps, [refs]).score),
        "chrf": float(sacrebleu.corpus_chrf(hyps, [refs]).score),
        "cer": char_error_rate(refs, hyps),
        "exact_match": exact_match(refs, hyps),
    }
    print(f"[{args.split}] BLEU={metrics['bleu']:.2f}  chrF={metrics['chrf']:.2f}  "
          f"CER={metrics['cer']:.4f}  ExactMatch={metrics['exact_match']:.4f}  (n={len(refs)})")

    out_eval = Path(args.out_eval); out_eval.parent.mkdir(parents=True, exist_ok=True)
    with open(out_eval, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    pd.DataFrame({"gloss": ds.src, "reference": refs, "prediction": hyps}).to_csv(
        args.out_pred, index=False
    )
    print(f"Saved metrics -> {out_eval}")
    print(f"Saved predictions -> {args.out_pred}")


if __name__ == "__main__":
    main()
