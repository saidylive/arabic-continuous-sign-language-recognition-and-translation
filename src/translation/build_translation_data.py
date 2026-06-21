"""Prepare the gloss->Arabic translation data from the existing manifests.

Reads data/manifests/{train,dev,test}.csv, writes data/translation/{train,dev,test}.csv
with columns [sample_id, gloss_text, arabic_text], and builds + saves the source/target
word-level vocabularies (from train).

Usage:
    python src/translation/build_translation_data.py
    python src/translation/build_translation_data.py --dedup    # unique (gloss,arabic) pairs
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import pandas as pd

from src.translation.vocab import build_vocab

COLUMNS = ["sample_id", "gloss_text", "arabic_text"]


def _clean(df: pd.DataFrame, dedup: bool) -> pd.DataFrame:
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise KeyError(f"Manifest missing columns {missing}. Found: {list(df.columns)}")
    df = df[COLUMNS].copy()
    for col in ("gloss_text", "arabic_text"):
        df = df[df[col].notna() & (df[col].astype(str).str.strip() != "")]
    if dedup:
        df = df.drop_duplicates(subset=["gloss_text", "arabic_text"])
    return df.reset_index(drop=True)


def build(manifest_dir: str = "data/manifests", out_dir: str = "data/translation",
          dedup: bool = False, min_freq: int = 1) -> None:
    """Write translation CSVs + source/target vocabs. Importable (notebook-friendly)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    splits: Dict[str, pd.DataFrame] = {}
    for split in ["train", "dev", "test"]:
        p = Path(manifest_dir) / f"{split}.csv"
        if not p.exists():
            raise FileNotFoundError(f"{p} not found. Build the manifests first.")
        df = _clean(pd.read_csv(p), dedup)
        df.to_csv(out / f"{split}.csv", index=False)
        splits[split] = df
        print(f"{split:5s}: {len(df):6d} pairs -> {out / f'{split}.csv'}")

    if splits["train"].empty:
        raise RuntimeError("No training pairs — check that the manifests have arabic_text.")

    src_vocab = build_vocab(splits["train"]["gloss_text"].astype(str), min_freq)
    tgt_vocab = build_vocab(splits["train"]["arabic_text"].astype(str), min_freq)
    src_vocab.save(out / "src_vocab.json")
    tgt_vocab.save(out / "tgt_vocab.json")
    print(f"\nsrc vocab: {len(src_vocab)}  ->  {out / 'src_vocab.json'}")
    print(f"tgt vocab: {len(tgt_vocab)}  ->  {out / 'tgt_vocab.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build gloss->Arabic translation data + vocabs.")
    parser.add_argument("--manifest-dir", default="data/manifests")
    parser.add_argument("--out-dir", default="data/translation")
    parser.add_argument("--dedup", action="store_true", help="Keep unique (gloss,arabic) pairs.")
    parser.add_argument("--min-freq", type=int, default=1)
    args = parser.parse_args()
    build(args.manifest_dir, args.out_dir, args.dedup, args.min_freq)


if __name__ == "__main__":
    main()
