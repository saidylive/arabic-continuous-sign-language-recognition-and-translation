"""Build train/dev/test manifests from the raw Isharah manifest.

Reads data/manifests/isharah_1000_raw.csv and writes train.csv / dev.csv / test.csv
with a stable schema:

    video_id, split, video_path_or_url, gloss_text, arabic_text, num_gloss_tokens

If the raw data already carries split labels (train/dev/validation/test) those are
respected. Otherwise rows are split randomly with --train/--dev/--test ratios.

Usage:
    python src/data/build_manifest.py --limit 20
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

OUT_COLUMNS = [
    "video_id",
    "split",
    "video_path_or_url",
    "gloss_text",
    "arabic_text",
    "num_gloss_tokens",
]

# Map raw split names onto canonical {train, dev, test}.
SPLIT_ALIASES: Dict[str, str] = {
    "train": "train",
    "training": "train",
    "dev": "dev",
    "val": "dev",
    "valid": "dev",
    "validation": "dev",
    "test": "test",
    "eval": "test",
}


def _num_tokens(text) -> int:
    if pd.isna(text):
        return 0
    return len(str(text).split())


def _canonical_split(raw: str) -> str:
    return SPLIT_ALIASES.get(str(raw).strip().lower(), "")


def build(args) -> None:
    raw_path = Path(args.raw)
    if not raw_path.exists():
        raise FileNotFoundError(
            f"{raw_path} not found. Run download_isharah.py first."
        )

    df = pd.read_csv(raw_path)
    if args.limit:
        df = df.head(args.limit).copy()

    # Drop rows with no gloss label (cannot train CTC without targets).
    before = len(df)
    df = df[df["gloss_text"].notna() & (df["gloss_text"].astype(str).str.strip() != "")]
    dropped = before - len(df)
    if dropped:
        print(f"Dropped {dropped} rows with missing gloss_text.")

    df["num_gloss_tokens"] = df["gloss_text"].map(_num_tokens)

    # Decide splits.
    df["split"] = df["split"].map(_canonical_split)
    have_splits = df["split"].isin(["train", "dev", "test"]).all() and df["split"].nunique() > 1

    if not have_splits:
        print("Raw split labels missing/uniform -> creating a random split.")
        rng = np.random.default_rng(args.seed)
        idx = rng.permutation(len(df))
        n = len(df)
        n_train = int(n * args.train)
        n_dev = int(n * args.dev)
        assign = np.array(["test"] * n, dtype=object)
        assign[idx[:n_train]] = "train"
        assign[idx[n_train : n_train + n_dev]] = "dev"
        df = df.reset_index(drop=True)
        df["split"] = assign

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ["train", "dev", "test"]:
        sub = df[df["split"] == split][OUT_COLUMNS]
        path = out_dir / f"{split}.csv"
        sub.to_csv(path, index=False)
        print(f"{split:5s}: {len(sub):5d} rows -> {path}")

    print("\nDone. Manifest schema:", OUT_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build train/dev/test manifests.")
    parser.add_argument("--raw", default="data/manifests/isharah_1000_raw.csv")
    parser.add_argument("--out-dir", default="data/manifests")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--train", type=float, default=0.8, help="Train ratio if splitting.")
    parser.add_argument("--dev", type=float, default=0.1, help="Dev ratio if splitting.")
    parser.add_argument("--test", type=float, default=0.1, help="Test ratio if splitting.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build(args)


if __name__ == "__main__":
    main()
