"""Build train/dev/test manifests from the standardized pose records.

Reads data/processed/standardized.pkl (produced by load_pose_pkl.py), normalizes each
pose sequence, writes one normalized .npy per sample to data/processed/pose/, and emits
train/dev/test manifests:

    sample_id, pose_file, gloss_text, arabic_text, sequence_length

Splits: respected if the standardized records carry split labels, else a deterministic
random split is created.

Usage:
    python src/data/build_manifest.py
    python src/data/build_manifest.py --limit 20 --no-normalize
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.features.normalize_pose import process as normalize_process

OUT_COLUMNS = ["sample_id", "pose_file", "gloss_text", "arabic_text", "sequence_length"]

SPLIT_ALIASES: Dict[str, str] = {
    "train": "train", "training": "train",
    "dev": "dev", "val": "dev", "valid": "dev", "validation": "dev",
    "test": "test", "eval": "test",
}


def load_config(path: Optional[str]) -> Dict:
    if not path or not Path(path).exists():
        return {}
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _canonical_split(raw) -> str:
    return SPLIT_ALIASES.get(str(raw).strip().lower(), "") if raw else ""


def build(args) -> None:
    std_path = Path(args.standardized)
    if not std_path.exists():
        raise FileNotFoundError(f"{std_path} not found. Run load_pose_pkl.py first.")
    with open(std_path, "rb") as f:
        records: List[Dict] = pickle.load(f)
    if not records:
        raise RuntimeError(f"No records in {std_path}.")

    # Optionally merge a labels CSV (sample_id, gloss_text, arabic_text, split) onto the
    # standardized records here, so we don't re-read the (large) source PKL just to attach
    # labels. See fetch_isharah_labels.py.
    if args.labels:
        from src.data.load_pose_pkl import merge_labels

        matched = merge_labels(records, args.labels)
        print(f"Merged labels for {matched}/{len(records)} samples from {args.labels}")

    # Keep only labeled samples unless asked otherwise: CTC needs gloss targets, and the
    # annotation tracks cover a subset of the 30k poses.
    has_any_gloss = any(r.get("gloss_text") and str(r["gloss_text"]).strip() for r in records)
    if has_any_gloss and not args.keep_unlabeled:
        before = len(records)
        records = [r for r in records if r.get("gloss_text") and str(r["gloss_text"]).strip()]
        print(f"Filtered to {len(records)}/{before} labeled samples (use --keep-unlabeled to keep all).")

    if args.limit:
        records = records[: args.limit]
    if not records:
        raise RuntimeError("No records left after filtering.")

    cfg = load_config(args.config)
    feats = cfg.get("features", {})
    norm_kwargs = dict(
        num_dims=args.num_dims if args.num_dims is not None else feats.get("num_dims", 2),
        left_idx=args.left_idx if args.left_idx is not None else feats.get("shoulder_left_idx", 72),
        right_idx=args.right_idx if args.right_idx is not None else feats.get("shoulder_right_idx", 73),
        smooth_window=feats.get("smooth_window", 3),
        subsample_factor=feats.get("subsample", 1),
        max_len=feats.get("max_len", None),
    )
    do_norm = not args.no_normalize

    pose_dir = Path(args.pose_dir)
    if args.clean and pose_dir.exists():
        removed = 0
        for f in pose_dir.glob("*.npy"):
            f.unlink()
            removed += 1
        print(f"--clean: removed {removed} existing .npy from {pose_dir} (avoids stale orphans).")
    pose_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []
    skipped = 0
    for i, rec in enumerate(records):
        pose = np.asarray(rec["pose"], dtype=np.float32)
        if pose.ndim != 2 or pose.size == 0:
            skipped += 1
            continue
        if do_norm:
            pose = np.asarray(normalize_process(pose, **norm_kwargs), dtype=np.float32)

        pose_file = pose_dir / f"sample_{i:06d}.npy"
        np.save(pose_file, pose)
        rows.append(
            {
                "sample_id": rec["sample_id"],
                "split": _canonical_split(rec.get("split")),
                "pose_file": str(pose_file),
                "gloss_text": rec.get("gloss_text"),
                "arabic_text": rec.get("arabic_text"),
                "sequence_length": int(pose.shape[0]),
            }
        )
    if skipped:
        print(f"Skipped {skipped} records with invalid pose arrays.")

    df = pd.DataFrame(rows)

    # CTC needs gloss targets; warn (don't crash) when absent so the pipeline still runs.
    has_gloss = df["gloss_text"].notna() & (df["gloss_text"].astype(str).str.strip() != "")
    if not has_gloss.any():
        print("WARNING: no gloss labels present — manifests will train no CTC targets.")
        print("         Re-run load_pose_pkl.py with --labels <csv> to attach gloss/Arabic. (TODO)")

    # Decide splits.
    df["split"] = df["split"].where(df["split"].isin(["train", "dev", "test"]), "")
    any_real_split = (df["split"] != "").any()
    if any_real_split:
        # Label-driven: honor the benchmark split from the labels. Any labeled row that is
        # missing a split (shouldn't normally happen) defaults to train.
        n_missing = int((df["split"] == "").sum())
        if n_missing:
            print(f"{n_missing} labeled rows had no split -> assigned to train.")
            df.loc[df["split"] == "", "split"] = "train"
        print(f"Using benchmark splits from labels: {df['split'].value_counts().to_dict()}")
    else:
        print("No split labels -> deterministic random split.")
        rng = np.random.default_rng(args.seed)
        idx = rng.permutation(len(df))
        n = len(df)
        n_train, n_dev = int(n * args.train), int(n * args.dev)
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

    print(f"\nNormalized poses -> {pose_dir}/  | manifest schema: {OUT_COLUMNS}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build train/dev/test pose manifests.")
    parser.add_argument("--standardized", default="data/processed/standardized.pkl")
    parser.add_argument("--labels", default=None, help="Labels CSV (sample_id,gloss_text,arabic_text,split) to merge.")
    parser.add_argument("--keep-unlabeled", action="store_true", help="Keep samples without gloss labels.")
    parser.add_argument("--clean", action="store_true", help="Delete existing pose .npy first (avoid stale orphans).")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--pose-dir", default="data/processed/pose")
    parser.add_argument("--out-dir", default="data/manifests")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-normalize", action="store_true", help="Store raw (reshaped) poses.")
    parser.add_argument("--num-dims", type=int, default=None)
    parser.add_argument("--left-idx", type=int, default=None)
    parser.add_argument("--right-idx", type=int, default=None)
    parser.add_argument("--train", type=float, default=0.8)
    parser.add_argument("--dev", type=float, default=0.1)
    parser.add_argument("--test", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build(args)


if __name__ == "__main__":
    main()
