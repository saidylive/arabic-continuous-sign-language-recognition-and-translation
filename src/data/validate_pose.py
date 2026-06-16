"""Validate the normalized pose dataset and emit a data quality report.

Checks, per split (train/dev/test) from the manifests:
  * sequence lengths       (min/max/mean, empties)
  * feature counts F       (consistency across samples)
  * missing frames         (all-zero frames)
  * invalid values         (NaN / Inf)
  * label coverage         (gloss_text / arabic_text present)

Writes outputs/data_report.json.

Usage:
    python src/data/validate_pose.py
    python src/data/validate_pose.py --manifest-dir data/manifests --limit 100
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def _validate_split(df: pd.DataFrame, limit: Optional[int]) -> Dict:
    if limit:
        df = df.head(limit)
    n = len(df)
    report: Dict = {
        "num_samples": n,
        "feature_dims": {},
        "seq_len": {},
        "missing_pose_files": 0,
        "samples_with_nan_or_inf": 0,
        "samples_with_missing_frames": 0,
        "total_missing_frames": 0,
        "gloss_coverage": 0,
        "arabic_coverage": 0,
        "issues": [],
    }
    if n == 0:
        return report

    seq_lens: List[int] = []
    feat_dims: Dict[int, int] = {}
    n_nan = n_missing_frames_samples = total_missing_frames = 0
    n_gloss = n_arabic = 0

    for row in df.itertuples(index=False):
        pose_file = getattr(row, "pose_file", None)
        gloss = getattr(row, "gloss_text", None)
        arabic = getattr(row, "arabic_text", None)
        if isinstance(gloss, str) and gloss.strip():
            n_gloss += 1
        if isinstance(arabic, str) and arabic.strip():
            n_arabic += 1

        if not isinstance(pose_file, str) or not Path(pose_file).exists():
            report["missing_pose_files"] += 1
            continue
        arr = np.load(pose_file)
        if arr.ndim != 2:
            report["issues"].append(f"{getattr(row, 'sample_id', '?')}: ndim={arr.ndim} (expected 2)")
            continue

        seq_lens.append(int(arr.shape[0]))
        feat_dims[int(arr.shape[1])] = feat_dims.get(int(arr.shape[1]), 0) + 1
        if not np.isfinite(arr).all():
            n_nan += 1
        zero_frames = int(np.sum(~np.any(arr != 0.0, axis=1)))
        if zero_frames:
            n_missing_frames_samples += 1
            total_missing_frames += zero_frames

    report["feature_dims"] = feat_dims
    if len(feat_dims) > 1:
        report["issues"].append(f"inconsistent feature dim F across samples: {feat_dims}")
    if seq_lens:
        report["seq_len"] = {
            "min": int(np.min(seq_lens)),
            "max": int(np.max(seq_lens)),
            "mean": round(float(np.mean(seq_lens)), 2),
            "empty": int(np.sum(np.array(seq_lens) == 0)),
        }
    report["samples_with_nan_or_inf"] = n_nan
    report["samples_with_missing_frames"] = n_missing_frames_samples
    report["total_missing_frames"] = total_missing_frames
    report["gloss_coverage"] = n_gloss
    report["arabic_coverage"] = n_arabic
    if n_gloss == 0:
        report["issues"].append("no gloss labels — CTC training has no targets (attach --labels)")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate normalized pose data.")
    parser.add_argument("--manifest-dir", default="data/manifests")
    parser.add_argument("--out", default="outputs/data_report.json")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    report: Dict = {"splits": {}, "ok": True}
    for split in ["train", "dev", "test"]:
        path = Path(args.manifest_dir) / f"{split}.csv"
        if not path.exists():
            report["splits"][split] = {"error": f"{path} not found"}
            continue
        df = pd.read_csv(path)
        split_report = _validate_split(df, args.limit)
        report["splits"][split] = split_report
        if split_report["issues"] or split_report["missing_pose_files"] or split_report["samples_with_nan_or_inf"]:
            report["ok"] = False

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nData report -> {out}  | ok={report['ok']}")


if __name__ == "__main__":
    main()
