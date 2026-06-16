"""Pose-sequence processing for the Isharah Pose pipeline.

All functions operate on a single sequence of shape [T, F] (T frames, F features
per frame, F = num_landmarks * num_dims) and return [T, F]. Missing landmarks are
encoded as zeros and handled gracefully.

This module replaces the old image/frame transforms (extract_frames / extract_pose).

CLI: normalize every pose .npy referenced by a manifest into data/processed/normalized/.
    python src/features/normalize_pose.py --split train --limit 20
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np

EPS = 1e-6


def fill_missing(seq: np.ndarray) -> np.ndarray:
    """Replace all-zero (missing) frames by linear interpolation over time.

    A frame is "missing" if every value is zero. Leading/trailing gaps are filled by
    the nearest valid frame; interior gaps are linearly interpolated. If no frame is
    valid the sequence is returned unchanged.
    """
    seq = seq.astype(np.float32).copy()
    if seq.ndim != 2:
        return seq
    valid = np.any(seq != 0.0, axis=1)
    if valid.all() or not valid.any():
        return seq

    idx = np.arange(seq.shape[0])
    good = idx[valid]
    for f in range(seq.shape[1]):
        seq[:, f] = np.interp(idx, good, seq[good, f])
    return seq


def normalize(
    seq: np.ndarray, num_dims: int = 3, left_idx: int = 1, right_idx: int = 2
) -> np.ndarray:
    """Per-frame normalization: center on the shoulder midpoint, scale by shoulder width.

    Args:
        seq: [T, F] pose sequence.
        num_dims: dims per landmark (e.g. 3 for x,y,z).
        left_idx / right_idx: landmark indices (within the flat per-frame vector,
            measured in landmarks) of the left/right shoulder anchors.
    Falls back to the unchanged frame when the shoulder anchors are missing.
    """
    seq = seq.astype(np.float32).copy()
    out = np.empty_like(seq)
    for t in range(seq.shape[0]):
        pts = seq[t].reshape(-1, num_dims)
        left = pts[left_idx] if left_idx < len(pts) else np.zeros(num_dims, np.float32)
        right = pts[right_idx] if right_idx < len(pts) else np.zeros(num_dims, np.float32)
        if not np.any(left) or not np.any(right):
            out[t] = seq[t]
            continue
        center = (left + right) / 2.0
        scale = float(np.linalg.norm(left - right))
        if scale < EPS:
            out[t] = seq[t]
            continue
        present = np.any(pts != 0.0, axis=1)
        pts[present] = (pts[present] - center) / scale
        out[t] = pts.reshape(-1)
    return out


def smooth(seq: np.ndarray, window: int = 3) -> np.ndarray:
    """Temporal moving-average smoothing along the frame axis (odd window)."""
    seq = seq.astype(np.float32)
    if window <= 1 or seq.shape[0] <= 2:
        return seq
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(seq, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(window, dtype=np.float32) / window
    out = np.empty_like(seq)
    for f in range(seq.shape[1]):
        out[:, f] = np.convolve(padded[:, f], kernel, mode="valid")
    return out


def subsample(seq: np.ndarray, factor: int = 1, max_len: Optional[int] = None) -> np.ndarray:
    """Temporally subsample frames.

    `factor` keeps every Nth frame. If `max_len` is given and the (subsampled)
    sequence is still longer, frames are uniformly sampled down to `max_len`.
    """
    seq = seq.astype(np.float32)
    if factor > 1:
        seq = seq[::factor]
    if max_len is not None and seq.shape[0] > max_len:
        idx = np.linspace(0, seq.shape[0] - 1, max_len).round().astype(int)
        seq = seq[idx]
    return seq


def process(
    seq: np.ndarray,
    num_dims: int = 3,
    left_idx: int = 1,
    right_idx: int = 2,
    smooth_window: int = 3,
    subsample_factor: int = 1,
    max_len: Optional[int] = None,
) -> np.ndarray:
    """Full pose-processing chain: fill_missing -> normalize -> smooth -> subsample."""
    seq = fill_missing(seq)
    seq = normalize(seq, num_dims=num_dims, left_idx=left_idx, right_idx=right_idx)
    seq = smooth(seq, window=smooth_window)
    seq = subsample(seq, factor=subsample_factor, max_len=max_len)
    return seq.astype(np.float32)


def main() -> None:
    import pandas as pd

    parser = argparse.ArgumentParser(description="Normalize pose sequences from a manifest.")
    parser.add_argument("--split", default="train", choices=["train", "dev", "test"])
    parser.add_argument("--manifest-dir", default="data/manifests")
    parser.add_argument("--out-dir", default="data/processed/normalized")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--num-dims", type=int, default=2)   # Isharah-2000 PKL is (x, y)
    parser.add_argument("--left-idx", type=int, default=72)  # global joint 61+11 (left shoulder)
    parser.add_argument("--right-idx", type=int, default=73) # global joint 61+12 (right shoulder)
    parser.add_argument("--smooth-window", type=int, default=3)
    parser.add_argument("--subsample", type=int, default=1)
    parser.add_argument("--max-len", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    manifest = Path(args.manifest_dir) / f"{args.split}.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} not found. Run build_manifest.py first.")

    df = pd.read_csv(manifest)
    if args.limit:
        df = df.head(args.limit)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ok = 0
    for row in df.itertuples(index=False):
        sample_id = getattr(row, "sample_id")
        pose_path = getattr(row, "pose_file")
        out_npy = out_dir / f"{sample_id}.npy"
        if out_npy.exists() and not args.overwrite:
            ok += 1
            continue
        if not isinstance(pose_path, str) or not Path(pose_path).exists():
            print(f"  missing pose: {sample_id}")
            continue
        seq = np.load(pose_path).astype(np.float32)
        seq = process(
            seq,
            num_dims=args.num_dims,
            left_idx=args.left_idx,
            right_idx=args.right_idx,
            smooth_window=args.smooth_window,
            subsample_factor=args.subsample,
            max_len=args.max_len,
        )
        np.save(out_npy, seq)
        ok += 1

    print(f"Normalized {ok}/{len(df)} sequences -> {out_dir}")


if __name__ == "__main__":
    main()
