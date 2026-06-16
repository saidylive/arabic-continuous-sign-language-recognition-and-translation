"""Optional: extract raw RGB frames from videos (alternative to pose features).

Saves decoded/resized frames as a [T, H, W, 3] uint8 .npy per video. The baseline
pipeline uses pose keypoints (extract_pose.py); this script is provided for a
future Video -> Gloss CNN/Conformer baseline.

Usage:
    python src/features/extract_frames.py --split train --limit 20 --size 224
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


def _video_exists(path: Optional[str]) -> bool:
    return bool(path) and Path(str(path)).exists()


def extract_frames(video_path: str, size: int, stride: int) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    frames: List[np.ndarray] = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            frame = cv2.resize(frame, (size, size))
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    if not frames:
        return None
    return np.stack(frames).astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract RGB frames from videos.")
    parser.add_argument("--split", default="train", choices=["train", "dev", "test"])
    parser.add_argument("--manifest-dir", default="data/manifests")
    parser.add_argument("--out-dir", default="data/processed/frames")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--stride", type=int, default=1, help="Keep every Nth frame.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if cv2 is None:
        print("ERROR: opencv-python is required.", file=sys.stderr)
        sys.exit(1)

    manifest = Path(args.manifest_dir) / f"{args.split}.csv"
    if not manifest.exists():
        print(f"ERROR: {manifest} not found. Run build_manifest.py first.", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(manifest)
    if args.limit:
        df = df.head(args.limit)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ok = 0
    for row in df.itertuples(index=False):
        vid = getattr(row, "video_id")
        vpath = getattr(row, "video_path_or_url")
        out_npy = out_dir / f"{vid}.npy"
        if out_npy.exists() and not args.overwrite:
            ok += 1
            continue
        if not _video_exists(vpath):
            print(f"  missing video: {vid} ({vpath})")
            continue
        arr = extract_frames(vpath, args.size, args.stride)
        if arr is None:
            print(f"  no frames: {vid}")
            continue
        np.save(out_npy, arr)
        ok += 1

    print(f"Extracted frames for {ok}/{len(df)} videos -> {out_dir}")


if __name__ == "__main__":
    main()
