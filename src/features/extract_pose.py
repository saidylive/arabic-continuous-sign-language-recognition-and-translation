"""Extract per-frame pose / hand keypoints from videos using MediaPipe Holistic.

For each video in a manifest split, this writes a [T, F] float32 array to
data/processed/keypoints/<video_id>.npy, where F = num_landmarks * num_dims.

Feature layout (per frame, concatenated in this order):
    [ upper-body pose landmarks ] [ left hand 21 ] [ right hand 21 ]
Missing landmarks (not detected in a frame) are filled with zeros.

Usage:
    python src/features/extract_pose.py --split train --limit 20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:
    import mediapipe as mp
except ImportError:  # pragma: no cover
    mp = None

# Upper-body pose landmark indices (MediaPipe Pose, 33 total). Default keeps
# nose, shoulders, elbows, wrists, hips. Override with --pose-indices.
DEFAULT_POSE_INDICES = [0, 11, 12, 13, 14, 15, 16, 23, 24]
NUM_HAND_LANDMARKS = 21
NUM_DIMS = 3  # x, y, z


def _video_exists(path: Optional[str]) -> bool:
    return bool(path) and Path(str(path)).exists()


def _landmarks_to_array(landmarks, indices: Optional[List[int]], n_expected: int) -> np.ndarray:
    """Return a [len(indices) or n_expected, 3] array, zeros if landmarks is None."""
    count = len(indices) if indices is not None else n_expected
    arr = np.zeros((count, NUM_DIMS), dtype=np.float32)
    if landmarks is None:
        return arr
    pts = landmarks.landmark
    if indices is None:
        for i in range(min(n_expected, len(pts))):
            arr[i] = [pts[i].x, pts[i].y, pts[i].z]
    else:
        for j, idx in enumerate(indices):
            if idx < len(pts):
                arr[j] = [pts[idx].x, pts[idx].y, pts[idx].z]
    return arr


def extract_video(video_path: str, holistic, pose_indices: List[int]) -> Optional[np.ndarray]:
    """Run Holistic over a video and return a [T, F] array, or None on failure."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    frames: List[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = holistic.process(rgb)

        pose = _landmarks_to_array(results.pose_landmarks, pose_indices, len(pose_indices))
        lh = _landmarks_to_array(results.left_hand_landmarks, None, NUM_HAND_LANDMARKS)
        rh = _landmarks_to_array(results.right_hand_landmarks, None, NUM_HAND_LANDMARKS)

        feat = np.concatenate([pose.reshape(-1), lh.reshape(-1), rh.reshape(-1)])
        frames.append(feat)

    cap.release()
    if not frames:
        return None
    return np.stack(frames).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract MediaPipe Holistic keypoints.")
    parser.add_argument("--split", default="train", choices=["train", "dev", "test"])
    parser.add_argument("--manifest-dir", default="data/manifests")
    parser.add_argument("--out-dir", default="data/processed/keypoints")
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--pose-indices", type=int, nargs="*", default=DEFAULT_POSE_INDICES)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if cv2 is None or mp is None:
        print("ERROR: opencv-python and mediapipe are required.", file=sys.stderr)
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
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    feat_dim = (len(args.pose_indices) + 2 * NUM_HAND_LANDMARKS) * NUM_DIMS
    print(f"Feature dim per frame: {feat_dim}")

    mp_holistic = mp.solutions.holistic
    log: List[dict] = []
    ok_count = 0

    try:
        from tqdm import tqdm

        iterator = tqdm(df.itertuples(index=False), total=len(df))
    except ImportError:
        iterator = df.itertuples(index=False)

    with mp_holistic.Holistic(
        static_image_mode=False, model_complexity=1, refine_face_landmarks=False
    ) as holistic:
        for row in iterator:
            vid = getattr(row, "video_id")
            vpath = getattr(row, "video_path_or_url")
            out_npy = out_dir / f"{vid}.npy"

            if out_npy.exists() and not args.overwrite:
                log.append({"video_id": vid, "status": "skip_exists"})
                ok_count += 1
                continue

            if not _video_exists(vpath):
                # TODO: if Isharah serves remote URLs, download to data/raw first.
                log.append({"video_id": vid, "status": "missing_video", "path": str(vpath)})
                continue

            try:
                arr = extract_video(vpath, holistic, args.pose_indices)
            except Exception as e:  # noqa: BLE001
                log.append({"video_id": vid, "status": "error", "error": str(e)})
                continue

            if arr is None or arr.shape[0] == 0:
                log.append({"video_id": vid, "status": "no_frames"})
                continue

            np.save(out_npy, arr)
            log.append({"video_id": vid, "status": "ok", "shape": list(arr.shape)})
            ok_count += 1

    log_path = log_dir / f"extract_pose_{args.split}.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    print(f"\nExtracted {ok_count}/{len(df)} videos. Log -> {log_path}")


if __name__ == "__main__":
    main()
