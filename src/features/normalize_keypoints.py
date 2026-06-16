"""Per-frame keypoint normalization.

Keypoints are centered on the shoulder midpoint and scaled by the inter-shoulder
distance, so the representation is invariant to signer position and camera scale.
All operations fall back safely when landmarks are missing (encoded as zeros).
"""
from __future__ import annotations

import numpy as np

# Index of the pose landmarks (within the upper-body pose slice) used as anchors.
# These correspond to MediaPipe pose landmarks 11 (left shoulder) and 12 (right
# shoulder). extract_pose.py lays out pose landmarks first, so anchor indices are
# given relative to the pose block and resolved by the caller.
EPS = 1e-6


def normalize_frame(frame: np.ndarray, left_sh: np.ndarray, right_sh: np.ndarray) -> np.ndarray:
    """Normalize a single flattened frame given shoulder anchor coordinates.

    Args:
        frame: [F] flattened (x, y, z, ...) keypoints for one frame.
        left_sh / right_sh: [num_dims] coordinates of left/right shoulder, or zeros.
    Returns:
        Normalized [F] frame. If anchors are missing (all zeros) the frame is
        returned unchanged.
    """
    num_dims = left_sh.shape[0]
    if not np.any(left_sh) or not np.any(right_sh):
        return frame  # cannot normalize without both shoulders

    center = (left_sh + right_sh) / 2.0
    scale = float(np.linalg.norm(left_sh - right_sh))
    if scale < EPS:
        return frame

    pts = frame.reshape(-1, num_dims)
    # Only shift/scale rows that are not all-zero (i.e. present landmarks).
    present = np.any(pts != 0.0, axis=1)
    pts[present] = (pts[present] - center) / scale
    return pts.reshape(-1)


def normalize_sequence(seq: np.ndarray, num_dims: int, left_idx: int, right_idx: int) -> np.ndarray:
    """Normalize every frame of a [T, F] sequence.

    Args:
        seq: [T, F] keypoint sequence.
        num_dims: dims per landmark (e.g. 3 for x,y,z).
        left_idx / right_idx: landmark indices (0-based, within the flat F vector
            measured in landmarks) of the left/right shoulder.
    """
    seq = seq.astype(np.float32).copy()
    out = np.empty_like(seq)
    for t in range(seq.shape[0]):
        pts = seq[t].reshape(-1, num_dims)
        left_sh = pts[left_idx] if left_idx < len(pts) else np.zeros(num_dims, np.float32)
        right_sh = pts[right_idx] if right_idx < len(pts) else np.zeros(num_dims, np.float32)
        out[t] = normalize_frame(seq[t], left_sh, right_sh)
    return out
