"""Pose-sequence augmentation for training (replaces image augmentation).

All transforms operate on a single [T, F] float32 array and return [T, F]. They are
applied on-the-fly in the dataset's `transform` hook during training only.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def temporal_jitter(seq: np.ndarray, max_shift: int = 2, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Randomly resample frame indices with small per-step jitter (speed perturbation)."""
    rng = rng or np.random.default_rng()
    t = seq.shape[0]
    if t < 3 or max_shift <= 0:
        return seq
    jitter = rng.integers(-max_shift, max_shift + 1, size=t)
    idx = np.clip(np.arange(t) + jitter, 0, t - 1)
    idx.sort()  # keep monotonic time order
    return seq[idx]


def frame_drop(seq: np.ndarray, drop_prob: float = 0.1, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Randomly drop frames (keeps at least 2). Simulates dropped detections."""
    rng = rng or np.random.default_rng()
    t = seq.shape[0]
    if t < 3 or drop_prob <= 0:
        return seq
    keep = rng.random(t) >= drop_prob
    if keep.sum() < 2:
        return seq
    return seq[keep]


def gaussian_noise(seq: np.ndarray, sigma: float = 0.01, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Add small gaussian noise to present (non-zero) landmarks only."""
    rng = rng or np.random.default_rng()
    if sigma <= 0:
        return seq
    noise = rng.normal(0.0, sigma, size=seq.shape).astype(np.float32)
    mask = (seq != 0.0).astype(np.float32)  # don't perturb missing-landmark zeros
    return (seq + noise * mask).astype(np.float32)


class PoseAugment:
    """Composable augmentation applied per-sample during training.

    Usage:
        aug = PoseAugment(enabled=True, **cfg["training"]["augment"])
        dataset = IsharahPoseDataset(..., transform=aug)
    """

    def __init__(
        self,
        enabled: bool = True,
        temporal_jitter_max: int = 2,
        frame_drop_prob: float = 0.1,
        gaussian_sigma: float = 0.01,
        seed: Optional[int] = None,
    ):
        self.enabled = enabled
        self.temporal_jitter_max = temporal_jitter_max
        self.frame_drop_prob = frame_drop_prob
        self.gaussian_sigma = gaussian_sigma
        self.rng = np.random.default_rng(seed)

    def __call__(self, seq: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return seq
        seq = temporal_jitter(seq, self.temporal_jitter_max, self.rng)
        seq = frame_drop(seq, self.frame_drop_prob, self.rng)
        seq = gaussian_noise(seq, self.gaussian_sigma, self.rng)
        return seq.astype(np.float32)
