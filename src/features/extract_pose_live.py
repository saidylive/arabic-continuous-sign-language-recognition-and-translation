"""Live video -> pose extraction (MediaPipe Holistic), matching the Isharah 86-joint layout.

Reproduces the training schema so a trained pose->gloss model can run on real video:

    per frame -> [ right hand 21 | left hand 21 | lips 19 | body 25 ] x (x, y) = 172 features

Fidelity notes:
- Right/left hand: MediaPipe Hands, 21 landmarks each, native order -> exact match.
- Body: MediaPipe Pose landmarks 0..24 (the dataset's UPPER_BODY_IDXS) -> exact match.
  Shoulders are pose 11 / 12 -> global joints 72 / 73 (used by normalize_pose).
- Lips: MediaPipe FaceMesh. The dataset's exact 19 lip indices are UNDOCUMENTED, so
  LIPS_IDXS below is a best-effort outer+inner-lip subset. This is the main fidelity risk
  vs. the training data; use --no-lips to zero the lip block instead of guessing.
  TODO: replace LIPS_IDXS with the dataset's true indices if/when available.

Outputs RAW (unnormalized) [T, 172] / [172] arrays — downstream code (app/inference.py,
realtime_pose_stream.py) applies the shoulder-centering normalization, which cancels the
absolute-coordinate differences between MediaPipe's [0,1] space and the training poses.
"""
from __future__ import annotations

from typing import Iterator, List, Optional

import numpy as np

NUM_DIMS = 2
N_RH, N_LH, N_LIPS, N_BODY = 21, 21, 19, 25
FEATURE_DIM = (N_RH + N_LH + N_LIPS + N_BODY) * NUM_DIMS  # 172

# Body = MediaPipe Pose landmarks 0..24 (first 25 of 33). Matches dataset UPPER_BODY_IDXS.
BODY_IDXS: List[int] = list(range(N_BODY))

# Best-effort 19 FaceMesh lip landmark indices (outer + inner contour). TODO: confirm.
LIPS_IDXS: List[int] = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,  # outer (11)
    78, 95, 88, 178, 87, 14, 317, 402,                  # inner (8)
]
assert len(LIPS_IDXS) == N_LIPS


def _import_cv_mp():
    try:
        import cv2  # noqa: F401
        import mediapipe as mp  # noqa: F401

        return cv2, mp
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "Real-time video->pose needs opencv-python and mediapipe. Install with "
            "`pip install opencv-python mediapipe` (only needed for live/video inference)."
        ) from e


class HolisticPoseExtractor:
    """Wraps MediaPipe Holistic; turns one frame into the 172-d Isharah pose vector."""

    def __init__(self, use_lips: bool = True, model_complexity: int = 1):
        self._cv2, self._mp = _import_cv_mp()
        self.use_lips = use_lips
        self.holistic = self._mp.solutions.holistic.Holistic(
            static_image_mode=False, model_complexity=model_complexity, refine_face_landmarks=False
        )

    @staticmethod
    def _xy(landmarks, idxs, n: int) -> np.ndarray:
        """[n, 2] (x, y) for the given landmark indices; zeros where missing."""
        arr = np.zeros((n, NUM_DIMS), dtype=np.float32)
        if landmarks is None:
            return arr
        pts = landmarks.landmark
        for j, i in enumerate(idxs):
            if i < len(pts):
                arr[j] = [pts[i].x, pts[i].y]
        return arr

    def frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """BGR frame -> [172] raw pose vector (zeros for undetected landmarks)."""
        rgb = self._cv2.cvtColor(frame_bgr, self._cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        r = self.holistic.process(rgb)
        rh = self._xy(r.right_hand_landmarks, range(N_RH), N_RH)
        lh = self._xy(r.left_hand_landmarks, range(N_LH), N_LH)
        lips = (
            self._xy(r.face_landmarks, LIPS_IDXS, N_LIPS)
            if self.use_lips
            else np.zeros((N_LIPS, NUM_DIMS), np.float32)
        )
        body = self._xy(r.pose_landmarks, BODY_IDXS, N_BODY)
        return np.concatenate(
            [rh.reshape(-1), lh.reshape(-1), lips.reshape(-1), body.reshape(-1)]
        ).astype(np.float32)

    def close(self) -> None:
        self.holistic.close()


def make_pose_extractor(use_lips: bool = True):
    """Return a per-frame pose extractor, picking the available MediaPipe API.

    Legacy `solutions.Holistic` (best fidelity, matches training) when present; otherwise
    the Tasks API (HandLandmarker + PoseLandmarker + FaceLandmarker) for newer mediapipe
    builds (>= ~0.10.30 / Python 3.13) that removed the legacy solutions.
    """
    _, mp = _import_cv_mp()
    if hasattr(mp, "solutions"):
        return HolisticPoseExtractor(use_lips=use_lips)
    from src.features.extract_pose_tasks import TasksPoseExtractor

    return TasksPoseExtractor(use_lips=use_lips)


def extract_video(path: str, use_lips: bool = True, stride: int = 1) -> Optional[np.ndarray]:
    """Extract a whole clip -> [T, 172], or None if no frames decoded."""
    cv2, _ = _import_cv_mp()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    ext = make_pose_extractor(use_lips=use_lips)
    frames: List[np.ndarray] = []
    i = 0
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i % stride == 0:
                frames.append(ext.frame(f))
            i += 1
    finally:
        cap.release()
        ext.close()
    return np.stack(frames).astype(np.float32) if frames else None


def stream_camera(cam_index: int = 0, use_lips: bool = True) -> Iterator[np.ndarray]:
    """Yield per-frame [172] pose vectors from a webcam until the stream ends / is interrupted."""
    cv2, _ = _import_cv_mp()
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {cam_index}.")
    ext = make_pose_extractor(use_lips=use_lips)
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            yield ext.frame(f)
    finally:
        cap.release()
        ext.close()
