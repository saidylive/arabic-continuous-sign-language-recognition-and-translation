"""Pose extraction via the MediaPipe **Tasks** API (HandLandmarker + PoseLandmarker +
FaceLandmarker), for mediapipe builds that dropped the legacy `solutions.Holistic`
(e.g. mediapipe >= ~0.10.30 / Python 3.13).

Reproduces the same 86-joint layout as extract_pose_live:
    [ right hand 21 | left hand 21 | lips 19 | body 25 ] x (x, y) = 172

Model `.task` files are downloaded once to data/models/mediapipe/ (override with
ISHARAH_MP_MODELS). Hand/body match training exactly; lips use the same best-effort
FaceMesh indices; the dataset's exact lip indices remain a TODO.

Note on handedness: the Tasks HandLandmarker labels hands Left/Right from the image's
perspective, which can be the mirror of the legacy Holistic convention. If live accuracy
looks worse with hands swapped, set ISHARAH_SWAP_HANDS=1.
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np

from src.features.extract_pose_live import (
    BODY_IDXS, LIPS_IDXS, N_BODY, N_LH, N_LIPS, N_RH, NUM_DIMS,
)

_MODELS = {
    "hand": (
        "hand_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
        "float16/latest/hand_landmarker.task",
    ),
    "pose": (
        "pose_landmarker_lite.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/"
        "float16/latest/pose_landmarker_lite.task",
    ),
    "face": (
        "face_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/"
        "float16/latest/face_landmarker.task",
    ),
}
_SWAP_HANDS = os.environ.get("ISHARAH_SWAP_HANDS", "0") == "1"


def _models_dir() -> Path:
    d = Path(os.environ.get("ISHARAH_MP_MODELS", "data/models/mediapipe"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _ensure_model(key: str) -> str:
    name, url = _MODELS[key]
    path = _models_dir() / name
    if not path.exists():
        print(f"[pose-tasks] downloading {name} ...")
        urllib.request.urlretrieve(url, path)
    return str(path)


class TasksPoseExtractor:
    """Per-frame 172-d pose via MediaPipe Tasks (IMAGE mode). Drop-in for HolisticPoseExtractor."""

    def __init__(self, use_lips: bool = True, model_complexity: int = 1):
        import cv2  # noqa: F401  (ensures opencv present)
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._cv2 = cv2
        self.use_lips = use_lips

        def base(key):
            return mpp.BaseOptions(model_asset_path=_ensure_model(key))

        self.hand = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(base_options=base("hand"), num_hands=2,
                                         running_mode=vision.RunningMode.IMAGE)
        )
        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(base_options=base("pose"), num_poses=1,
                                         running_mode=vision.RunningMode.IMAGE)
        )
        self.face = None
        if use_lips:
            self.face = vision.FaceLandmarker.create_from_options(
                vision.FaceLandmarkerOptions(base_options=base("face"), num_faces=1,
                                             running_mode=vision.RunningMode.IMAGE)
            )

    def frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        rgb = self._cv2.cvtColor(frame_bgr, self._cv2.COLOR_BGR2RGB)
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

        rh = np.zeros((N_RH, NUM_DIMS), np.float32)
        lh = np.zeros((N_LH, NUM_DIMS), np.float32)
        lips = np.zeros((N_LIPS, NUM_DIMS), np.float32)
        body = np.zeros((N_BODY, NUM_DIMS), np.float32)

        hres = self.hand.detect(mp_img)
        for lmks, handed in zip(hres.hand_landmarks, hres.handedness):
            arr = np.array([[p.x, p.y] for p in lmks], dtype=np.float32)
            is_right = (handed[0].category_name == "Right") ^ _SWAP_HANDS
            if is_right:
                rh = arr
            else:
                lh = arr

        pres = self.pose.detect(mp_img)
        if pres.pose_landmarks:
            pl = pres.pose_landmarks[0]
            for j, i in enumerate(BODY_IDXS):
                if i < len(pl):
                    body[j] = [pl[i].x, pl[i].y]

        if self.use_lips and self.face is not None:
            fres = self.face.detect(mp_img)
            if fres.face_landmarks:
                fl = fres.face_landmarks[0]
                for j, idx in enumerate(LIPS_IDXS):
                    if idx < len(fl):
                        lips[j] = [fl[idx].x, fl[idx].y]

        return np.concatenate(
            [rh.reshape(-1), lh.reshape(-1), lips.reshape(-1), body.reshape(-1)]
        ).astype(np.float32)

    def close(self) -> None:
        for d in (self.hand, self.pose, self.face):
            if d is not None:
                try:
                    d.close()
                except Exception:  # noqa: BLE001
                    pass
