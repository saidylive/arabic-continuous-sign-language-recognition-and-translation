"""PyTorch Dataset + collate_fn for pose-sequence -> gloss CTC training.

Input is a per-sample pose array of shape [T, F] (loaded from `pose_path`).
The model consumes batched, padded tensors of shape [B, T, F].
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.utils.vocab import Vocab


class IsharahPoseDataset(Dataset):
    """Loads per-sample pose `.npy` arrays and encodes gloss targets.

    Each item is a dict:
        pose:          FloatTensor [T, F]   -- per-frame pose features
        labels:        LongTensor  [L]      -- gloss token ids (no blanks)
        input_length:  int                  -- T
        target_length: int                  -- L

    Optional `transform(pose_np) -> pose_np` (e.g. normalization / augmentation) is
    applied to the raw [T, F] array before tensor conversion.
    Samples whose pose file is missing are skipped at construction time.
    """

    def __init__(
        self,
        manifest_csv: str | Path,
        vocab: Vocab,
        gloss_col: str = "gloss_text",
        id_col: str = "sample_id",
        pose_col: str = "pose_file",
        transform=None,
    ):
        self.vocab = vocab
        self.gloss_col = gloss_col
        self.id_col = id_col
        self.pose_col = pose_col
        self.transform = transform

        df = pd.read_csv(manifest_csv)
        records: List[Dict] = []
        missing = 0
        for _, row in df.iterrows():
            pose_path = row.get(pose_col)
            gloss = row.get(gloss_col)
            if not isinstance(pose_path, str) or not pose_path or not Path(pose_path).exists():
                missing += 1
                continue
            if pd.isna(gloss) or str(gloss).strip() == "":
                continue
            records.append(
                {"sample_id": row[id_col], "pose_path": pose_path, "gloss": str(gloss)}
            )

        if missing:
            print(f"[dataset] {missing} samples skipped (missing pose_path .npy).")
        if not records:
            raise RuntimeError(
                f"No usable samples for {manifest_csv}. "
                "Did you run download_pose_dataset.py / build_manifest.py?"
            )
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def feature_dim(self) -> int:
        x = np.load(self.records[0]["pose_path"], mmap_mode="r")
        return int(x.shape[-1])

    def __getitem__(self, idx: int) -> Dict:
        rec = self.records[idx]
        pose = np.load(rec["pose_path"]).astype(np.float32)
        if pose.ndim == 1:
            pose = pose[None, :]
        if self.transform is not None:
            pose = np.asarray(self.transform(pose), dtype=np.float32)

        pose_t = torch.from_numpy(pose)
        labels = torch.tensor(self.vocab.encode(rec["gloss"]), dtype=torch.long)
        return {
            "pose": pose_t,
            "labels": labels,
            "input_length": pose_t.shape[0],
            "target_length": labels.shape[0],
        }


def collate_fn(batch: List[Dict]) -> Dict:
    """Pad variable-length pose sequences and concatenate targets.

    Returns a dict:
        pose:           FloatTensor [B, T_max, F]
        labels:         LongTensor  [sum(L)]   (flattened, for nn.CTCLoss)
        input_lengths:  LongTensor  [B]
        target_lengths: LongTensor  [B]
    """
    batch = sorted(batch, key=lambda b: b["input_length"], reverse=True)
    poses = [b["pose"] for b in batch]
    labels = [b["labels"] for b in batch]

    feat_dim = poses[0].shape[-1]
    t_max = max(p.shape[0] for p in poses)
    padded = torch.zeros(len(poses), t_max, feat_dim, dtype=torch.float32)
    for i, p in enumerate(poses):
        padded[i, : p.shape[0]] = p

    targets = torch.cat(labels) if any(l.numel() for l in labels) else torch.zeros(0, dtype=torch.long)
    input_lengths = torch.tensor([b["input_length"] for b in batch], dtype=torch.long)
    target_lengths = torch.tensor([b["target_length"] for b in batch], dtype=torch.long)
    return {
        "pose": padded,
        "labels": targets,
        "input_lengths": input_lengths,
        "target_lengths": target_lengths,
    }
