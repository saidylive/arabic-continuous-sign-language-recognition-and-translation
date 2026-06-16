"""PyTorch Dataset + collate_fn for keypoint -> gloss CTC training."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.utils.vocab import Vocab


class IsharahKeypointDataset(Dataset):
    """Loads per-video keypoint .npy arrays and encodes gloss targets.

    Each item returns:
        x: FloatTensor [T, F]   -- per-frame keypoint features
        y: LongTensor  [L]      -- gloss token ids (no blanks)
        input_length:  int      -- T
        target_length: int      -- L
    Items whose keypoint file is missing are skipped at construction time.
    """

    def __init__(
        self,
        manifest_csv: str | Path,
        keypoints_dir: str | Path,
        vocab: Vocab,
        gloss_col: str = "gloss_text",
        id_col: str = "video_id",
    ):
        self.keypoints_dir = Path(keypoints_dir)
        self.vocab = vocab
        self.gloss_col = gloss_col
        self.id_col = id_col

        df = pd.read_csv(manifest_csv)
        records = []
        missing = 0
        for _, row in df.iterrows():
            npy = self.keypoints_dir / f"{row[id_col]}.npy"
            gloss = row.get(gloss_col)
            if not npy.exists():
                missing += 1
                continue
            if pd.isna(gloss) or str(gloss).strip() == "":
                continue
            records.append({"video_id": row[id_col], "npy": npy, "gloss": str(gloss)})

        if missing:
            print(f"[dataset] {missing} videos skipped (no keypoint .npy in {self.keypoints_dir}).")
        if not records:
            raise RuntimeError(
                f"No usable samples for {manifest_csv}. "
                "Did you run extract_pose.py for this split?"
            )
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def feature_dim(self) -> int:
        x = np.load(self.records[0]["npy"])
        return int(x.shape[-1])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
        rec = self.records[idx]
        x = np.load(rec["npy"]).astype(np.float32)
        if x.ndim == 1:
            x = x[None, :]
        x = torch.from_numpy(x)

        ids = self.vocab.encode(rec["gloss"])
        y = torch.tensor(ids, dtype=torch.long)
        return x, y, x.shape[0], y.shape[0]


def collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor, int, int]]):
    """Pad variable-length keypoint sequences and concatenate targets.

    Returns:
        xs:            FloatTensor [B, T_max, F]
        ys:            LongTensor  [sum(L)]   (flattened, for nn.CTCLoss)
        input_lengths: LongTensor  [B]
        target_lengths:LongTensor  [B]
    """
    batch = sorted(batch, key=lambda b: b[2], reverse=True)
    xs, ys, in_lens, tgt_lens = zip(*batch)

    feat_dim = xs[0].shape[-1]
    t_max = max(x.shape[0] for x in xs)
    padded = torch.zeros(len(xs), t_max, feat_dim, dtype=torch.float32)
    for i, x in enumerate(xs):
        padded[i, : x.shape[0]] = x

    targets = torch.cat(ys) if any(y.numel() for y in ys) else torch.zeros(0, dtype=torch.long)
    input_lengths = torch.tensor(in_lens, dtype=torch.long)
    target_lengths = torch.tensor(tgt_lens, dtype=torch.long)
    return padded, targets, input_lengths, target_lengths
