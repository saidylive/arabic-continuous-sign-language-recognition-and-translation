"""PyTorch Dataset + collate for gloss->Arabic translation.

Source = gloss word ids (no BOS/EOS). Target = [BOS] + Arabic word ids + [EOS]
(teacher forcing shifts the target in the training loop).
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset

from src.translation.vocab import BOS_ID, EOS_ID, PAD_ID, UNK_ID, Vocab


class TranslationDataset(Dataset):
    def __init__(self, csv: str | Path, src_vocab: Vocab, tgt_vocab: Vocab, max_len: int = 64):
        df = pd.read_csv(csv)
        df = df[df["gloss_text"].notna() & df["arabic_text"].notna()]
        self.src = df["gloss_text"].astype(str).tolist()
        self.tgt = df["arabic_text"].astype(str).tolist()
        self.sv, self.tv, self.max_len = src_vocab, tgt_vocab, max_len
        if not self.src:
            raise RuntimeError(f"No usable pairs in {csv}.")

    def __len__(self) -> int:
        return len(self.src)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, torch.Tensor]:
        s = self.sv.encode(self.src[i])[: self.max_len] or [UNK_ID]
        t = self.tv.encode(self.tgt[i])[: self.max_len - 2]
        t = [BOS_ID] + t + [EOS_ID]
        return torch.tensor(s, dtype=torch.long), torch.tensor(t, dtype=torch.long)


def make_collate(pad_id: int = PAD_ID):
    """Pad a batch of (src, tgt) to rectangular [N, S] / [N, T] tensors."""

    def collate(batch: List[Tuple[torch.Tensor, torch.Tensor]]):
        srcs, tgts = zip(*batch)
        s_max = max(x.size(0) for x in srcs)
        t_max = max(x.size(0) for x in tgts)
        src = torch.full((len(batch), s_max), pad_id, dtype=torch.long)
        tgt = torch.full((len(batch), t_max), pad_id, dtype=torch.long)
        for i, (s, t) in enumerate(zip(srcs, tgts)):
            src[i, : s.size(0)] = s
            tgt[i, : t.size(0)] = t
        return src, tgt

    return collate
