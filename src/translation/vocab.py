"""Word-level vocabulary for the small gloss->Arabic Transformer.

Whitespace tokenization (MVP — no SentencePiece). Reserved ids:
    <PAD>=0  <BOS>=1  <EOS>=2  <UNK>=3
Separate source (gloss) and target (Arabic) vocabularies are built from train.csv.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List

PAD_ID, BOS_ID, EOS_ID, UNK_ID = 0, 1, 2, 3
SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]


def tokenize(text: str) -> List[str]:
    """Whitespace word-level tokenizer."""
    return str(text).split()


class Vocab:
    """Bidirectional token <-> id map with the 4 reserved special tokens first."""

    def __init__(self, itos: List[str]):
        self.itos: List[str] = list(itos)
        self.stoi: Dict[str, int] = {t: i for i, t in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, text: str, add_bos_eos: bool = False) -> List[int]:
        ids = [self.stoi.get(tok, UNK_ID) for tok in tokenize(text)]
        if add_bos_eos:
            ids = [BOS_ID] + ids + [EOS_ID]
        return ids

    def decode(self, ids: Iterable[int], strip_special: bool = True) -> str:
        toks: List[str] = []
        for i in ids:
            i = int(i)
            if strip_special and i in (PAD_ID, BOS_ID, EOS_ID):
                continue
            toks.append(self.itos[i] if 0 <= i < len(self.itos) else "<UNK>")
        return " ".join(toks)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"itos": self.itos}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f)["itos"])


def build_vocab(texts: Iterable[str], min_freq: int = 1) -> Vocab:
    """Build a Vocab from a list of strings; tokens kept if count >= min_freq."""
    freq: Dict[str, int] = {}
    for text in texts:
        for tok in tokenize(text):
            freq[tok] = freq.get(tok, 0) + 1
    toks = sorted([t for t, c in freq.items() if c >= min_freq])
    return Vocab(list(SPECIAL_TOKENS) + toks)
