"""Gloss vocabulary for CTC.

ID 0 is reserved for the CTC <blank> token. The vocabulary is built from the
whitespace-tokenized gloss strings in the training manifest.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

BLANK = "<blank>"
UNK = "<unk>"


class Vocab:
    """Bidirectional gloss <-> id mapping."""

    def __init__(self, id_to_gloss: List[str]):
        self.id_to_gloss_list = id_to_gloss
        self._gloss_to_id: Dict[str, int] = {g: i for i, g in enumerate(id_to_gloss)}

    def __len__(self) -> int:
        return len(self.id_to_gloss_list)

    @property
    def blank_id(self) -> int:
        return 0

    @property
    def unk_id(self) -> int:
        return self._gloss_to_id[UNK]

    def gloss_to_id(self, gloss: str) -> int:
        return self._gloss_to_id.get(gloss, self.unk_id)

    def id_to_gloss(self, idx: int) -> str:
        if 0 <= idx < len(self.id_to_gloss_list):
            return self.id_to_gloss_list[idx]
        return UNK

    def encode(self, text: str) -> List[int]:
        """Tokenize a gloss string into a list of ids (UNK skipped is NOT done)."""
        return [self.gloss_to_id(tok) for tok in str(text).split()]

    def decode(self, ids: List[int]) -> str:
        """Map ids back to a gloss string, dropping blanks."""
        toks = [self.id_to_gloss(i) for i in ids if i != self.blank_id]
        return " ".join(toks)

    # ---- persistence -------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"id_to_gloss": self.id_to_gloss_list}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["id_to_gloss"])


def build_vocab(train_csv: str | Path, gloss_col: str = "gloss_text", min_freq: int = 1) -> Vocab:
    """Build a Vocab from the training manifest.

    Reserves id 0 for <blank> and id 1 for <unk>.
    """
    df = pd.read_csv(train_csv)
    if gloss_col not in df.columns:
        raise KeyError(f"Column '{gloss_col}' not in {train_csv}. Found: {list(df.columns)}")

    freq: Dict[str, int] = {}
    for text in df[gloss_col].fillna(""):
        for tok in str(text).split():
            freq[tok] = freq.get(tok, 0) + 1

    glosses = sorted([g for g, c in freq.items() if c >= min_freq])
    id_to_gloss = [BLANK, UNK] + glosses
    return Vocab(id_to_gloss)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build gloss vocabulary for CTC.")
    parser.add_argument("--train", default="data/manifests/train.csv")
    parser.add_argument("--gloss-col", default="gloss_text")
    parser.add_argument("--out", default="data/processed/gloss_vocab.json")
    parser.add_argument("--min-freq", type=int, default=1)
    args = parser.parse_args()

    vocab = build_vocab(args.train, args.gloss_col, args.min_freq)
    vocab.save(args.out)
    print(f"Built vocab of size {len(vocab)} (incl. <blank>, <unk>) -> {args.out}")


if __name__ == "__main__":
    main()
