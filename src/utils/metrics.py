"""Word Error Rate (WER) over gloss sequences using jiwer."""
from __future__ import annotations

from typing import List, Sequence

try:
    import jiwer
except ImportError:  # pragma: no cover
    jiwer = None


def wer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Corpus-level WER between reference and hypothesis gloss strings.

    Strings are whitespace-tokenized (each gloss == one "word").
    Empty references are replaced with a placeholder so jiwer does not divide by zero.
    """
    if jiwer is None:
        raise ImportError("jiwer is required for WER. Install with `pip install jiwer`.")
    if len(references) != len(hypotheses):
        raise ValueError(f"refs ({len(references)}) and hyps ({len(hypotheses)}) length mismatch")

    refs: List[str] = []
    hyps: List[str] = []
    for r, h in zip(references, hypotheses):
        r = (r or "").strip()
        h = (h or "").strip()
        refs.append(r if r else "<empty>")
        hyps.append(h if h else "")
    return float(jiwer.wer(refs, hyps))


def wer_single(reference: str, hypothesis: str) -> float:
    return wer([reference], [hypothesis])
