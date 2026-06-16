"""Sequence metrics for gloss recognition: WER, CER, gloss accuracy."""
from __future__ import annotations

from typing import List, Sequence

try:
    import jiwer
except ImportError:  # pragma: no cover
    jiwer = None


def _prep(references: Sequence[str], hypotheses: Sequence[str]):
    if len(references) != len(hypotheses):
        raise ValueError(f"refs ({len(references)}) and hyps ({len(hypotheses)}) length mismatch")
    refs, hyps = [], []
    for r, h in zip(references, hypotheses):
        r = (r or "").strip()
        h = (h or "").strip()
        refs.append(r if r else "<empty>")
        hyps.append(h if h else "")
    return refs, hyps


def wer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Corpus-level Word (gloss) Error Rate. Each gloss token == one "word"."""
    if jiwer is None:
        raise ImportError("jiwer is required for WER. Install with `pip install jiwer`.")
    refs, hyps = _prep(references, hypotheses)
    return float(jiwer.wer(refs, hyps))


def cer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Corpus-level Character Error Rate over the gloss strings."""
    if jiwer is None:
        raise ImportError("jiwer is required for CER. Install with `pip install jiwer`.")
    refs, hyps = _prep(references, hypotheses)
    return float(jiwer.cer(refs, hyps))


def gloss_accuracy(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Fraction of samples whose predicted gloss string exactly matches the reference."""
    if not references:
        return 0.0
    refs, hyps = _prep(references, hypotheses)
    correct = sum(1 for r, h in zip(refs, hyps) if r == h)
    return correct / len(refs)


def compute_all(references: Sequence[str], hypotheses: Sequence[str]) -> dict:
    """Return {wer, cer, gloss_accuracy, num_samples}."""
    return {
        "wer": wer(references, hypotheses),
        "cer": cer(references, hypotheses),
        "gloss_accuracy": gloss_accuracy(references, hypotheses),
        "num_samples": len(references),
    }


def wer_single(reference: str, hypothesis: str) -> float:
    return wer([reference], [hypothesis])
