"""Greedy CTC decoding."""
from __future__ import annotations

from typing import List

import torch

from src.utils.vocab import Vocab


def greedy_decode_ids(log_probs: torch.Tensor, input_lengths: torch.Tensor, blank: int = 0) -> List[List[int]]:
    """Greedy best-path CTC decode.

    Args:
        log_probs: [T, B, C] log-probabilities.
        input_lengths: [B] valid timesteps per sequence.
        blank: blank token id.
    Returns:
        List (len B) of decoded id sequences (blanks removed, repeats collapsed).
    """
    # [T, B] argmax over classes
    best = log_probs.argmax(dim=-1)              # [T, B]
    best = best.transpose(0, 1)                   # [B, T]
    results: List[List[int]] = []
    for b in range(best.shape[0]):
        length = int(input_lengths[b].item()) if input_lengths is not None else best.shape[1]
        seq = best[b, :length].tolist()
        decoded: List[int] = []
        prev = None
        for tok in seq:
            if tok != prev and tok != blank:
                decoded.append(tok)
            prev = tok
        results.append(decoded)
    return results


def greedy_decode_strings(
    log_probs: torch.Tensor, input_lengths: torch.Tensor, vocab: Vocab
) -> List[str]:
    """Greedy decode straight to gloss strings."""
    id_seqs = greedy_decode_ids(log_probs, input_lengths, blank=vocab.blank_id)
    return [" ".join(vocab.id_to_gloss(i) for i in ids) for ids in id_seqs]
