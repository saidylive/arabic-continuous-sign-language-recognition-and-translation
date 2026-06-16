"""CTC decoding: greedy best-path and prefix beam search (no external deps, no LM)."""
from __future__ import annotations

from collections import defaultdict
from typing import List, Tuple

import numpy as np
import torch

from src.utils.vocab import Vocab

NEG_INF = -float("inf")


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


# --------------------------------------------------------------------------- #
# Prefix beam search (Hannun et al., 2014), no language model.
# Tracks, per prefix, the log-probs of ending in blank (p_b) vs non-blank (p_nb).
# Per-timestep symbol pruning (top-k) keeps it tractable; it is still much slower
# than greedy, so it is an eval-time option, not used during training.
# --------------------------------------------------------------------------- #
def _logaddexp(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    return float(np.logaddexp(a, b))


def _beam_search_single(log_probs: np.ndarray, blank: int, beam_width: int, topk: int) -> List[int]:
    """Decode one [T, C] log-prob matrix to an id sequence."""
    T, C = log_probs.shape
    topk = min(topk, C)
    # beam: prefix(tuple) -> (p_b, p_nb) in log space
    beam: dict = {(): (0.0, NEG_INF)}
    for t in range(T):
        row = log_probs[t]
        # candidate non-blank symbols: top-k by prob this frame (blank handled separately)
        cand = [c for c in np.argpartition(row, -topk)[-topk:] if c != blank]
        nxt: dict = defaultdict(lambda: (NEG_INF, NEG_INF))
        for prefix, (p_b, p_nb) in beam.items():
            # extend by blank -> same prefix, ends in blank
            cb, cnb = nxt[prefix]
            nxt[prefix] = (_logaddexp(cb, _logaddexp(p_b + row[blank], p_nb + row[blank])), cnb)
            last = prefix[-1] if prefix else -1
            for c in cand:
                pc = row[c]
                if c == last:
                    # repeat of last char: stay (from non-blank) and also start a new copy (from blank)
                    cb, cnb = nxt[prefix]
                    nxt[prefix] = (cb, _logaddexp(cnb, p_nb + pc))
                    np_ = prefix + (c,)
                    nb_b, nb_nb = nxt[np_]
                    nxt[np_] = (nb_b, _logaddexp(nb_nb, p_b + pc))
                else:
                    np_ = prefix + (c,)
                    nb_b, nb_nb = nxt[np_]
                    nxt[np_] = (nb_b, _logaddexp(nb_nb, _logaddexp(p_b + pc, p_nb + pc)))
        # prune to beam_width by total prob
        scored: List[Tuple[tuple, Tuple[float, float]]] = sorted(
            nxt.items(), key=lambda kv: _logaddexp(kv[1][0], kv[1][1]), reverse=True
        )
        beam = dict(scored[:beam_width])
    best = max(beam.items(), key=lambda kv: _logaddexp(kv[1][0], kv[1][1]))
    return [int(c) for c in best[0]]


def beam_search_decode_ids(
    log_probs: torch.Tensor, input_lengths: torch.Tensor, blank: int = 0,
    beam_width: int = 10, topk: int = 25,
) -> List[List[int]]:
    """Prefix beam search over [T, B, C] log-probs. Returns id sequences (no blanks)."""
    lp = log_probs.detach().cpu().float().numpy()  # [T, B, C]
    B = lp.shape[1]
    results: List[List[int]] = []
    for b in range(B):
        length = int(input_lengths[b].item()) if input_lengths is not None else lp.shape[0]
        results.append(_beam_search_single(lp[:length, b, :], blank, beam_width, topk))
    return results


def beam_search_decode_strings(
    log_probs: torch.Tensor, input_lengths: torch.Tensor, vocab: Vocab,
    beam_width: int = 10, topk: int = 25,
) -> List[str]:
    """Beam-search decode straight to gloss strings."""
    id_seqs = beam_search_decode_ids(
        log_probs, input_lengths, blank=vocab.blank_id, beam_width=beam_width, topk=topk
    )
    return [" ".join(vocab.id_to_gloss(i) for i in ids) for ids in id_seqs]
