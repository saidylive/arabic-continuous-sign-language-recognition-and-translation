"""A small from-scratch Transformer seq2seq for gloss->Arabic (no pretrained weights).

Pure PyTorch nn.Transformer: source/target embeddings + sinusoidal positional encoding
+ encoder/decoder + output projection. CPU-friendly defaults.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from src.translation.vocab import BOS_ID, EOS_ID, PAD_ID, Vocab


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 64, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [N, T, d_model]
        return self.dropout(x + self.pe[:, : x.size(1)])


class SmallTransformerSeq2Seq(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int = 192,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        dim_feedforward: int = 768,
        dropout: float = 0.2,
        max_len: int = 64,
        pad_id: int = PAD_ID,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.max_len = max_len
        self.scale = math.sqrt(d_model)
        self.src_emb = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_id)
        self.tgt_emb = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_id)
        self.pos = PositionalEncoding(d_model, max_len, dropout)
        self.transformer = nn.Transformer(
            d_model=d_model, nhead=nhead,
            num_encoder_layers=num_encoder_layers, num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True,
        )
        # Avoid the CPU nested-tensor fast-path (prototype) warning; no effect on results.
        if hasattr(self.transformer.encoder, "enable_nested_tensor"):
            self.transformer.encoder.enable_nested_tensor = False
        self.proj = nn.Linear(d_model, tgt_vocab_size)

    @staticmethod
    def _causal_mask(sz: int, device) -> torch.Tensor:
        # Boolean mask (True = position not allowed to attend), matching the boolean
        # key_padding_mask type so PyTorch doesn't warn about mismatched mask types.
        return torch.triu(torch.ones(sz, sz, dtype=torch.bool, device=device), diagonal=1)

    def _embed_src(self, src: torch.Tensor) -> torch.Tensor:
        return self.pos(self.src_emb(src) * self.scale)

    def _embed_tgt(self, tgt: torch.Tensor) -> torch.Tensor:
        return self.pos(self.tgt_emb(tgt) * self.scale)

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        """src: [N, S], tgt_in: [N, T] -> logits [N, T, tgt_vocab]."""
        src_pad = src == self.pad_id
        tgt_pad = tgt_in == self.pad_id
        out = self.transformer(
            self._embed_src(src), self._embed_tgt(tgt_in),
            tgt_mask=self._causal_mask(tgt_in.size(1), src.device),
            src_key_padding_mask=src_pad, tgt_key_padding_mask=tgt_pad,
            memory_key_padding_mask=src_pad,
        )
        return self.proj(out)

    @torch.no_grad()
    def greedy_decode(
        self, src: torch.Tensor, max_len: Optional[int] = None,
        bos_id: int = BOS_ID, eos_id: int = EOS_ID,
    ) -> torch.Tensor:
        """src: [N, S] -> generated id sequences [N, L] (incl. BOS, up to EOS/max_len)."""
        self.eval()
        max_len = max_len or self.max_len
        device = src.device
        src_pad = src == self.pad_id
        memory = self.transformer.encoder(self._embed_src(src), src_key_padding_mask=src_pad)

        n = src.size(0)
        ys = torch.full((n, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(n, dtype=torch.bool, device=device)
        for _ in range(max_len - 1):
            out = self.transformer.decoder(
                self._embed_tgt(ys), memory,
                tgt_mask=self._causal_mask(ys.size(1), device),
                tgt_key_padding_mask=(ys == self.pad_id),
                memory_key_padding_mask=src_pad,
            )
            nxt = self.proj(out[:, -1]).argmax(dim=-1)            # [N]
            nxt = nxt.masked_fill(finished, self.pad_id)
            ys = torch.cat([ys, nxt.unsqueeze(1)], dim=1)
            finished = finished | (nxt == eos_id)
            if bool(finished.all()):
                break
        return ys


def load_model(checkpoint: str, device: torch.device):
    """Rebuild the model + vocabs from a checkpoint saved by train_transformer.py."""
    ckpt = torch.load(checkpoint, map_location=device)
    src_vocab = Vocab(ckpt["src_itos"])
    tgt_vocab = Vocab(ckpt["tgt_itos"])
    model = SmallTransformerSeq2Seq(
        len(src_vocab), len(tgt_vocab), pad_id=PAD_ID, **ckpt["model_config"]
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, src_vocab, tgt_vocab, ckpt
