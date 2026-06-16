"""Conformer-style CTC encoder for pose sequences (stronger baseline option).

Same forward contract as BiLSTMCTC for the pose pipeline:
    Input  : [B, T, F]   (F = pose features per frame)
    Output : [T, B, C]   (log-probabilities for nn.CTCLoss)
It can be dropped into the training loop in place of BiLSTMCTC. It is NOT tuned.

TODO: replace the encoder block with a full Conformer (relative attention, macaron
FFN, conv module) once the BiLSTM baseline is validated.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ConvModule(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 15, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.pointwise1 = nn.Conv1d(dim, 2 * dim, 1)
        self.depthwise = nn.Conv1d(
            dim, dim, kernel_size, padding=kernel_size // 2, groups=dim
        )
        self.bn = nn.BatchNorm1d(dim)
        self.act = nn.SiLU()
        self.pointwise2 = nn.Conv1d(dim, dim, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, T, D]
        h = self.norm(x).transpose(1, 2)          # [B, D, T]
        h = self.pointwise1(h)
        h = nn.functional.glu(h, dim=1)
        h = self.depthwise(h)
        h = self.act(self.bn(h))
        h = self.pointwise2(h).transpose(1, 2)    # [B, T, D]
        return x + self.dropout(h)


class ConformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, ff_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.ffn1 = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim * ff_mult), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(dim * ff_mult, dim), nn.Dropout(dropout),
        )
        self.attn_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.conv = ConvModule(dim, dropout=dropout)
        self.ffn2 = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, dim * ff_mult), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(dim * ff_mult, dim), nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, key_padding_mask=None) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        a = self.attn_norm(x)
        a, _ = self.attn(a, a, a, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + a
        x = self.conv(x)
        x = x + 0.5 * self.ffn2(x)
        return self.final_norm(x)


class ConformerCTC(nn.Module):
    def __init__(
        self,
        input_dim: int,
        vocab_size: int,
        d_model: int = 256,
        num_layers: int = 4,
        heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList(
            [ConformerBlock(d_model, heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.classifier = nn.Linear(d_model, vocab_size)

    def forward(self, x: torch.Tensor, input_lengths: torch.Tensor | None = None) -> torch.Tensor:
        key_padding_mask = None
        if input_lengths is not None:
            t = x.shape[1]
            ar = torch.arange(t, device=x.device)[None, :]
            key_padding_mask = ar >= input_lengths[:, None].to(x.device)  # True = pad

        h = self.input_proj(x)
        for blk in self.blocks:
            h = blk(h, key_padding_mask=key_padding_mask)
        logits = self.classifier(h)                 # [B, T, C]
        log_probs = logits.log_softmax(dim=-1)
        return log_probs.transpose(0, 1).contiguous()  # [T, B, C]
