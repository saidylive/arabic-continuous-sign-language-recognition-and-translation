"""BiLSTM encoder with a CTC head for pose-sequence -> gloss recognition.

Pose pipeline contract:
    Linear(F -> proj_dim) -> 2x BiLSTM -> Dropout -> Linear(-> vocab_size) -> CTC
    Input  : [B, T, F]   (F = pose features per frame)
    Output : [T, B, C]   (log-probabilities for nn.CTCLoss)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class BiLSTMCTC(nn.Module):
    """Linear projection -> BiLSTM -> dropout -> linear classifier.

    Forward returns log-probabilities shaped [T, B, C] as required by nn.CTCLoss.
    """

    def __init__(
        self,
        input_dim: int,
        vocab_size: int,
        proj_dim: int = 256,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            input_size=proj_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(out_dim, vocab_size)

    def forward(self, x: torch.Tensor, input_lengths: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            x: [B, T, F] padded keypoint features.
            input_lengths: [B] true lengths (for packing). Optional.
        Returns:
            log_probs: [T, B, C]
        """
        h = self.input_proj(x)

        if input_lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                h, input_lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.lstm(packed)
            h, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True, total_length=x.shape[1])
        else:
            h, _ = self.lstm(h)

        h = self.dropout(h)
        logits = self.classifier(h)               # [B, T, C]
        log_probs = logits.log_softmax(dim=-1)
        return log_probs.transpose(0, 1).contiguous()  # [T, B, C]
