"""Build a CTC model from a config block, dispatching on `model.name`.

Lets checkpoints carry their architecture (bilstm_ctc / conformer_ctc) so evaluate.py,
inference.py and the real-time stream can rebuild whichever model was trained, without
hard-coding BiLSTM.
"""
from __future__ import annotations

from typing import Dict

import torch.nn as nn

from src.models.bilstm_ctc import BiLSTMCTC
from src.models.conformer_ctc import ConformerCTC


def build_model(model_cfg: Dict, input_dim: int, vocab_size: int) -> nn.Module:
    name = (model_cfg or {}).get("name", "bilstm_ctc")
    if name == "bilstm_ctc":
        return BiLSTMCTC(
            input_dim=input_dim,
            vocab_size=vocab_size,
            proj_dim=model_cfg.get("proj_dim", 256),
            hidden_dim=model_cfg.get("hidden_dim", 256),
            num_layers=model_cfg.get("num_layers", 2),
            dropout=model_cfg.get("dropout", 0.3),
            bidirectional=model_cfg.get("bidirectional", True),
        )
    if name == "conformer_ctc":
        return ConformerCTC(
            input_dim=input_dim,
            vocab_size=vocab_size,
            d_model=model_cfg.get("d_model", 256),
            num_layers=model_cfg.get("num_layers", 4),
            heads=model_cfg.get("heads", 4),
            dropout=model_cfg.get("dropout", 0.1),
        )
    raise ValueError(f"Unknown model.name '{name}' (expected bilstm_ctc or conformer_ctc).")
