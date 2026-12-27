"""Tiny decoder-only Transformer language model."""

from __future__ import annotations

import torch
import torch.nn as nn


class TinyTransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 40,
        n_heads: int = 4,
        n_layers: int = 3,
        d_ff: int = 80,
        max_seq_len: int = 160,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff
        self.dropout = dropout

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_ff,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=n_layers,
            enable_nested_tensor=False,
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        self._causal_mask: torch.Tensor | None = None

    def _get_causal_mask(self, length: int, device: torch.device) -> torch.Tensor:
        if (
            self._causal_mask is None
            or self._causal_mask.shape[0] != length
            or self._causal_mask.device != device
        ):
            self._causal_mask = torch.triu(
                torch.ones(length, length, dtype=torch.bool, device=device),
                diagonal=1,
            )
        return self._causal_mask

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.shape[1] > self.max_seq_len:
            input_ids = input_ids[:, -self.max_seq_len :]
        b, t = input_ids.shape
        positions = torch.arange(t, device=input_ids.device)
        x = self.tok_emb(input_ids) * (self.d_model**0.5)
        x = self.drop(x + self.pos_emb(positions))
        mask = self._get_causal_mask(t, input_ids.device)
        x = self.blocks(x, mask=mask)
        x = self.ln_f(x)
        return self.lm_head(x)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
