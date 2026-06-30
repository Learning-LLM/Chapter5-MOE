"""A single pre-norm transformer block with TP and optional sequence parallelism."""

import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .mlp import MLP
from .tp_layers import SequenceParallelLayerNorm


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = SequenceParallelLayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads, dropout=dropout)
        self.norm2 = SequenceParallelLayerNorm(d_model)
        self.mlp = MLP(d_model, d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos=cos, sin=sin, attn_mask=attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x
