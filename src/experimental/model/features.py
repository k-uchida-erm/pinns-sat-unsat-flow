"""Experimental model components (non-default).

These utilities support optional architectural tricks:
- Random Fourier Feature embeddings (Tancik et al., 2020)
- Random Weight Factorization (RWF)
- Layer-wise Locally Adaptive Activation (L-LAAF)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ...config import DTYPE, DEVICE


class FourierFeatureEmbedding(nn.Module):
    """Random Fourier Feature Embeddings (Tancik et al., 2020).

    Maps input x to [cos(Bx), sin(Bx)] where B is randomly sampled.
    """

    def __init__(self, input_dim: int, embed_scale: float = 1.0, embed_dim: int = 256):
        super().__init__()
        # B matrix sampled from N(0, embed_scale^2)
        self.register_buffer(
            "B",
            torch.randn(input_dim, embed_dim // 2, dtype=DTYPE, device=DEVICE) * embed_scale,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = torch.matmul(x, self.B)  # (batch, embed_dim // 2)
        return torch.cat([torch.cos(proj), torch.sin(proj)], dim=-1)  # (batch, embed_dim)

    @property
    def output_dim(self) -> int:
        return int(self.B.shape[1] * 2)


class RWFLinear(nn.Module):
    """Linear layer with Random Weight Factorization (RWF).

    W = diag(exp(s)) * V, where s is trainable and V is a base weight matrix.
    """

    def __init__(self, in_features: int, out_features: int, mean: float = 0.5, stddev: float = 0.1):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.V = nn.Parameter(torch.empty(out_features, in_features, dtype=DTYPE, device=DEVICE))
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=DTYPE, device=DEVICE))
        # log-scale vector
        self.s = nn.Parameter(torch.empty(out_features, dtype=DTYPE, device=DEVICE))

        nn.init.xavier_uniform_(self.V)
        nn.init.normal_(self.s, mean=mean, std=stddev)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (batch, in) -> (batch, out)
        W = torch.diag(torch.exp(self.s)) @ self.V
        return x @ W.t() + self.bias


class LLAafTanh(nn.Module):
    """Layer-wise Locally Adaptive Activation (L-LAAF) with tanh."""

    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(1.0, dtype=DTYPE, device=DEVICE))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.a * x)

