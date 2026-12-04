"""Gated-attention multiple-instance pooling after NeuroVFM, in plain PyTorch."""

import torch
import torch.nn as nn
from torch.nn.init import trunc_normal_
from typing import List


def init_mil_weights(module: nn.Module, std: float) -> None:
    """NeuroVFM's init: truncated normal Linear weights, zero biases, unit LayerNorm."""
    if isinstance(module, nn.Linear):
        trunc_normal_(module.weight, std=std)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


class GatedAttention(nn.Module):
    """Per-instance scores W(tanh(V h) * sigmoid(U h)), one per class."""

    def __init__(self, dim: int, hidden_dim: int, w_out: int):
        super().__init__()
        self.attention_V = nn.Linear(dim, hidden_dim)
        self.gating_V = nn.Linear(dim, hidden_dim)
        self.W = nn.Linear(hidden_dim, w_out)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        scored = torch.tanh(self.attention_V(h)) * torch.sigmoid(self.gating_V(h))
        return self.W(scored)


class AttentiveProbeHead(nn.Module):
    """NeuroVFM's pooler: per-instance logits averaged with per-class attention weights."""

    def __init__(
        self,
        dim: int,
        num_classes: int,
        hidden_dim: int,
        mlp_hidden_dims: List[int],
        drop_rate: float,
        use_norm: bool,
        use_output_bias_scale: bool,
        init_std: float,
    ):
        super().__init__()
        self.dim = dim

        self.attention = GatedAttention(dim, hidden_dim, num_classes)

        widths = [dim, *mlp_hidden_dims]
        layers: List[nn.Module] = []
        for in_dim, out_dim in zip(widths, widths[1:]):
            layers += [nn.Linear(in_dim, out_dim), nn.GELU()]
        layers.append(nn.Linear(widths[-1], num_classes))
        self.mlp = nn.Sequential(*layers)

        self.norm_attn = nn.LayerNorm(dim, eps=1e-6) if use_norm else nn.Identity()
        self.norm_mlp = nn.LayerNorm(dim, eps=1e-6) if use_norm else nn.Identity()
        self.dropout = nn.Dropout(drop_rate)

        self.use_output_bias_scale = use_output_bias_scale
        if use_output_bias_scale:
            self.output_scale = nn.Parameter(torch.ones(num_classes))
            self.output_bias = nn.Parameter(torch.zeros(num_classes))

        self.apply(lambda m: init_mil_weights(m, init_std))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """(B, T, dim) -> (B, num_classes)."""
        assert tokens.shape[0] > 0 and tokens.shape[1] > 0, f"Attentive pooling got an empty input {tuple(tokens.shape)}"
        alpha = self.attention(self.dropout(self.norm_attn(tokens))).softmax(dim=1)
        instance_logits = self.mlp(self.dropout(self.norm_mlp(tokens)))
        logits = (alpha * instance_logits).sum(dim=1)
        if self.use_output_bias_scale:
            logits = logits * self.output_scale + self.output_bias
        return logits
