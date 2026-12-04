import torch
import torch.nn as nn
from typing import List


class ChannelFusion(nn.Module):
    """Concatenates K streams on the channel axis and projects them back to embed_dim channels.

    channel_dim is -1 for (B, N, C) tokens and 1 for (B, C, *spatial) feature maps.
    """

    def __init__(self, embed_dim: int, num_channels: int, channel_dim: int = -1):
        super().__init__()
        self.num_channels = num_channels
        self.channel_dim = channel_dim
        self.proj = nn.Linear(num_channels * embed_dim, embed_dim)

    def forward(self, xs: List[torch.Tensor]) -> torch.Tensor:
        assert len(xs) == self.num_channels, f"Expected {self.num_channels} streams, got {len(xs)}"
        x = torch.cat(xs, dim=self.channel_dim)
        x = self.proj(x.movedim(self.channel_dim, -1))
        return x.movedim(-1, self.channel_dim)


class ConcatFusion(nn.Module):
    """Parameter-free fusion: (B, K, C, *spatial) -> (B, K*C, *spatial)."""

    def __init__(self, embed_dim: int, num_channels: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_channels = num_channels

    @property
    def fused_dim(self) -> int:
        return self.num_channels * self.embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[1] == self.num_channels, f"Expected {self.num_channels} modalities, got {x.shape[1]}"
        assert x.shape[2] == self.embed_dim, f"Expected {self.embed_dim} features, got {x.shape[2]}"
        return x.reshape(x.shape[0], self.fused_dim, *x.shape[3:])
