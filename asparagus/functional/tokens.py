import torch
from einops import rearrange


def spatial_to_tokens(x: torch.Tensor) -> torch.Tensor:
    """(B, C, W, H, D) -> (B, H*W*D, C)  [h-major token order]"""
    return rearrange(x, "b c w h d -> b (h w d) c")


def tokens_to_spatial(x: torch.Tensor, *, W: int, H: int, D: int) -> torch.Tensor:
    """(B, N, C) -> (B, C, W, H, D)  [h-major token order]"""
    return rearrange(x, "b (h w d) c -> b c w h d", h=H, w=W, d=D)
