import torch
from typing import Callable


def add_residual_to_kept_samples(
    x: torch.Tensor, residual_branch: Callable[[torch.Tensor], torch.Tensor], drop_rate: float
) -> torch.Tensor:
    """x plus its residual branch with drop path, computed only for the samples that are kept, as official DINOv2 does in
    drop_add_residual_stochastic_depth. Each batch drops a fixed number of random samples, at least drop_rate of them."""
    batch_size = x.shape[0]
    num_kept = max(int(batch_size * (1 - drop_rate)), 1)
    kept = torch.randperm(batch_size, device=x.device)[:num_kept]
    residual = residual_branch(x[kept])
    # Scaled so the expected residual is the same as without drop path
    return torch.index_add(x, 0, kept, residual.to(x.dtype), alpha=batch_size / num_kept)
