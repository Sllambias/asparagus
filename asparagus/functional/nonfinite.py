import torch
from typing import Any, List


def nonfinite_cases(images: torch.Tensor) -> torch.Tensor:
    """True for each case of a (B, C, ...) batch that has a NaN or Inf value."""
    # One pass over the batch: a case's min or max is NaN or Inf exactly when one of its values is
    low, high = torch.aminmax(images.flatten(1), dim=1)
    return ~(torch.isfinite(low) & torch.isfinite(high))


def select_cases(batch: Any, indices: List[int]) -> Any:
    """The cases at indices of every tensor and list in a collated batch."""
    if isinstance(batch, dict):
        return {key: select_cases(value, indices) for key, value in batch.items()}
    if isinstance(batch, torch.Tensor):
        return batch[indices]
    if isinstance(batch, list):
        return [batch[index] for index in indices]
    return batch
