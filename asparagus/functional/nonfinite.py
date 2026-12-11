import torch


def has_nonfinite(image: torch.Tensor) -> bool:
    low, high = torch.aminmax(image)
    return not (torch.isfinite(low) and torch.isfinite(high))
