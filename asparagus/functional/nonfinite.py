import torch


def has_nonfinite(image: torch.Tensor) -> bool:
    """Whether the image has a NaN or Inf value."""
    # One pass over the image: its min or max is NaN or Inf exactly when one of its values is
    low, high = torch.aminmax(image)
    return not (torch.isfinite(low) and torch.isfinite(high))
