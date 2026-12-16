import functools
import logging
import torch
from typing import Any, Dict, Optional


def has_nonfinite(image: torch.Tensor) -> bool:
    """True if the image has NaN or Inf, or values so large that their float32 sum overflows."""
    return not torch.isfinite(image.sum(dtype=torch.float32))


def handle_nonfinite(data_dict: Dict[str, Any], action: Optional[str]) -> Optional[Dict[str, Any]]:
    """The sample, or None for "skip" if its image has NaN or Inf."""
    if action not in (None, "raise", "skip"):
        raise ValueError(f"nonfinite_action must be None, 'raise' or 'skip', got {action!r}")
    if action is None or not has_nonfinite(data_dict["image"]):
        return data_dict
    file = data_dict["file_path"]
    if action == "raise":
        raise ValueError(f"{file} has NaN or Inf in its image. Set data.nonfinite_action to 'skip' to train anyway.")
    warn_skipped_file(file)
    return None


@functools.cache
def warn_skipped_file(file: str) -> None:
    """Warns once per file in each DataLoader worker."""
    logging.warning(f"Skipping {file}: its image has NaN or Inf")
