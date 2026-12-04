import torch
from typing import Sequence, Tuple


def region_counts(cmat: torch.Tensor, labels: Sequence[int]) -> Tuple[torch.Tensor, ...]:
    """TP, FP, TN, FN of the union of `labels` from a (target, prediction) confusion matrix."""
    in_region = torch.zeros(cmat.shape[0], dtype=torch.bool, device=cmat.device)
    in_region[list(labels)] = True
    tp = cmat[in_region][:, in_region].sum()
    fp = cmat[~in_region][:, in_region].sum()
    fn = cmat[in_region][:, ~in_region].sum()
    tn = cmat[~in_region][:, ~in_region].sum()
    return tp, fp, tn, fn
