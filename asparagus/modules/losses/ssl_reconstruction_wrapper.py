import torch
import torch.nn.functional as F
from torch import nn
from typing import Optional


class ReconstructionLoss(nn.Module):
    def __init__(self, loss_fn: nn.Module, rec_loss_masked_only: bool = True) -> None:
        super().__init__()
        self.loss_fn = loss_fn
        self.rec_loss_masked_only = rec_loss_masked_only

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.rec_loss_masked_only and mask is not None:
            assert mask.dtype == torch.bool, "Mask must be boolean"
            masked = ~mask

            # Fast zero-sync path for standard elementwise losses (avoids aten::nonzero CUDA-CPU syncs)
            reduction = getattr(self.loss_fn, "reduction", None)
            if reduction in ("mean", "sum") and isinstance(
                self.loss_fn, (nn.MSELoss, nn.L1Loss, nn.SmoothL1Loss)
            ):
                if isinstance(self.loss_fn, nn.MSELoss):
                    elem_loss = F.mse_loss(pred, target, reduction="none")
                elif isinstance(self.loss_fn, nn.L1Loss):
                    elem_loss = F.l1_loss(pred, target, reduction="none")
                else:
                    elem_loss = F.smooth_l1_loss(
                        pred, target, reduction="none", beta=self.loss_fn.beta
                    )

                mask_weight = masked
                while mask_weight.ndim < elem_loss.ndim:
                    mask_weight = mask_weight.unsqueeze(-1)

                # Use torch.where + float32 accumulation so unmasked Inf/NaN never yields 0*Inf=NaN
                # and bf16 summation over tens of millions of voxels never loses precision.
                masked_sum = torch.where(mask_weight, elem_loss, 0.0).sum(dtype=torch.float32)
                if reduction == "sum":
                    return masked_sum.to(dtype=elem_loss.dtype)

                elems_per_mask = elem_loss.numel() // mask_weight.numel()
                denom = (mask_weight.sum(dtype=torch.float32) * elems_per_mask).clamp_min(1.0)
                return (masked_sum / denom).to(dtype=elem_loss.dtype)

            assert masked.any(), "Mask contains no masked voxels"
            return self.loss_fn(pred[masked], target[masked])
        return self.loss_fn(pred, target)
