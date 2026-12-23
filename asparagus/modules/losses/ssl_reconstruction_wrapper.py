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

            # Fast zero-sync path for MSE mean (avoids aten::nonzero CUDA-CPU syncs)
            if isinstance(self.loss_fn, nn.MSELoss) and self.loss_fn.reduction == "mean":
                mask_weight = masked
                while mask_weight.ndim < pred.ndim:
                    mask_weight = mask_weight.unsqueeze(-1)

                # Mask inputs before MSE so unmasked Inf/NaN never poisons forward loss or backward gradients,
                # and accumulate in float32 so bf16 summation over large 3D volumes never loses precision.
                masked_pred = torch.where(mask_weight, pred, 0.0)
                masked_target = torch.where(mask_weight, target, 0.0)
                elem_loss = F.mse_loss(masked_pred, masked_target, reduction="none")
                masked_sum = elem_loss.sum(dtype=torch.float32)

                elems_per_mask = elem_loss.numel() // mask_weight.numel()
                denom = (mask_weight.sum(dtype=torch.float32) * elems_per_mask).clamp_min(1.0)
                return (masked_sum / denom).to(dtype=elem_loss.dtype)

            assert masked.any(), "Mask contains no masked voxels"
            return self.loss_fn(pred[masked], target[masked])
        return self.loss_fn(pred, target)
