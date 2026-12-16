"""
Training stability and monitoring metrics for SSL pretraining.
"""

import torch
import torch.nn as nn
from typing import Dict, Optional


def compute_on_backward(model: nn.Module, grad_clip_val: Optional[float] = None) -> Dict[str, float]:
    """Metrics computed after backward pass."""
    return compute_gradient_metrics(model, grad_clip_val)


def compute_nan_inf_metrics(
    loss: Optional[torch.Tensor] = None,
    pred: Optional[torch.Tensor] = None,
    activations: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """
    Numerical stability monitoring for gradient explosion/vanishing.
    Any non-zero value indicates training instability requiring immediate attention.
    """
    metrics = {}
    checks: list[tuple[str, torch.Tensor]] = []

    if loss is not None:
        checks.append(("nan_loss", torch.isnan(loss).any()))
        checks.append(("inf_loss", torch.isinf(loss).any()))

    if pred is not None:
        checks.append(("nan_predictions", torch.isnan(pred).any()))
        checks.append(("inf_predictions", torch.isinf(pred).any()))

    if activations is not None:
        checks.append(("nan_activations", torch.isnan(activations).any()))
        checks.append(("inf_activations", torch.isinf(activations).any()))

    if checks:
        # Transfer all boolean flags to host in a single sync instead of one per flag
        flags = torch.stack([flag for _, flag in checks]).tolist()
        for (name, _), flag in zip(checks, flags):
            metrics[name] = 1.0 if flag else 0.0

    return metrics


def compute_gradient_metrics(model: nn.Module, grad_clip_value: Optional[float] = None) -> Dict[str, float]:
    """
    Gradient flow diagnostics: norm, clipping frequency, and layer-wise statistics.
    High clipping frequency (>0.5) suggests learning rate or architecture issues.
    """
    grads = [p.grad.detach() for p in model.parameters() if p.grad is not None]
    num_parameters = len(grads)

    total_norm = torch.nn.utils.get_total_norm(grads, 2.0).item()
    gradient_clipped = grad_clip_value is not None and total_norm > grad_clip_value

    return {
        "gradient_norm": total_norm,
        "gradient_clipping_events": 1.0 if gradient_clipped else 0.0,
        "num_params_with_grad": num_parameters,
    }
