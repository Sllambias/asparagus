import torch
import torch.nn as nn
from asparagus.modules.lightning_modules.probe_module import ProbeModule
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import transforms
from typing import List, Optional


class LinearProbeModule(ProbeModule):
    """DINOv2-style linear probing: one linear head per learning rate on pooled features."""

    metric_task = "multiclass"

    def __init__(
        self,
        model: nn.Module,
        learning_rates: List[float],
        num_classes: int,
        loss_weight: list = None,
        train_transforms: Optional[transforms.Compose] = None,
        val_transforms: Optional[transforms.Compose] = None,
        test_output_path: str = None,
        weights: dict = None,
        pretrained_target_size=None,
        target_size=None,
        optimizer_momentum: float = 0.9,
        optimizer_weight_decay: float = 0,
    ):
        super().__init__(
            model=model,
            learning_rates=learning_rates,
            num_classes=num_classes,
            train_transforms=train_transforms,
            val_transforms=val_transforms,
            test_output_path=test_output_path,
            weights=weights,
            pretrained_target_size=pretrained_target_size,
            target_size=target_size,
        )

        self.loss_fn = nn.CrossEntropyLoss(weight=torch.Tensor(loss_weight) if loss_weight else None)
        self.optimizer_momentum = optimizer_momentum
        self.optimizer_weight_decay = optimizer_weight_decay

    def head_input_dim(self) -> int:
        return self.model.feature_dim

    def make_head(self, feature_dim: int, num_classes: int) -> nn.Module:
        head = nn.Linear(feature_dim, num_classes)
        nn.init.normal_(head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(head.bias)
        return head

    def compute_loss(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.loss_fn(logits, y)

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Fused features averaged over space: (B, feature_dim)."""
        with torch.no_grad():
            features = self.model.encode(x)
            if isinstance(features, list):
                features = features[-1]
            return features.flatten(2).mean(-1)

    def configure_optimizers(self):
        param_groups = [
            {"params": head.parameters(), "lr": lr, "name": head_name}
            for lr, (head_name, head) in zip(self.learning_rates, self.heads.items())
        ]
        optimizer = SGD(param_groups, momentum=self.optimizer_momentum, weight_decay=self.optimizer_weight_decay)
        scheduler = CosineAnnealingLR(optimizer, T_max=self.trainer.estimated_stepping_batches)
        return [optimizer], [{"scheduler": scheduler, "interval": "step", "frequency": 1}]
