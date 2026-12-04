import torch
import torch.nn as nn
import torch.nn.functional as F
from asparagus.functional.lr_scheduling import bounded_warmup_cosine_decay_schedule
from asparagus.functional.param_groups import build_no_weight_decay_param_groups
from asparagus.modules.lightning_modules.probe_module import ProbeModule
from asparagus.modules.networks.components.mil import AttentiveProbeHead
from collections import Counter
from torch.optim import AdamW
from torchvision import transforms
from typing import Iterable, List, Optional


def balanced_pos_weight(labels: Iterable[int], num_classes: int) -> List[float]:
    """Per-class n_negative / n_positive, as in NeuroVFM."""
    counts = Counter(int(label) for label in labels)
    total = sum(counts.values())
    if total == 0:
        raise ValueError("no training labels to compute class weights from")

    absent = [c for c in range(num_classes) if not counts.get(c)]
    if absent:
        raise ValueError(f"class(es) {absent} of n_classes={num_classes} have no example in the training split")

    return [(total - counts[c]) / counts[c] for c in range(num_classes)]


def head_state_dict(checkpoint_path: str) -> dict:
    """The head weights of a Lightning checkpoint, keyed for `heads.load_state_dict`."""
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
    return {key[len("heads.") :]: value for key, value in state.items() if key.startswith("heads.")}


class AttentiveProbeModule(ProbeModule):
    """NeuroVFM-style attentive probing: one MIL pooler over the tokens of every modality."""

    metric_task = "multilabel"

    def __init__(
        self,
        model: nn.Module,
        learning_rate: float,
        num_classes: int,
        loss_weight: list = None,
        train_transforms: Optional[transforms.Compose] = None,
        val_transforms: Optional[transforms.Compose] = None,
        test_output_path: str = None,
        weights: dict = None,
        pretrained_target_size=None,
        target_size=None,
        *,
        pooler_kwargs: dict,
        optimizer_kwargs: dict,
        layers: Optional[List[int]] = None,
    ):
        if layers is not None and not hasattr(model, "encoder_eva"):
            raise ValueError(f"layers={layers} reads intermediate transformer blocks; {type(model).__name__} has none")
        optimizer_keys = {"betas", "eps", "weight_decay", "warmup_fraction", "start_lr", "final_lr", "num_cycles", "ipe_scale"}
        missing = optimizer_keys - set(optimizer_kwargs)
        unknown = set(optimizer_kwargs) - optimizer_keys
        if missing or unknown:
            raise ValueError(f"invalid optimizer_kwargs: missing {sorted(missing)}, unknown {sorted(unknown)}")

        super().__init__(
            model=model,
            learning_rates=[learning_rate],
            num_classes=num_classes,
            train_transforms=train_transforms,
            val_transforms=val_transforms,
            test_output_path=test_output_path,
            weights=weights,
            pretrained_target_size=pretrained_target_size,
            target_size=target_size,
        )

        self.bce_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(loss_weight, dtype=torch.float) if loss_weight else None)
        self.pooler_kwargs = dict(pooler_kwargs)
        self.optimizer_kwargs = dict(optimizer_kwargs)
        self.layers = list(layers) if layers is not None else None

    def head_input_dim(self) -> int:
        """One modality's width, since modalities are pooled as extra tokens."""
        return self.model.embed_dim

    def make_head(self, feature_dim: int, num_classes: int) -> nn.Module:
        return AttentiveProbeHead(dim=feature_dim, num_classes=num_classes, **self.pooler_kwargs)

    def compute_loss(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Per-class BCE on one-hot targets, as in NeuroVFM."""
        target = F.one_hot(y, num_classes=self.num_classes).to(logits.dtype)
        return self.bce_loss(logits, target)

    def metric_target(self, y: torch.Tensor) -> torch.Tensor:
        return F.one_hot(y, num_classes=self.num_classes).long()

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """The tokens of every modality as one bag: (B, K*T, C)."""
        with torch.no_grad():
            if self.layers is None:
                features = self.model.encode_features(x)
            else:
                features = self.model.encode_features(x, layers=self.layers)
            modality_tokens = features.flatten(3).transpose(2, 3)  # (B, K, T, C)
            return modality_tokens.flatten(1, 2)

    def configure_optimizers(self):
        cf = self.optimizer_kwargs
        param_groups = []
        for lr, (head_name, head) in zip(self.learning_rates, self.heads.items()):
            for group in build_no_weight_decay_param_groups(head.named_parameters(), cf["weight_decay"], set()):
                group["lr"] = lr
                group["name"] = f"{head_name}/{group['name']}"
                param_groups.append(group)

        optimizer = AdamW(param_groups, betas=tuple(cf["betas"]), eps=cf["eps"], amsgrad=False)

        total_steps = self.trainer.estimated_stepping_batches
        (ref_lr,) = self.learning_rates

        scheduler = bounded_warmup_cosine_decay_schedule(
            optimizer,
            warmup_steps=int(cf["warmup_fraction"] * total_steps),
            total_steps=total_steps,
            ref_lr=ref_lr,
            start_lr=cf["start_lr"],
            final_lr=cf["final_lr"],
            num_cycles=cf["num_cycles"],
            ipe_scale=cf["ipe_scale"],
        )
        return [optimizer], [{"scheduler": scheduler, "interval": "step", "frequency": 1}]
