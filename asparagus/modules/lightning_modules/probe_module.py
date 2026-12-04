import logging
import os
import torch
import torch.nn as nn
from asparagus.functional.metrics.utils import format_multilabel_metrics
from asparagus.modules.lightning_modules.base_module import BaseModule
from gardening_tools.functional.paths.write import save_json
from torchmetrics import MetricCollection
from torchmetrics.classification import AUROC, AveragePrecision, F1Score
from torchvision import transforms
from typing import List, Optional


class ProbeModule(BaseModule):
    """Trains one head per learning rate on a frozen backbone and tests the best on val AUROC."""

    metric_task = "multiclass"

    def __init__(
        self,
        model: nn.Module,
        learning_rates: List[float],
        num_classes: int,
        train_transforms: Optional[transforms.Compose] = None,
        val_transforms: Optional[transforms.Compose] = None,
        test_output_path: str = None,
        weights: dict = None,
        pretrained_target_size=None,
        target_size=None,
    ):
        # Heads are keyed by learning rate, so a repeated rate would replace a head
        if len(set(learning_rates)) != len(learning_rates):
            raise ValueError(f"learning_rates must be unique, got {learning_rates}")
        # Otherwise the 1-channel pretrained stem silently fails to load
        if getattr(model, "fusion_mode", None) != "concat":
            raise ValueError(
                f"{type(model).__name__} was built with fusion_mode={getattr(model, 'fusion_mode', None)!r}, "
                "but probing requires 'concat'."
            )

        super().__init__(
            model=model,
            weights=weights,
            train_transforms=train_transforms,
            val_transforms=val_transforms,
            repeat_stem_weights=False,
            load_decoder=False,
            pretrained_target_size=pretrained_target_size,
            target_size=target_size,
        )

        self.learning_rates = learning_rates
        self.num_classes = num_classes
        self.test_output_path = test_output_path

        for param in self.model.parameters():
            param.requires_grad = False
        self.train(self.training)

        self.train_metrics = self.configure_metrics("train")
        self.val_metrics = self.configure_metrics("val")
        self.test_metrics = self.configure_test_metrics()

        self.heads = None
        self.best_head_lr = None
        self.ignore_index_in_metrics = -1

    def configure_model(self):
        """Build the heads here rather than in __init__, so subclass attributes are already set."""
        if self.heads is not None:
            return
        feature_dim = self.head_input_dim()
        self.heads = nn.ModuleDict(
            {self.lr_to_head_name(lr): self.make_head(feature_dim, self.num_classes) for lr in self.learning_rates}
        )

    def make_head(self, feature_dim: int, num_classes: int) -> nn.Module:
        raise NotImplementedError

    def head_input_dim(self) -> int:
        raise NotImplementedError

    def get_features(self, x: torch.Tensor):
        """Frozen backbone features, computed without gradients."""
        raise NotImplementedError

    def compute_loss(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def metric_target(self, y: torch.Tensor) -> torch.Tensor:
        """Labels in the format the metrics expect. Overridden for multilabel metrics."""
        return y

    @staticmethod
    def lr_to_head_name(lr: float) -> str:
        """A ModuleDict key for the head of a learning rate, e.g. 1.5e-3 -> "lr_0_0015" and 5e-5 -> "lr_5em05"."""
        return f"lr_{float(lr)!r}".replace(".", "_").replace("+", "").replace("-", "m")

    def on_save_checkpoint(self, checkpoint):
        checkpoint["best_head_lr"] = self.best_head_lr

    def on_load_checkpoint(self, checkpoint):
        # A run resumed after its last validation is tested with this head. Older checkpoints don't store it.
        self.best_head_lr = checkpoint.get("best_head_lr")

    def train(self, mode=True):
        # Override to keep the backbone frozen, even if the user calls model.train(). The heads are still trainable.
        super().train(mode)
        self.model.eval()
        return self

    def on_before_batch_transfer(self, batch, dataloader_idx):
        batch["CLSREG_label"] = batch["CLSREG_label"].view(-1).long()
        return batch

    def training_step(self, batch, batch_idx):
        x, y = batch["image"], batch["CLSREG_label"]
        features = self.get_features(x)
        total_loss = 0.0
        for head_name, head in self.heads.items():
            logits = head(features)
            loss = self.compute_loss(logits, y)
            total_loss = total_loss + loss
            self.log(
                f"train/{head_name}/loss",
                loss,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
                batch_size=self.trainer.datamodule.batch_size,
            )
            self.train_metrics[head_name].update(logits.detach().float(), self.metric_target(y.detach()))
        return total_loss

    @torch.no_grad()
    def on_train_epoch_end(self):
        for lr in self.learning_rates:
            head_name = self.lr_to_head_name(lr)
            metrics = self.train_metrics[head_name].compute()
            self.log_dict(format_multilabel_metrics(metrics, ignore_index=self.ignore_index_in_metrics), sync_dist=True)
            self.train_metrics[head_name].reset()

    def validation_step(self, batch, batch_idx):
        x, y = batch["image"], batch["CLSREG_label"]
        features = self.get_features(x)
        for head_name, head in self.heads.items():
            logits = head(features)
            loss = self.compute_loss(logits, y)
            self.log(
                f"val/{head_name}/loss",
                loss,
                on_step=False,
                on_epoch=True,
                sync_dist=True,
                batch_size=self.trainer.datamodule.batch_size,
            )
            self.val_metrics[head_name].update(logits.float(), self.metric_target(y))

    def on_validation_epoch_end(self):
        current_aurocs = {}
        for lr in self.learning_rates:
            head_name = self.lr_to_head_name(lr)
            metrics = self.val_metrics[head_name].compute()
            self.log_dict(format_multilabel_metrics(metrics, ignore_index=self.ignore_index_in_metrics), sync_dist=True)
            current_aurocs[lr] = metrics[f"val/{head_name}/auroc_macro"].item()
            self.val_metrics[head_name].reset()

        best_lr, best_auroc = max(current_aurocs.items(), key=lambda x: x[1])
        self.best_head_lr = best_lr
        self.log("val/best_head_auroc", best_auroc, sync_dist=True)
        logging.info(f"Best head: lr={self.best_head_lr} with val auroc={best_auroc:.4f}")

    def monitor_metric(self) -> str:
        return f"val/{self.lr_to_head_name(self.learning_rates[0])}/auroc_macro"

    def metric_collection(self, prefix="", test=False):
        count_arg = "num_labels" if self.metric_task == "multilabel" else "num_classes"
        kwargs = {"task": self.metric_task, "average": "macro", count_arg: self.num_classes}
        return MetricCollection(
            {
                f"{prefix}{name.upper() if test else name}_macro": metric(**kwargs)
                for name, metric in (("auroc", AUROC), ("auprc", AveragePrecision), ("f1", F1Score))
            }
        )

    def configure_test_metrics(self):
        return self.metric_collection(test=True)

    def configure_metrics(self, prefix: str):
        return nn.ModuleDict(
            {
                self.lr_to_head_name(lr): self.metric_collection(f"{prefix}/{self.lr_to_head_name(lr)}/")
                for lr in self.learning_rates
            }
        )

    def on_test_epoch_start(self):
        logging.info(f"Testing with head: {self.lr_to_head_name(self.best_head_lr)} (lr={self.best_head_lr})")
        self.results = {}
        self.logits = []
        self.labels = []

    def test_step(self, batch, batch_idx):
        features = self.get_features(batch["image"])
        logits = self.heads[self.lr_to_head_name(self.best_head_lr)](features)

        label = batch["CLSREG_label"]
        self.results[batch["file_path"]] = {
            "prediction": logits.argmax(1).item(),
            "label": label.item(),
        }
        self.logits.append(logits.squeeze(0))
        self.labels.append(label)

    def on_test_epoch_end(self):
        logits_tensor = torch.stack(self.logits).float()
        labels_tensor = torch.stack(self.labels).view(-1)
        avg_results = self.test_metrics(logits_tensor, self.metric_target(labels_tensor))
        avg_results = {key: value.cpu().numpy().tolist() for key, value in avg_results.items()}
        self.results["metrics"] = avg_results
        self.results["best_head"] = self.lr_to_head_name(self.best_head_lr)
        self.results["best_head_lr"] = self.best_head_lr
        os.makedirs(os.path.split(self.test_output_path)[0], exist_ok=True)
        save_json(self.results, self.test_output_path)
        logging.info(f"Test using best head: {self.lr_to_head_name(self.best_head_lr)} (lr={self.best_head_lr})")
        logging.info(f"Aggregated test results for {len(self.results)} files: {avg_results}")
