import logging
import numpy as np
import os
import torch
import torch.nn as nn
import torchmetrics.functional
from asparagus.functional.param_groups import clean_param_name
from asparagus.functional.regions import region_counts
from asparagus.functional.reverse_preprocessing import reverse_preprocessing
from asparagus.modules.lightning_modules.base_module import BaseModule
from gardening_tools.functional.metrics import (
    FN,
    FP,
    TP,
    dice,
    f1,
    jaccard,
    precision,
    sensitivity,
    specificity,
    total_pos_gt,
    total_pos_pred,
    volume_similarity,
)
from gardening_tools.functional.paths.write import save_json
from gardening_tools.modules.losses.deep_supervision import DeepSupervisionLoss
from gardening_tools.modules.losses.DiceCE import DiceCE
from gardening_tools.modules.metrics import GeneralizedDiceScore
from lightning.pytorch.utilities import rank_zero_info
from torchmetrics import MetricCollection
from torchmetrics.classification import MulticlassF1Score
from torchvision import transforms
from typing import Optional


class SegmentationModule(BaseModule):
    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 1e-2,
        warmup_epochs: int = 10,
        decoder_warmup_epochs: int = 0,
        cosine_period_ratio: float = 1,
        compile_mode: str = None,
        weights: dict = None,
        deep_supervision: bool = False,
        train_transforms: Optional[transforms.Compose] = None,
        test_transforms: Optional[transforms.Compose] = None,
        val_transforms: Optional[transforms.Compose] = None,
        optimizer: str = "SGD",
        inference_patch_size: list = [],
        inference_batch_size: int = 4,
        test_output_path: str = None,
        log_image_every_n_epochs: int = 50,
        weight_decay: float = 3e-5,
        adamw_eps: float = 1e-8,
        nesterov: bool = True,
        momentum: float = 0.99,
        load_decoder: bool = True,
        repeat_stem_weights: bool = True,
        layer_decay: Optional[float] = None,
        check_nonfinite_every_n_steps: Optional[int] = None,
        nonfinite_action: str = "skip",
        freeze_encoder: bool = False,
        regions: Optional[dict] = None,
        save_label_metrics: bool = True,
    ):
        super().__init__(
            model=model,
            learning_rate=learning_rate,
            warmup_epochs=warmup_epochs,
            decoder_warmup_epochs=decoder_warmup_epochs,
            cosine_period_ratio=cosine_period_ratio,
            compile_mode=compile_mode,
            weights=weights,
            optimizer=optimizer,
            train_transforms=train_transforms,
            val_transforms=val_transforms,
            test_transforms=test_transforms,
            weight_decay=weight_decay,
            adamw_eps=adamw_eps,
            nesterov=nesterov,
            momentum=momentum,
            load_decoder=load_decoder,
            repeat_stem_weights=repeat_stem_weights,
            layer_decay=layer_decay,
            check_nonfinite_every_n_steps=check_nonfinite_every_n_steps,
            nonfinite_action=nonfinite_action,
        )
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            self.freeze_encoder_params(decoder_warmup_epochs)
        self.inference_patch_size = inference_patch_size
        self.inference_batch_size = inference_batch_size
        self.test_output_path = test_output_path
        self.regions = regions
        self.save_label_metrics = save_label_metrics
        self.num_classes = model.num_classes
        self.log_image_every_n_epochs = log_image_every_n_epochs
        self.deep_supervision = deep_supervision

        self.train_metrics = self.configure_metrics("train")
        self.val_metrics = self.configure_metrics("val")

        self.train_loss = DiceCE()
        self.val_loss = DiceCE()

        if self.deep_supervision:
            self.train_loss = DeepSupervisionLoss(loss=self.train_loss, weights=None)

    def freeze_encoder_params(self, decoder_warmup_epochs: int) -> None:
        """Freeze the parameters the model's get_group_role calls "encoder" for the whole run."""
        raw_model = getattr(self.model, "_orig_mod", self.model)
        assert hasattr(raw_model, "get_group_role"), "freeze_encoder needs a model with get_group_role"

        # Dropout and DropPath still apply noise to frozen modules in train mode
        frozen_modules = {
            mod_name
            for mod_name, _ in raw_model.named_modules()
            if mod_name and raw_model.get_group_role(mod_name) == "encoder"
        }
        stochastic = []
        for mod_name, mod in raw_model.named_modules():
            if mod_name not in frozen_modules:
                continue
            rate = getattr(mod, "drop_prob", None)
            if rate is None:
                rate = getattr(mod, "p", None)
            if isinstance(rate, (int, float)) and rate > 0:
                stochastic.append(f"{mod_name} ({type(mod).__name__}, rate={rate})")
        assert not stochastic, f"freeze_encoder=True needs drop rates of 0 in the encoder, got {stochastic}"
        # The sawtooth schedule needs an encoder param group, which a frozen encoder does not have
        assert decoder_warmup_epochs == 0, "freeze_encoder=True requires decoder_warmup_epochs=0"

        n_frozen = 0
        for name, param in raw_model.named_parameters():
            if raw_model.get_group_role(clean_param_name(name)) == "encoder":
                param.requires_grad_(False)
                n_frozen += param.numel()
        n_total = sum(p.numel() for p in raw_model.parameters())
        rank_zero_info(
            f"Froze the encoder: {n_frozen / 1e6:.1f}M of {n_total / 1e6:.1f}M parameters "
            f"({100 * n_frozen / n_total:.1f}%) are frozen for the whole run"
        )

    def configure_metrics(self, prefix: str):
        return MetricCollection(
            {
                f"{prefix}/dice": GeneralizedDiceScore(
                    num_classes=self.num_classes,
                    weight_type="linear",
                    per_class=True,
                    input_format="index",
                ),
                f"{prefix}/F1": MulticlassF1Score(
                    num_classes=self.num_classes,
                    ignore_index=0 if self.num_classes > 1 else None,
                    average=None,
                ),
            },
        )

    def training_step(self, batch, batch_idx):
        x, y = batch["image"], batch["label"]

        pred = self.model(x)
        loss = self.train_loss(pred, y)
        self.log(
            "train/loss",
            loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=self.trainer.datamodule.batch_size,
        )

        if self.deep_supervision:
            # If deep_supervision is enabled output and target will be a list of
            # (downsampled) tensors. We only need the original ground truth and
            # its corresponding prediction which is always the first entry in each list.
            pred = pred[0]
            y = y[0]

        # Only accumulate here, the metrics are computed once per epoch
        self.train_metrics.update(pred, y.squeeze(1))
        self.log_example_images(batch, batch_idx, x, y, pred, log_key="train", task_type="segmentation")

        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch["image"], batch["label"]
        pred = self.model(x)
        loss = self.val_loss(pred, y)
        self.log(
            "val/loss",
            loss,
            on_step=False,
            on_epoch=True,
            sync_dist=True,
            batch_size=self.trainer.datamodule.batch_size,
        )

        self.val_metrics.update(pred, y.squeeze(1))
        self.log_example_images(batch, batch_idx, x, y, pred, log_key="val", task_type="segmentation")

    def on_train_epoch_end(self):
        self.log_and_reset_metrics(self.train_metrics)

    def on_validation_epoch_end(self):
        self.log_and_reset_metrics(self.val_metrics)

    def on_test_epoch_start(self):
        self.test_metrics = [
            dice,
            f1,
            jaccard,
            precision,
            sensitivity,
            specificity,
            TP,
            FP,
            FN,
            total_pos_gt,
            total_pos_pred,
            volume_similarity,
        ]
        self.results = {}
        self.region_results = {}
        return super().on_test_epoch_start()

    def test_step(self, batch, batch_idx):
        x = batch["image"]

        logits = self.model.sliding_window_predict(
            data=x,
            patch_size=self.inference_patch_size,
            overlap=0.5,
            batch_size=self.inference_batch_size,
        )

        src_logits = reverse_preprocessing(logits, batch["properties"])
        src_label = batch["src_label"]
        cmat = torchmetrics.functional.confusion_matrix(
            src_logits, src_label.squeeze(1), task="multiclass", num_classes=src_logits.shape[1]
        )
        self.results[batch["file_path"]] = self.compute_metrics_from_confusion_matrix(cmat)
        if self.regions:
            self.region_results[batch["file_path"]] = self.compute_region_metrics(cmat)

    def on_test_epoch_end(self):
        os.makedirs(os.path.split(self.test_output_path)[0], exist_ok=True)
        if self.save_label_metrics:
            save_json(self.with_mean(self.results), self.test_output_path)
        if self.regions:
            save_json(self.with_mean(self.region_results), self.test_output_path.replace(".json", "__regions.json"))

    @staticmethod
    def with_mean(results):
        avg_results = {}
        first_file = list(results.keys())[0]
        logging.info(f"Test results for {len(results)} files:")
        for label in results[first_file].keys():
            avg_results[label] = {}
            for metric in results[first_file][label].keys():
                avg_results[label][metric] = round(
                    np.nanmean([results[path][label][metric] for path in results]),
                    4,
                )
                logging.info(f"{label} {metric}: {avg_results[label][metric]}")
        results["mean"] = avg_results
        return results

    def predict_step(self, batch, batch_idx):
        x = batch["image"]
        logits = self.model.sliding_window_predict(
            data=x,
            patch_size=self.inference_patch_size,
            overlap=0.5,
            batch_size=self.inference_batch_size,
        )
        src_logits = reverse_preprocessing(logits, batch["properties"])
        return src_logits, batch["properties"]

    def compute_region_metrics(self, cmat):
        metrics = {}
        for name, labels in self.regions.items():
            tp, fp, tn, fn = region_counts(cmat, labels)
            metrics[name] = {metric.__name__: float(metric(tp, fp, tn, fn)) for metric in self.test_metrics}
        return metrics

    def compute_metrics_from_confusion_matrix(self, cmat):
        metrics = {}
        labels = cmat.shape[0]
        for label in range(labels):
            metrics_for_label = {}
            tp = cmat[label, label]
            fp = torch.sum(cmat[:, label]) - tp
            fn = torch.sum(cmat[label, :]) - tp
            tn = torch.sum(cmat) - tp - fp - fn
            for metric in self.test_metrics:
                metrics_for_label[metric.__name__] = float(metric(tp, fp, tn, fn))
            metrics[str(label)] = metrics_for_label
        return metrics
