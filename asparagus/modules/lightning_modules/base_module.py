import copy
import lightning as L
import logging
import numpy as np
import torch
import torch.nn as nn
import wandb
from abc import abstractmethod
from asparagus.functional.lr_scheduling import (
    cosine_decay_schedule,
    get_optimizer_steps_per_epoch,
    sawtooth_warmup_cosine_decay_schedule,
    simple_warmup_cosine_decay_schedule,
)
from asparagus.functional.metrics.utils import format_multilabel_metrics
from asparagus.functional.nonfinite import nonfinite_cases, select_cases
from asparagus.functional.param_groups import (
    build_encoder_decoder_param_groups,
    build_layerwise_param_groups,
    build_no_weight_decay_param_groups,
)
from asparagus.functional.pos_embed import resize_pos_embed_3d
from asparagus.functional.visualization import (
    get_logger_compatible_image_output_target,
    log_image_output_target_to_mlflow,
    log_image_output_target_to_wandb,
)
from lightning.pytorch.utilities import rank_zero_info
from torch.optim import SGD, AdamW
from torchvision import transforms
from typing import Any, Dict, Optional


class BaseModule(L.LightningModule):
    def __init__(
        self,
        model: nn.Module,
        learning_rate: float = 1e-3,
        warmup_epochs: int = None,
        decoder_warmup_epochs: int = 0,
        cosine_period_ratio: float = 1,
        compile_mode: str = None,
        weights: dict = None,
        load_decoder: bool = True,
        optimizer: str = "SGD",
        train_transforms: Optional[transforms.Compose] = None,
        test_transforms: Optional[transforms.Compose] = None,
        val_transforms: Optional[transforms.Compose] = None,
        weight_decay: float = 3e-5,
        adamw_eps: float = 1e-8,
        nesterov: bool = True,
        momentum: float = 0.99,
        repeat_stem_weights: bool = True,
        pretrained_target_size: Optional[tuple] = None,
        target_size: Optional[tuple] = None,
        layer_decay: Optional[float] = None,
        check_nonfinite_every_n_steps: Optional[int] = None,
        nonfinite_action: str = "skip",
    ):
        super().__init__()
        if nonfinite_action not in ("skip", "zero"):
            raise ValueError(f"nonfinite_action must be 'skip' or 'zero', got {nonfinite_action!r}")
        self.learning_rate = learning_rate
        self.train_transforms = train_transforms
        self.test_transforms = test_transforms
        self.val_transforms = val_transforms
        self.pretrained_target_size = pretrained_target_size
        self.target_size = target_size

        self.loss = None
        self.train_metrics = None
        self.val_metrics = None
        self.warmup_epochs = warmup_epochs
        self.decoder_warmup_epochs = decoder_warmup_epochs
        self.ignore_index_in_metrics = 0
        self.cosine_period_ratio = cosine_period_ratio
        self.optimizer = optimizer
        self.weight_decay = weight_decay
        self.adamw_eps = adamw_eps
        self.nesterov = nesterov
        self.momentum = momentum
        self.repeat_stem_weights = repeat_stem_weights
        self.layer_decay = layer_decay
        self.check_nonfinite_every_n_steps = check_nonfinite_every_n_steps
        self.nonfinite_action = nonfinite_action
        assert 0 < cosine_period_ratio <= 1

        self.save_hyperparameters(ignore=["model", "weights", "train_transforms", "val_transforms", "test_transforms"])
        self.model = model

        if weights is not None:
            self.load_state_dict(weights, load_decoder=load_decoder, strict=False)

        self.model = torch.compile(model, mode=compile_mode) if compile_mode is not None else model

    @abstractmethod
    def training_step(self, batch, batch_idx):
        raise NotImplementedError

    @abstractmethod
    def validation_step(self, batch, batch_idx):
        raise NotImplementedError

    def configure_optimizers(self):
        param_groups = self.build_optimizer_param_groups()

        if self.optimizer == "SGD":
            optimizer = SGD(
                param_groups,
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                momentum=self.momentum,
                nesterov=self.nesterov,
            )
        elif self.optimizer == "AdamW":
            optimizer = AdamW(
                param_groups,
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                amsgrad=False,
                betas=(0.9, 0.98),
                eps=self.adamw_eps,
                fused=True,
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.optimizer}")

        rank_zero_info(f"Using optimizer {optimizer.__class__.__name__} with learning rate {self.learning_rate}")

        optimizer_steps_per_epoch = get_optimizer_steps_per_epoch(self.trainer)

        # Scheduler option 1: Three-phase schedule with separate decoder/joint warmup
        if self.decoder_warmup_epochs > 0:
            scheduler = sawtooth_warmup_cosine_decay_schedule(
                optimizer,
                self.decoder_warmup_epochs,
                self.warmup_epochs,
                optimizer_steps_per_epoch,
                self.cosine_period_ratio,
                self.trainer.max_epochs,  # may be -1, if using max_steps
            )
        # Scheduler option 2: Two-phase schedule with joint warmup
        elif self.warmup_epochs > 0:
            scheduler = simple_warmup_cosine_decay_schedule(
                optimizer,
                self.warmup_epochs,
                optimizer_steps_per_epoch,
                self.cosine_period_ratio,
                self.trainer.max_epochs,  # may be -1, if using max_steps
                self.trainer.max_steps,  # may be -1, if using max_epochs
            )
        # Scheduler option 3: Just cosine annealing
        else:
            scheduler = cosine_decay_schedule(
                optimizer,
                optimizer_steps_per_epoch,
                self.cosine_period_ratio,
                self.trainer.max_epochs,  # may be -1, if using max_steps
                self.trainer.max_steps,  # may be -1, if using max_epochs
            )

        scheduler_config = {
            "scheduler": scheduler,
            "interval": "step",
            "frequency": 1,  # scheduler is updated after each batch
        }

        return [optimizer], [scheduler_config]

    def build_optimizer_param_groups(self):
        raw_model = getattr(self.model, "_orig_mod", self.model)

        # not all layers should have weight decay, eg. pos embed
        no_weight_decay_names = raw_model.no_weight_decay() if hasattr(raw_model, "no_weight_decay") else set()
        get_group_role = raw_model.get_group_role if hasattr(raw_model, "get_group_role") else None

        if self.layer_decay is not None:
            assert hasattr(raw_model, "get_layer_id") and hasattr(raw_model, "get_group_role"), (
                "Model must implement get_layer_id and get_group_role for layerwise LR decay"
            )
            param_groups = build_layerwise_param_groups(
                self.named_parameters(),
                raw_model.get_layer_id,
                raw_model.get_group_role,
                raw_model.num_layers,
                self.learning_rate,
                self.layer_decay,
                self.weight_decay,
                no_weight_decay_names=no_weight_decay_names,
            )
            rank_zero_info(f"Using layerwise LR decay with rate {self.layer_decay} across {raw_model.num_layers} layers")
        # Separate encoder and decoder parameters for different warmup schedules
        elif self.decoder_warmup_epochs > 0:
            param_groups = build_encoder_decoder_param_groups(
                self.named_parameters(),
                self.weight_decay,
                no_weight_decay_names=no_weight_decay_names,
                get_group_role=get_group_role,
            )
        else:
            param_groups = build_no_weight_decay_param_groups(
                self.named_parameters(),
                self.weight_decay,
                no_weight_decay_names=no_weight_decay_names,
            )

        return param_groups

    def load_state_dict(self, state_dict, load_decoder=True, *args, **kwargs):
        assert len(state_dict) > 0

        old_params = copy.deepcopy(self.state_dict())

        rank_zero_info(f"Target num layers: {len(old_params)}, source num layers: {len(state_dict)}")

        target_compiled = "_orig" in next(iter(old_params.keys()))
        source_compiled = "_orig" in next(iter(state_dict.keys()))

        rank_zero_info(f"Target compiled: {target_compiled}, source compiled: {source_compiled}")

        if not target_compiled and source_compiled:
            print("Source state_dict is compiled, but target model is not. Removing _orig suffix from state_dict keys.")
            state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}

        # Repeat stem weights when state_dict num_channels is smaller than new_state_dict num_channels
        if hasattr(self.model, "stem_weight_name") and self.model.stem_weight_name is not None and self.repeat_stem_weights:
            prefix = "model._orig_mod." if "_orig_mod" in list(state_dict.keys())[0] else "model."
            stem_name = f"{prefix}{self.model.stem_weight_name}"
            if stem_name in state_dict:
                pt_input_channels = state_dict[stem_name].shape[1]
                ft_input_channels = old_params[stem_name].shape[1]
                if pt_input_channels < ft_input_channels:
                    assert pt_input_channels == 1, (
                        "Stem weights can only be repeated if the input channels in the state_dict is 1."
                    )
                    rank_zero_info(
                        f"Repeating stem weights from {pt_input_channels} to {ft_input_channels} channels for {stem_name}."
                    )
                    state_dict[stem_name] = state_dict[stem_name].repeat(1, ft_input_channels, 1, 1, 1) / ft_input_channels

        # Interpolate positional embeddings when spatial dimensions differ
        if self.pretrained_target_size is not None and self.target_size is not None:
            for key in list(state_dict.keys()):
                if key not in old_params or old_params[key].shape == state_dict[key].shape:
                    continue
                if key.endswith("pos_embed"):
                    num_prefix_tokens = getattr(self.model.eva, "num_prefix_tokens", 0)
                    patch_embed_size = tuple(self.model.encoder.proj.weight.shape[2:])
                    rank_zero_info(f"Interpolating {key}: {state_dict[key].shape} -> {old_params[key].shape}")
                    state_dict[key] = resize_pos_embed_3d(
                        state_dict[key],
                        old_params[key],
                        num_prefix_tokens=num_prefix_tokens,
                        pretrained_target_size=self.pretrained_target_size,
                        target_size=self.target_size,
                        patch_embed_size=patch_embed_size,
                    )

        # Filter out keys that are not in the old state dict or have different shapes
        def get_key_decision(key, state_dict, old_params, load_decoder):
            # reject all decoder keys regardless of their shape
            if not load_decoder and (key.startswith("model.decoder") or key.startswith("model.head")):
                return "reject_decoder"
            elif key not in old_params:
                return "reject_new"
            elif old_params[key].shape != state_dict[key].shape:
                return "reject_shape"
            # accept all keys that are in the old state dict and have the same shape
            return "accept"

        decisions = {k: get_key_decision(k, state_dict, old_params, load_decoder) for k in state_dict.keys()}

        # Lists used to inform master of our whereabouts
        rejected_keys_new = [k for k, decision in decisions.items() if decision == "reject_new"]
        rejected_keys_shape = [k for k, decision in decisions.items() if decision == "reject_shape"]
        rejected_keys_decoder = [k for k, decision in decisions.items() if decision == "reject_decoder"]

        # Filter state_dict to only include keys that should be loaded
        state_dict = {k: v for k, v in state_dict.items() if decisions[k] == "accept"}

        # Load the state dict
        kwargs["strict"] = False
        super().load_state_dict(state_dict, *args, **kwargs)

        # Check if weights were actually loaded
        new_params = self.state_dict()
        rejected_keys_data = []

        successful = 0
        unsuccessful = 0
        for param_name, p1, p2 in zip(old_params.keys(), old_params.values(), new_params.values()):
            if p1.data.ne(p2.data).sum() > 0:
                successful += 1
            else:
                unsuccessful += 1
                if param_name not in rejected_keys_new and param_name not in rejected_keys_shape:
                    rejected_keys_data.append(param_name)

        rank_zero_info(f"Succesfully transferred weights for {successful}/{successful + unsuccessful} layers")
        rank_zero_info(
            f"Rejected the following keys:\n"
            f"Not in old dict: {rejected_keys_new}.\n"
            f"Wrong shape: {rejected_keys_shape}.\n"
            f"Source keys unchanged: {rejected_keys_data}."
        )
        if not load_decoder:
            rank_zero_info("Decoder weights were not loaded, as requested. If you want to load them, set `load_decoder=True`.")
            rank_zero_info(f"Rejected decoder keys: {rejected_keys_decoder}.")
        else:
            rank_zero_info("Warning! Also loaded the decoder. If you are finetuning, this might not be what you want.")

        assert successful > 0, "No weights were loaded. Check the state_dict and the model architecture."

    def _log_dict_of_images_to_wandb(self, imagedict: dict, log_key: str, task_type: str = ""):
        """
        Log a random image from the imagedict to wandb
        """
        batch_idx = np.random.randint(0, imagedict["input"].shape[0])
        image, output, target = get_logger_compatible_image_output_target(
            image=imagedict["input"][batch_idx],
            output=imagedict["output"][batch_idx],
            target=imagedict["target"][batch_idx],
            task_type=task_type,
        )
        for logger in self.trainer.loggers:
            if "WandbLogger" in logger.__class__.__name__:
                log_image = log_image_output_target_to_wandb
            elif "MLFlowLogger" in logger.__class__.__name__:
                log_image = log_image_output_target_to_mlflow
            else:
                continue
            log_image(
                logger=logger,
                image=image,
                output=output,
                target=target,
                log_key=log_key,
                fig_title=imagedict["file"][batch_idx].split("/Task")[-1],
                step=self.global_step,
                task_type=task_type,
            )

    def log_example_images(self, batch, batch_idx, x, y, pred, log_key, task_type):
        """Log one example of the first batch every log_image_every_n_epochs epochs, when wandb is running."""
        should_log = (
            self.current_epoch > 0
            and batch_idx == 0
            and wandb.run is not None
            and self.current_epoch % self.log_image_every_n_epochs == 0
        )
        if not should_log:
            return
        self._log_dict_of_images_to_wandb(
            {
                "input": x.detach().cpu().to(torch.float32).numpy(),
                "target": y.detach().cpu().to(torch.float32).numpy(),
                "output": pred.detach().cpu().to(torch.float32).numpy(),
                "file": batch["file_path"],
            },
            log_key=log_key,
            task_type=task_type,
        )

    def log_and_reset_metrics(self, metrics):
        """Log a metric collection's results for the epoch, then reset it."""
        metrics_results = metrics.compute()
        formatted_metrics = format_multilabel_metrics(metrics_results, ignore_index=self.ignore_index_in_metrics)
        self.log_dict(formatted_metrics, sync_dist=True)
        metrics.reset()

    def on_before_batch_transfer(self, batch, dataloader_idx):
        # The batch is still on the CPU here, so checking it never waits for the GPU
        should_check = (
            self.trainer.training
            and self.check_nonfinite_every_n_steps is not None
            and self.global_step % self.check_nonfinite_every_n_steps == 0
        )
        if should_check:
            batch = self.handle_nonfinite_cases(batch)
        return super().on_before_batch_transfer(batch, dataloader_idx)

    def handle_nonfinite_cases(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Skip the cases whose image has NaN or Inf, or set those values to 0, as nonfinite_action says."""
        nonfinite = nonfinite_cases(batch["image"])
        if not nonfinite.any():
            return batch
        files = [batch["file_path"][index] for index in nonfinite.nonzero().flatten().tolist()]
        # Skipping every case would leave an empty batch, so such a batch is set to 0 instead
        if self.nonfinite_action == "skip" and not nonfinite.all():
            logging.warning(f"Skipping {len(files)} cases with NaN or Inf in their image: {files}")
            return select_cases(batch, (~nonfinite).nonzero().flatten().tolist())
        logging.warning(f"Setting NaN and Inf to 0 in {len(files)} cases: {files}")
        torch.nan_to_num_(batch["image"], nan=0.0, posinf=0.0, neginf=0.0)
        return batch

    def on_after_batch_transfer(self, batch, dataloader_idx):
        if self.trainer.training and self.train_transforms is not None:
            batch = self.train_transforms(batch)
        if (self.trainer.validating or self.trainer.sanity_checking) and self.val_transforms is not None:
            batch = self.val_transforms(batch)
        if (self.trainer.testing or self.trainer.predicting) and self.test_transforms is not None:
            batch = self.test_transforms(batch)
        return super().on_after_batch_transfer(batch, dataloader_idx)
