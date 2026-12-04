import lightning as pl
import os
from asparagus.functional.hydra import fast_instantiate
from asparagus.modules.dataclasses import DataFiles, PathingConfig
from asparagus.pipeline.auto_configuration.checkpoint import resolve_checkpoint
from asparagus.pipeline.auto_configuration.experiment_setup import prepare_standard_experiment
from asparagus.pipeline.auto_configuration.run_setup import build_loggers, build_monitoring_callbacks, build_trainer
from dataclasses import dataclass
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from torch import nn
from typing import Callable, Optional


@dataclass
class ProbeContext:
    """What the linear and attentive probe entry points share."""

    cfg: DictConfig
    file_store: DataFiles
    path_store: PathingConfig
    loggers: list
    data_module: pl.LightningDataModule
    model: nn.Module
    weights: Optional[dict]
    gpu_train_transforms: Optional[Callable]
    progress_callbacks: list


def prepare_probe_context(cfg: DictConfig) -> ProbeContext:
    """Set up logging, transforms, data and the backbone."""
    print(f"{OmegaConf.to_yaml(cfg)}\n Version: {cfg.run_id}\n Run dir: {HydraConfig.get().run.dir}\n")
    logging_safe_cfg = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
    file_store, path_store, version_store = prepare_standard_experiment(cfg)
    pl.seed_everything(seed=cfg.training.seed, workers=True)

    loggers = build_loggers(
        cfg,
        path_store,
        version_store,
        wandb_config=logging_safe_cfg,
        wandb_entity=cfg.logger.get("wandb_entity", None),
    )

    cpu_tr_transforms = fast_instantiate(cfg.transforms._cpu_tr_transforms, target_size=cfg.training.target_size)
    cpu_val_transforms = fast_instantiate(cfg.transforms._cpu_val_transforms, target_size=cfg.training.target_size)
    gpu_tr_transforms = (
        fast_instantiate(cfg.transforms._gpu_tr_transforms, ndim=len(cfg.training.target_size))
        if cfg.transforms._gpu_tr_transforms is not None
        else None
    )

    data_module = fast_instantiate(
        cfg.lightning._data_module,
        train_split=file_store.splits["train"],
        val_split=file_store.splits["val"],
        train_transforms=cpu_tr_transforms,
        val_transforms=cpu_val_transforms,
        test_samples=file_store.test,
        test_transforms=cpu_val_transforms,
        use_random_datasampler=False,
    )
    model = fast_instantiate(
        cfg.model._cls_net,
        input_channels=file_store.dataset_json["metadata"]["n_modalities"],
        output_channels=file_store.dataset_json["metadata"]["n_classes"],
    )
    weights = resolve_checkpoint(cfg)
    if weights is None:
        print("No checkpoint provided - probing a randomly initialised backbone.")

    return ProbeContext(
        cfg=cfg,
        file_store=file_store,
        path_store=path_store,
        loggers=loggers,
        data_module=data_module,
        model=model,
        weights=weights,
        gpu_train_transforms=gpu_tr_transforms,
        progress_callbacks=build_monitoring_callbacks(cfg),
    )


def probe_module_kwargs(context: ProbeContext, protocol: str) -> dict:
    """Arguments both probe modules take."""
    cfg = context.cfg
    return dict(
        model=context.model,
        num_classes=context.file_store.dataset_json["metadata"]["n_classes"],
        train_transforms=context.gpu_train_transforms,
        val_transforms=None,
        test_output_path=os.path.join(
            context.path_store.run_dir,
            "predictions",
            f"{cfg.test_task}__{cfg.data.test_split}__{protocol}_probe.json",
        ),
        weights=context.weights,
        pretrained_target_size=cfg.training.get("pretrained_target_size", None),
        target_size=cfg.training.target_size,
    )


def build_probe_trainer(context: ProbeContext, callbacks: list, **kwargs):
    """The trainer both probes use. kwargs adds the arguments only one of them passes."""
    cfg = context.cfg
    return build_trainer(
        cfg,
        context.path_store,
        context.loggers,
        [*context.progress_callbacks, *callbacks],
        limit_train_batches=cfg.training.limit_train_batches,
        limit_val_batches=cfg.training.limit_val_batches,
        num_sanity_val_steps=0,
        use_distributed_sampler=False,
        **kwargs,
    )
