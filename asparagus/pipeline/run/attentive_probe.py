"""Run the shared attentive-probe protocol."""

import hydra
import os
from asparagus.modules.hydra.plugins.searchpath_plugins import FinetuneSearchpathPlugin
from asparagus.modules.lightning_modules.attentive_probe_module import (
    AttentiveProbeModule,
    balanced_pos_weight,
    head_state_dict,
)
from asparagus.paths import get_config_path
from asparagus.pipeline.auto_configuration.probe_setup import (
    build_probe_trainer,
    prepare_probe_context,
    probe_module_kwargs,
)
from asparagus.pipeline.auto_configuration.run_setup import register_resolvers
from dotenv import load_dotenv
from hydra.core.plugins import Plugins
from lightning.pytorch.callbacks import ModelCheckpoint
from omegaconf import DictConfig, OmegaConf

load_dotenv()
register_resolvers()
Plugins.instance().register(FinetuneSearchpathPlugin)


@hydra.main(config_path=get_config_path(), config_name="default_attentive_probe", version_base="1.2")
def main(cfg: DictConfig) -> None:
    context = prepare_probe_context(cfg)
    num_classes = context.file_store.dataset_json["metadata"]["n_classes"]
    rates = list(cfg.training.probing.learning_rates)
    if len(rates) != 1:
        raise ValueError(f"attentive probing expects one learning rate, got {rates}")

    loss_weight = cfg.training.get("loss_weight", None) or balanced_pos_weight(context.data_module.train_labels(), num_classes)
    print(f"pos_weight for the attentive probe's BCE: {loss_weight}")

    model_module = AttentiveProbeModule(
        **probe_module_kwargs(context, "attentive"),
        learning_rate=rates[0],
        loss_weight=loss_weight,
        pooler_kwargs=OmegaConf.to_container(cfg.training.probing.pooler_kwargs, resolve=True),
        optimizer_kwargs=OmegaConf.to_container(cfg.training.probing.optimizer, resolve=True),
        layers=list(layers) if (layers := cfg.training.probing.get("layers", None)) is not None else None,
    )

    checkpoint = ModelCheckpoint(
        dirpath=context.path_store.ckpt_save_dir,
        filename="best-{epoch:02d}",
        monitor=model_module.monitor_metric(),
        mode="max",
        save_top_k=1,
        save_last=cfg.training.save_last_checkpoint,
    )
    trainer = build_probe_trainer(
        context,
        [checkpoint],
        enable_checkpointing=True,
        gradient_clip_val=cfg.training.get("gradient_clip_val", None),
    )
    context.data_module.setup("fit")  # otherwise the validation set is not loaded
    trainer.validate(model=model_module, datamodule=context.data_module)
    trainer.fit(model=model_module, datamodule=context.data_module, ckpt_path="last")

    model_module.heads.load_state_dict(head_state_dict(checkpoint.best_model_path), strict=True)
    print(
        f"Testing the checkpoint that maximised {checkpoint.monitor}: "
        f"{os.path.basename(checkpoint.best_model_path)} ({float(checkpoint.best_model_score):.4f})"
    )
    trainer.test(model=model_module, datamodule=context.data_module)


if __name__ == "__main__":
    main()
