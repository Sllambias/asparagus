"""Run the shared linear-probe protocol."""

import hydra
from asparagus.modules.hydra.plugins.searchpath_plugins import FinetuneSearchpathPlugin
from asparagus.modules.lightning_modules.linear_probe_module import LinearProbeModule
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
from omegaconf import DictConfig

load_dotenv()
register_resolvers()
Plugins.instance().register(FinetuneSearchpathPlugin)


@hydra.main(config_path=get_config_path(), config_name="default_linear_probe", version_base="1.2")
def main(cfg: DictConfig) -> None:
    context = prepare_probe_context(cfg)

    model_module = LinearProbeModule(
        **probe_module_kwargs(context, "linear"),
        learning_rates=list(cfg.training.probing.learning_rates),
        loss_weight=cfg.training.get("loss_weight", None),
    )

    checkpoint = ModelCheckpoint(
        dirpath=context.path_store.ckpt_save_dir,
        save_top_k=0,
        save_last=cfg.training.save_last_checkpoint,
        save_on_train_epoch_end=True,
        enable_version_counter=False,
    )
    trainer = build_probe_trainer(context, [checkpoint], enable_checkpointing=True)
    context.data_module.setup("fit")  # otherwise the validation set is not loaded
    trainer.validate(model=model_module, datamodule=context.data_module)
    trainer.fit(model=model_module, datamodule=context.data_module, ckpt_path="last")
    trainer.test(model=model_module, datamodule=context.data_module)


if __name__ == "__main__":
    main()
