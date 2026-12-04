import hydra
import os
from asparagus.functional.hydra import fast_instantiate
from asparagus.modules.transforms.presets import CPU_seg_test_transforms
from asparagus.paths import get_config_path
from asparagus.pipeline.auto_configuration.checkpoint import load_checkpoint_state_dict
from asparagus.pipeline.auto_configuration.experiment_setup import prepare_inference
from asparagus.pipeline.auto_configuration.run_setup import register_resolvers
from dotenv import load_dotenv
from omegaconf import DictConfig, OmegaConf

load_dotenv()
register_resolvers()


@hydra.main(
    config_path=get_config_path(),
    config_name="default_test",
    version_base="1.2",
)
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg))
    file_store, path_store = prepare_inference(cfg)
    ckpt_cfg = OmegaConf.load(os.path.join(path_store.ckpt_parent_folder, "hydra/config.yaml"))
    output_path = os.path.join(
        path_store.ckpt_parent_folder,
        "predictions",
        cfg.test_task + "__" + cfg.test_split + "__" + cfg.load_checkpoint_name.replace(".ckpt", ".json"),
    )

    data_module = fast_instantiate(
        ckpt_cfg.lightning._data_module,
        batch_size=1,
        train_split=None,
        val_split=None,
        test_samples=file_store.test,
        test_transforms=CPU_seg_test_transforms(patch_size=ckpt_cfg.training.patch_size),
        num_workers=cfg.hardware.num_workers,
    )

    model = fast_instantiate(
        ckpt_cfg.model._seg_net,
        input_channels=file_store.dataset_json["dataset_config"]["n_modalities"],
        output_channels=file_store.dataset_json["dataset_config"]["n_classes"],
    )

    model_module = fast_instantiate(
        ckpt_cfg.lightning._lightning_module,
        model=model,
        weights=load_checkpoint_state_dict(path_store.ckpt_path),
        inference_patch_size=ckpt_cfg.training.patch_size,
        test_output_path=output_path,
        regions=cfg.regions,
        save_label_metrics=cfg.save_label_metrics,
    )

    trainer = fast_instantiate(
        ckpt_cfg.lightning._trainer,
        callbacks=None,
        log_every_n_steps=250,
        logger=None,
        profiler=None,
        default_root_dir=path_store.run_dir,
        enable_progress_bar=True,
    )

    trainer.test(
        model=model_module,
        datamodule=data_module,
    )
    print(f"Test predictions saved to {output_path}")


if __name__ == "__main__":
    main()
