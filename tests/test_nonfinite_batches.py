"""Tests of the NaN/Inf check that BaseModule runs on training batches before they go to the device."""

import logging
import pytest
import torch
import torch.nn as nn
from asparagus.functional.nonfinite import nonfinite_cases, select_cases
from asparagus.modules.data_modules.pretraining import PretrainDataModule
from asparagus.modules.lightning_modules import SelfSupervisedModule
from asparagus.modules.lightning_modules.base_module import BaseModule
from asparagus.modules.networks.unet import unet_tiny
from gardening_tools.modules.transforms.copy_image_to_label import Torch_CopyImageToLabel
from gardening_tools.modules.transforms.normalize import Torch_Normalize
from torchvision import transforms
from types import SimpleNamespace


def make_batch():
    """Four cases: finite (with a huge but finite value), NaN, +Inf and -Inf."""
    image = torch.randn(4, 1, 8, 8, 8)
    image[0, 0, 0, 0, 0] = -3.4e38
    image[1, 0, 1, 1, 1] = float("nan")
    image[2, 0, 2, 2, 2] = float("inf")
    image[3, 0, 3, 3, 3] = float("-inf")
    return {
        "file_path": ["finite.pt", "nan.pt", "inf.pt", "minus_inf.pt"],
        "image": image,
        "transforms_applied": {"Torch_Spatial": torch.tensor([1, 0, 1, 0])},
    }


def make_module(check_nonfinite_every_n_steps, nonfinite_action, global_step=0, training=True):
    module = BaseModule(
        model=nn.Identity(),
        check_nonfinite_every_n_steps=check_nonfinite_every_n_steps,
        nonfinite_action=nonfinite_action,
    )
    module._trainer = SimpleNamespace(training=training, global_step=global_step)
    return module


def test_nonfinite_cases():
    assert nonfinite_cases(make_batch()["image"]).tolist() == [False, True, True, True]
    assert nonfinite_cases(torch.randint(0, 255, (2, 1, 4, 4), dtype=torch.uint8)).tolist() == [False, False]


def test_select_cases():
    batch = select_cases(make_batch(), [0, 2])
    assert batch["file_path"] == ["finite.pt", "inf.pt"]
    assert batch["image"].shape == (2, 1, 8, 8, 8)
    assert batch["transforms_applied"]["Torch_Spatial"].tolist() == [1, 1]


def test_skip_leaves_out_nonfinite_cases():
    batch = make_module(1, "skip").on_before_batch_transfer(make_batch(), 0)
    assert batch["file_path"] == ["finite.pt"]
    assert batch["image"].shape == (1, 1, 8, 8, 8)
    assert torch.isfinite(batch["image"]).all()


def test_zero_keeps_every_case():
    batch = make_module(1, "zero").on_before_batch_transfer(make_batch(), 0)
    assert len(batch["file_path"]) == 4
    assert torch.isfinite(batch["image"]).all()
    assert batch["image"][1, 0, 1, 1, 1] == 0


def test_skip_zeroes_a_batch_with_no_finite_case():
    batch = make_batch()
    batch = select_cases(batch, [1, 2, 3])
    batch = make_module(1, "skip").on_before_batch_transfer(batch, 0)
    assert len(batch["file_path"]) == 3
    assert torch.isfinite(batch["image"]).all()


@pytest.mark.parametrize(
    "check_nonfinite_every_n_steps,global_step,training",
    [(None, 0, True), (2, 1, True), (1, 0, False)],
)
def test_batch_is_left_alone(check_nonfinite_every_n_steps, global_step, training):
    """Off, between checked steps, and outside training."""
    module = make_module(check_nonfinite_every_n_steps, "skip", global_step=global_step, training=training)
    batch = module.on_before_batch_transfer(make_batch(), 0)
    assert len(batch["file_path"]) == 4
    assert not torch.isfinite(batch["image"]).all()


def test_unknown_action_is_rejected():
    with pytest.raises(ValueError, match="nonfinite_action"):
        BaseModule(model=nn.Identity(), nonfinite_action="drop")


@pytest.fixture
def overflowing_pretrain_files(tmp_path):
    """One normal volume and one whose -3.4e38 voxels make the z-normalisation NaN."""
    normal = torch.randn(1, 32, 32, 32)
    overflowing = torch.randn(1, 32, 32, 32)
    overflowing[:, :8, :8, :8] = -3.4e38
    files = []
    for name, volume in (("normal", normal), ("overflowing", overflowing)):
        path = tmp_path / f"{name}.pt"
        torch.save(volume, path)
        files.append(str(path))
    return {"train": files, "val": [files[0]]}


@pytest.mark.parametrize(
    "nonfinite_action,message",
    [("skip", "Skipping 1 cases with NaN or Inf"), ("zero", "Setting NaN and Inf to 0 in 1 cases")],
)
def test_pretraining_handles_overflowing_volume(overflowing_pretrain_files, make_trainer, caplog, nonfinite_action, message):
    data_module = PretrainDataModule(
        batch_size=2,
        num_workers=1,
        train_split=overflowing_pretrain_files["train"],
        val_split=overflowing_pretrain_files["val"],
        train_transforms=transforms.Compose([Torch_Normalize(normalize=True)]),
        val_transforms=None,
        sample_with_replacement=False,
    )
    copy_transform = transforms.Compose([Torch_CopyImageToLabel(copy=True)])
    module = SelfSupervisedModule(
        model=unet_tiny(input_channels=1, output_channels=1, dimensions="3D"),
        warmup_epochs=0,
        train_transforms=copy_transform,
        val_transforms=copy_transform,
        log_every_n_steps=1,
        check_nonfinite_every_n_steps=1,
        nonfinite_action=nonfinite_action,
    )
    trainer = make_trainer(limit_train_batches=2, limit_val_batches=1, log_every_n_steps=1)
    with caplog.at_level(logging.WARNING):
        trainer.fit(module, datamodule=data_module)
    assert message in caplog.text and "overflowing.pt" in caplog.text
    assert torch.isfinite(trainer.callback_metrics["train/loss"])
