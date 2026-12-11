"""Tests of the NaN/Inf check that FileDataset runs on each sample before and after its transforms."""

import lightning as L
import logging
import nibabel as nib
import numpy as np
import pickle
import polars
import pytest
import re
import torch
from asparagus.functional.nonfinite import has_nonfinite
from asparagus.modules.data_modules.pretraining import PretrainDataModule
from asparagus.modules.datasets.PretrainDataset import PretrainDataset
from asparagus.modules.datasets.TrainDataset import ClsRegDataset, SegDataset, TableClsRegDataset
from asparagus.modules.lightning_modules import SelfSupervisedModule
from asparagus.modules.networks.unet import unet_tiny
from gardening_tools.modules.transforms.copy_image_to_label import Torch_CopyImageToLabel
from gardening_tools.modules.transforms.normalize import Torch_Normalize
from torchvision import transforms


def normalize():
    return transforms.Compose([Torch_Normalize(normalize=True)])


@pytest.fixture
def pretrain_files(tmp_path):
    """A normal volume, a NIfTI with NaN and Inf background voxels, and a volume whose -3.4e38 voxels make the
    z-normalisation NaN."""
    normal = tmp_path / "normal.pt"
    torch.save(torch.randn(1, 32, 32, 32) + 5, normal)

    background = np.random.randn(32, 32, 32).astype(np.float32) + 5
    background[:4] = np.nan
    background[4, :4] = np.inf
    background[5, :4] = -np.inf
    nan_background = tmp_path / "nan_background.nii.gz"
    nib.save(nib.Nifti1Image(background, np.eye(4)), nan_background)

    overflowing_volume = torch.randn(1, 32, 32, 32)
    overflowing_volume[:, :8, :8, :8] = -3.4e38
    overflowing = tmp_path / "overflowing.pt"
    torch.save(overflowing_volume, overflowing)
    return [str(normal), str(nan_background), str(overflowing)]


def test_has_nonfinite():
    image = torch.randn(1, 8, 8, 8)
    image[0, 0, 0, 0] = -3.4e38
    assert not has_nonfinite(image)
    for value in (float("nan"), float("inf"), float("-inf")):
        broken = image.clone()
        broken[0, 1, 1, 1] = value
        assert has_nonfinite(broken)
    assert not has_nonfinite(torch.randint(0, 255, (1, 8, 8), dtype=torch.uint8))


def test_no_check_keeps_nonfinite_images(pretrain_files):
    dataset = PretrainDataset(pretrain_files, transforms=normalize())
    assert not torch.isfinite(dataset[1]["image"]).all()
    assert not torch.isfinite(dataset[2]["image"]).all()


def test_skip_loads_the_next_file(pretrain_files, caplog):
    dataset = PretrainDataset(pretrain_files, transforms=normalize(), nonfinite_action="skip")
    with caplog.at_level(logging.WARNING):
        # NaN in the file is caught before the transforms, the overflow after them, and both move on to normal.pt
        assert dataset[1]["file_path"] == pretrain_files[0]
        assert dataset[2]["file_path"] == pretrain_files[0]
    assert f"Skipping {pretrain_files[1]}" in caplog.text
    assert f"Skipping {pretrain_files[2]}" in caplog.text
    assert torch.isfinite(dataset[0]["image"]).all()


def test_skip_takes_the_file_at_the_next_index(pretrain_files, tmp_path):
    files = [str(tmp_path / "missing.pt"), pretrain_files[1], pretrain_files[0], pretrain_files[2]]
    dataset = PretrainDataset(files, transforms=normalize(), nonfinite_action="skip")
    # The missing file and then the NaN file are passed over for the next index
    assert dataset[0]["file_path"] == pretrain_files[0]
    # The overflowing file is the last, so the search wraps around to the start
    assert dataset[3]["file_path"] == pretrain_files[0]


def test_zero_before_the_transforms_keeps_the_scan_usable(pretrain_files):
    dataset = PretrainDataset(pretrain_files, transforms=normalize(), nonfinite_action="zero")
    image = dataset[1]["image"]
    assert torch.isfinite(image).all()
    # The NaN voxels became 0 before the z-normalisation, so the scan keeps its contrast
    assert image.std() > 0.5
    # The overflow only shows after the z-normalisation, where it has made the whole volume NaN
    assert torch.isfinite(dataset[2]["image"]).all()


def test_raise_names_the_file(pretrain_files):
    dataset = PretrainDataset(pretrain_files, transforms=normalize(), nonfinite_action="raise")
    assert torch.isfinite(dataset[0]["image"]).all()
    for index in (1, 2):
        with pytest.raises(ValueError, match=re.escape(f"{pretrain_files[index]} has NaN or Inf")):
            dataset[index]


def test_skip_fails_when_every_file_is_broken(pretrain_files):
    dataset = PretrainDataset(pretrain_files[1:], transforms=normalize(), nonfinite_action="skip")
    with pytest.raises(ValueError, match="Every file"):
        dataset[0]


def test_unknown_action_is_rejected(pretrain_files):
    with pytest.raises(ValueError, match="nonfinite_action"):
        PretrainDataset(pretrain_files, nonfinite_action="drop")


def test_seg_and_clsreg_datasets_skip(tmp_path):
    broken_image = torch.randn(1, 8, 8, 8)
    broken_image[0, 0, 0, 0] = float("nan")
    seg_files, clsreg_files, table_files = [], [], []
    for name, image in (("broken", broken_image), ("normal", torch.randn(1, 8, 8, 8))):
        seg_file = tmp_path / f"seg_{name}.pt"
        torch.save(torch.cat([image, torch.zeros(1, 8, 8, 8)]), seg_file)
        with open(tmp_path / f"seg_{name}.pkl", "wb") as file:
            pickle.dump({"foreground_locations": []}, file)
        seg_files.append(str(seg_file))
        clsreg_file = tmp_path / f"clsreg_{name}.pt"
        torch.save((image, torch.tensor([1.0])), clsreg_file)
        clsreg_files.append(str(clsreg_file))
        table_file = tmp_path / f"table_{name}.pt"
        torch.save(image, table_file)
        table_files.append(str(table_file))
    table = polars.DataFrame({"file_path": table_files, "label": [100.0, 300.0]})

    datasets = [
        SegDataset(seg_files, nonfinite_action="skip"),
        ClsRegDataset(clsreg_files, nonfinite_action="skip"),
        TableClsRegDataset(table_files, table=table, label_cutoff=200.0, nonfinite_action="skip"),
    ]
    for dataset in datasets:
        assert dataset[0]["file_path"] == dataset.files[1]


class RecordBatches(L.Callback):
    def __init__(self):
        self.batches = []

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.batches.append((batch["file_path"], torch.isfinite(batch["image"]).all().item()))


def fit_pretraining(files, make_trainer, nonfinite_action, callbacks):
    data_module = PretrainDataModule(
        batch_size=2,
        num_workers=1,
        train_split=files,
        val_split=files[:1],
        train_transforms=normalize(),
        val_transforms=None,
        sample_with_replacement=False,
        nonfinite_action=nonfinite_action,
    )
    copy_transform = transforms.Compose([Torch_CopyImageToLabel(copy=True)])
    module = SelfSupervisedModule(
        model=unet_tiny(input_channels=1, output_channels=1, dimensions="3D"),
        warmup_epochs=0,
        train_transforms=copy_transform,
        val_transforms=copy_transform,
        log_every_n_steps=1,
    )
    trainer = make_trainer(limit_train_batches=2, limit_val_batches=1, log_every_n_steps=1, callbacks=callbacks)
    trainer.fit(module, datamodule=data_module)
    return trainer


@pytest.mark.parametrize("nonfinite_action", ["skip", "zero"])
def test_pretraining_keeps_full_finite_batches(pretrain_files, make_trainer, nonfinite_action):
    record = RecordBatches()
    trainer = fit_pretraining([pretrain_files[0], pretrain_files[2]], make_trainer, nonfinite_action, [record])

    assert all(len(batch_files) == 2 and finite for batch_files, finite in record.batches)
    used_overflowing_file = any(pretrain_files[2] in batch_files for batch_files, _ in record.batches)
    assert used_overflowing_file == (nonfinite_action == "zero")
    assert torch.isfinite(trainer.callback_metrics["train/loss"])


def test_pretraining_stops_on_raise(pretrain_files, make_trainer):
    with pytest.raises(ValueError, match="overflowing.pt has NaN or Inf"):
        fit_pretraining([pretrain_files[0], pretrain_files[2]], make_trainer, "raise", [])
