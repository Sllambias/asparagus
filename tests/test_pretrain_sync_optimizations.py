"""Unit tests for sync-free PrimusMAE, ReconstructionLoss, and stability metrics optimizations."""

import contextlib
import pytest
import torch
import torch.nn as nn
from asparagus.functional.metrics import stability as stability_metrics
from asparagus.modules.losses.ssl_reconstruction_wrapper import ReconstructionLoss
from asparagus.modules.networks.primus_mae import PrimusMAE

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
DTYPES = [torch.float32, torch.bfloat16]


@contextlib.contextmanager
def assert_no_cuda_sync():
    torch.cuda.synchronize()
    prev = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(prev)
        torch.cuda.synchronize()


def _ref_restore_full_sequence(mask_token, x, keep_indices, num_patches):
    B, num_kept, C = x.shape
    device = x.device
    num_masked = num_patches - num_kept
    mask_tokens = mask_token.to(device=device, dtype=x.dtype).repeat(B, num_masked, 1)
    restored = x.new_zeros(B, num_patches, C)
    restored_mask = torch.zeros(B, num_patches, dtype=torch.bool, device=device)
    for i in range(B):
        kept_pos = keep_indices[i]
        all_indices = torch.arange(num_patches, device=device)
        mask = torch.ones(num_patches, device=device, dtype=torch.bool)
        mask[kept_pos] = False
        masked_pos = all_indices[mask]
        restored[i, kept_pos] = x[i]
        restored[i, masked_pos] = mask_tokens[i, : len(masked_pos)]
        restored_mask[i, kept_pos] = True
    return restored, restored_mask


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_primus_mae_restore_full_sequence_equivalence_and_grads(device, dtype):
    torch.manual_seed(0)
    model = PrimusMAE(
        input_channels=1,
        embed_dim=72,
        patch_embed_size=(8, 8, 8),
        num_classes=1,
        eva_depth=1,
        eva_numheads=3,
        input_shape=(32, 32, 32),
        patch_drop_rate=0.6,
        decoder_eva_depth=1,
        decoder_eva_num_heads=3,
        decoder_eva_embed_dim=72,
    ).to(device)

    B, num_patches, C = 4, 64, 72
    num_kept = 25
    keep_idx = torch.stack([torch.randperm(num_patches, device=device)[:num_kept] for _ in range(B)], dim=0)
    x_data = torch.randn((B, num_kept, C), device=device, dtype=dtype)
    grad_out = torch.randn((B, num_patches, C), device=device, dtype=dtype)

    # Optimized forward + backward (including trainable mask_token)
    x_opt = x_data.clone().requires_grad_(True)
    model.mask_token.grad = None
    restored_opt, mask_opt = model.restore_full_sequence(x_opt, keep_idx, num_patches)
    (restored_opt * grad_out).sum().backward()
    grad_x_opt = x_opt.grad.clone()
    grad_mt_opt = model.mask_token.grad.clone()

    # Reference forward + backward
    x_ref = x_data.clone().requires_grad_(True)
    mt_ref = model.mask_token.detach().clone().requires_grad_(True)
    restored_ref, mask_ref = _ref_restore_full_sequence(mt_ref, x_ref, keep_idx, num_patches)
    (restored_ref * grad_out).sum().backward()

    assert restored_opt.dtype == dtype
    assert torch.equal(mask_opt, mask_ref)
    assert torch.equal(restored_opt, restored_ref)
    assert torch.equal(grad_x_opt, x_ref.grad)
    tol = 1e-2 if dtype == torch.bfloat16 else 1e-4
    assert torch.allclose(grad_mt_opt, mt_ref.grad, atol=tol, rtol=tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    "pred_shape,mask_shape",
    [
        ((4, 64, 512), (4, 64)),  # PrimusMAE patch-level loss
        ((2, 1, 16, 16, 16), (2, 1, 16, 16, 16)),  # Voxel-level full mask
        ((2, 3, 16, 16, 16), (2, 1, 16, 16, 16)),  # Voxel-level channel-broadcast mask
    ],
)
def test_reconstruction_loss_equivalence(device, dtype, pred_shape, mask_shape):
    torch.manual_seed(1)
    pred = torch.randn(pred_shape, device=device, dtype=dtype, requires_grad=True)
    target = torch.randn(pred_shape, device=device, dtype=dtype)
    mask = torch.rand(mask_shape, device=device) < 0.4  # ~60% masked (False)

    loss_fn = nn.MSELoss(reduction="mean")
    wrapper = ReconstructionLoss(loss_fn, rec_loss_masked_only=True)

    # Optimized
    out_opt = wrapper(pred, target, mask)
    out_opt.backward()
    grad_opt = pred.grad.clone()

    # Reference boolean indexing
    pred_ref = pred.detach().clone().requires_grad_(True)
    masked = ~mask
    if mask.shape != pred.shape and mask.ndim == pred.ndim:
        masked_exp = masked.expand_as(pred_ref)
    else:
        masked_exp = masked
    out_ref = loss_fn(pred_ref[masked_exp], target[masked_exp])
    out_ref.backward()

    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    assert torch.allclose(out_opt.float(), out_ref.float(), atol=tol, rtol=tol)
    assert torch.allclose(grad_opt.float(), pred_ref.grad.float(), atol=tol, rtol=tol)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_reconstruction_loss_unmasked_nonfinite_grads(device, dtype):
    """Non-finite pred/target values at kept (unmasked) tokens must keep loss and pred.grad finite."""
    torch.manual_seed(3)
    pred_data = torch.randn((2, 16, 32), device=device, dtype=dtype)
    target = torch.randn((2, 16, 32), device=device, dtype=dtype)
    mask = torch.zeros((2, 16), device=device, dtype=torch.bool)
    mask[0, :4] = True  # kept (unmasked) tokens

    pred_data[0, 0, 0] = float("inf")
    pred_data[0, 1, 0] = float("nan")
    target[0, 2, 0] = float("inf")
    target[0, 3, 0] = float("nan")

    pred = pred_data.clone().requires_grad_(True)
    wrapper = ReconstructionLoss(nn.MSELoss(reduction="mean"), rec_loss_masked_only=True)
    loss = wrapper(pred, target, mask)
    loss.backward()

    assert torch.isfinite(loss)
    assert torch.isfinite(pred.grad).all()
    assert (pred.grad[mask] == 0).all()


@pytest.mark.parametrize("device", DEVICES)
def test_reconstruction_loss_fallback_other_losses(device):
    torch.manual_seed(4)
    pred = torch.randn((2, 16, 32), device=device, requires_grad=True)
    target = torch.randn((2, 16, 32), device=device)
    mask = torch.rand((2, 16), device=device) < 0.4

    for loss_fn in [nn.L1Loss(reduction="mean"), nn.MSELoss(reduction="sum")]:
        wrapper = ReconstructionLoss(loss_fn, rec_loss_masked_only=True)
        out = wrapper(pred, target, mask)
        expected = loss_fn(pred[~mask], target[~mask])
        assert torch.allclose(out, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_stability_metrics_equivalence(device):
    torch.manual_seed(2)
    model = nn.Sequential(nn.Linear(16, 32), nn.Linear(32, 8)).to(device)
    # Mixed dtypes to verify mixed-precision safety
    model[1].to(dtype=torch.bfloat16)

    # Empty grads
    empty_res = stability_metrics.compute_gradient_metrics(model, grad_clip_value=1.0)
    assert empty_res["gradient_norm"] == 0.0
    assert empty_res["num_params_with_grad"] == 0
    assert empty_res["gradient_clipping_events"] == 0.0

    for p in model.parameters():
        p.grad = torch.randn_like(p)

    # Reference per-param L2 norm (each norm computed in grad's dtype, as get_total_norm does)
    ref_norm = sum(p.grad.detach().norm(2).item() ** 2 for p in model.parameters()) ** 0.5
    res = stability_metrics.compute_gradient_metrics(model, grad_clip_value=1.0)
    assert abs(res["gradient_norm"] - ref_norm) < 1e-4
    assert res["num_params_with_grad"] == 4
    assert res["gradient_clipping_events"] == (1.0 if ref_norm > 1.0 else 0.0)

    # NaN / Inf detection
    nan_res = stability_metrics.compute_nan_inf_metrics(
        loss=torch.tensor(1.0, device=device),
        pred=torch.zeros(4, device=device),
        activations=torch.zeros(4, device=device),
    )
    assert all(v == 0.0 for v in nan_res.values())

    nan_res2 = stability_metrics.compute_nan_inf_metrics(
        loss=torch.tensor(float("nan"), device=device),
        pred=torch.tensor([1.0, float("inf")], device=device),
    )
    assert nan_res2["nan_loss"] == 1.0
    assert nan_res2["inf_loss"] == 0.0
    assert nan_res2["nan_predictions"] == 0.0
    assert nan_res2["inf_predictions"] == 1.0


def test_extended_logging_step_alignment():
    """Extended train/backward metrics should be computed on the exact steps Lightning logs."""
    import lightning as L
    from asparagus.modules.lightning_modules.self_supervised import SelfSupervisedModuleExtendedLogging
    from torch.utils.data import DataLoader, Dataset

    class _DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv3d(1, 1, kernel_size=1)

        def forward_with_features(self, x):
            out = self.conv(x)
            return out, out

    class _DummyDataset(Dataset):
        def __len__(self):
            return 6

        def __getitem__(self, idx):
            x = torch.full((1, 4, 4, 4), float(idx + 1))
            return {"image": x, "label": x}

    class _DummyDataModule(L.LightningDataModule):
        batch_size = 1

        def train_dataloader(self):
            return DataLoader(_DummyDataset(), batch_size=1, shuffle=False)

    class _RecordingLogger(L.pytorch.loggers.Logger):
        def __init__(self):
            super().__init__()
            self.history = []

        @property
        def name(self):
            return "recording"

        @property
        def version(self):
            return "0"

        def log_hyperparams(self, params):
            pass

        def log_metrics(self, metrics, step=None):
            self.history.append((step, dict(metrics)))

    per_step_grad_norms = {}

    class _TrackedModule(SelfSupervisedModuleExtendedLogging):
        def on_after_backward(self):
            grads = [p.grad.detach() for p in self.model.parameters() if p.grad is not None]
            per_step_grad_norms[self.global_step] = torch.nn.utils.get_total_norm(grads, 2.0).item()
            super().on_after_backward()

    logger = _RecordingLogger()
    module = _TrackedModule(
        model=_DummyModel(),
        warmup_epochs=0,
        log_every_n_steps=2,
        log_images_every_n_epoch=999,
    )
    trainer = L.Trainer(
        max_steps=6,
        accelerator="cpu",
        logger=logger,
        log_every_n_steps=2,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, datamodule=_DummyDataModule())

    # Lightning flushes step metrics at global_step 1, 3, 5 (logged at step=1, 3, 5).
    # Verify each logged gradient_norm and train/loss/loss comes from that exact step, not an earlier one.
    grad_entries = [(step, m) for step, m in logger.history if "train/stability/gradient_norm" in m]
    assert [step for step, _ in grad_entries] == [1, 3, 5]
    for step, metrics in grad_entries:
        logged_norm = metrics["train/stability/gradient_norm"]
        assert abs(logged_norm - per_step_grad_norms[step]) < 1e-5
        assert abs(logged_norm - per_step_grad_norms[step - 1]) > 1e-3
        assert abs(metrics["train/loss/loss"] - metrics["train/loss"]) < 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_zero_cuda_cpu_syncs_and_torch_compile():
    device = torch.device("cuda")
    model = PrimusMAE(
        input_channels=1,
        embed_dim=72,
        patch_embed_size=(8, 8, 8),
        num_classes=1,
        eva_depth=1,
        eva_numheads=3,
        input_shape=(32, 32, 32),
        patch_drop_rate=0.6,
        decoder_eva_depth=1,
        decoder_eva_num_heads=3,
        decoder_eva_embed_dim=72,
    ).to(device)
    rec_loss = ReconstructionLoss(nn.MSELoss(reduction="mean"), rec_loss_masked_only=True)

    B, num_patches, C = 4, 64, 72
    keep_idx = torch.stack([torch.randperm(num_patches, device=device)[:25] for _ in range(B)], dim=0)
    x = torch.randn((B, 25, C), device=device, dtype=torch.bfloat16, requires_grad=True)
    pred = torch.randn((B, num_patches, 512), device=device, dtype=torch.bfloat16, requires_grad=True)
    target = torch.randn((B, num_patches, 512), device=device, dtype=torch.bfloat16)

    with assert_no_cuda_sync():
        restored, mask = model.restore_full_sequence(x, keep_idx, num_patches)
        loss = rec_loss(pred, target, mask)
        (loss + restored.sum() * 0.0).backward()

    # Verify torch.compile(fullgraph=True) with zero graph breaks
    compiled_restore = torch.compile(model.restore_full_sequence, fullgraph=True)
    x2 = torch.randn((B, 25, C), device=device, dtype=torch.bfloat16, requires_grad=True)
    r2, m2 = compiled_restore(x2, keep_idx, num_patches)
    r2.sum().backward()
    assert r2.dtype == torch.bfloat16 and x2.grad is not None


def test_nifti_and_pretrain_dataset_cpu_nan_inf_sanitization(tmp_path, caplog):
    import logging
    import nibabel as nib
    import numpy as np
    from asparagus.functional.loading import load_image_file
    from asparagus.modules.datasets.PretrainDataset import PretrainDataset
    from asparagus.modules.transforms.presets import pretrain_CPU_train_transforms

    # 1) NIfTI with NaN and Inf background voxels (e.g. quantitative T1map/DWI scans in FOMO300K)
    arr = np.random.randn(40, 40, 40).astype(np.float32)
    arr[0, 0, :5] = np.nan
    arr[1, 0, :5] = np.inf
    arr[2, 0, :5] = -np.inf
    nii_path = str(tmp_path / "scan_nan.nii.gz")
    nib.save(nib.Nifti1Image(arr, np.eye(4)), nii_path)

    loaded = load_image_file(nii_path)
    assert loaded.shape == (1, 40, 40, 40)
    assert torch.isfinite(loaded).all()

    # 2) Preprocessed .pt files are loaded directly without extra sanitization pass
    pt_tensor = torch.tensor([1.0, float("inf")])
    pt_path = str(tmp_path / "sample.pt")
    torch.save(pt_tensor, pt_path)
    loaded_pt = load_image_file(pt_path)
    assert torch.isinf(loaded_pt[1])

    # 3) NIfTI with float32 sentinel values (-3.4e38) that overflow z-norm: sanitized with warning
    arr_sentinel = np.random.randn(40, 40, 40).astype(np.float32)
    arr_sentinel[:10, :10, :10] = -3.4e38
    sentinel_path = str(tmp_path / "scan_sentinel.nii.gz")
    nib.save(nib.Nifti1Image(arr_sentinel, np.eye(4)), sentinel_path)

    ds = PretrainDataset(
        [nii_path, sentinel_path],
        transforms=pretrain_CPU_train_transforms(patch_size=(32, 32, 32), normalize=True),
    )
    with caplog.at_level(logging.WARNING):
        for idx in range(len(ds)):
            sample = ds[idx]["image"]
            assert sample.shape == (1, 32, 32, 32)
            assert torch.isfinite(sample).all()

    assert any(sentinel_path in rec.message for rec in caplog.records)
