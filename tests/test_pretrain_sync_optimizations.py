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
@pytest.mark.parametrize("loss_cls", [nn.MSELoss, nn.L1Loss, nn.SmoothL1Loss])
@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize(
    "pred_shape,mask_shape",
    [
        ((4, 64, 512), (4, 64)),          # PrimusMAE patch-level loss
        ((2, 1, 16, 16, 16), (2, 1, 16, 16, 16)),  # Voxel-level full mask
        ((2, 3, 16, 16, 16), (2, 1, 16, 16, 16)),  # Voxel-level channel-broadcast mask
    ],
)
def test_reconstruction_loss_equivalence(device, dtype, loss_cls, reduction, pred_shape, mask_shape):
    torch.manual_seed(1)
    pred = torch.randn(pred_shape, device=device, dtype=dtype, requires_grad=True)
    target = torch.randn(pred_shape, device=device, dtype=dtype)
    mask = torch.rand(mask_shape, device=device) < 0.4  # ~60% masked (False)

    loss_fn = loss_cls(reduction=reduction)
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
def test_stability_metrics_equivalence(device):
    torch.manual_seed(2)
    model = nn.Sequential(nn.Linear(16, 32), nn.Linear(32, 8)).to(device)
    # Mixed dtypes to verify mixed-precision safety
    model[1].to(dtype=torch.bfloat16)
    for p in model.parameters():
        p.grad = torch.randn_like(p)

    # Reference per-param L2 norm
    ref_norm = sum(p.grad.detach().float().norm(2).item() ** 2 for p in model.parameters()) ** 0.5
    res = stability_metrics.compute_gradient_metrics(model, grad_clip_value=1.0)
    assert abs(res["gradient_norm"] - ref_norm) < 1e-4
    assert res["num_params_with_grad"] == 4
    assert res["gradient_clipping_events"] == (1.0 if ref_norm > 1.0 else 0.0)

    # NaN / Inf detection
    nan_res = stability_metrics.compute_nan_inf_metrics(
        loss=torch.tensor(1.0, device=device),
        pred=torch.zeros(4, device=device),
        activations=torch.zeros(4, device=device),
        model=model,
    )
    assert all(v == 0.0 for v in nan_res.values())

    model[0].weight.grad[0, 0] = float("nan")
    nan_res2 = stability_metrics.compute_nan_inf_metrics(model=model)
    assert nan_res2["nan_gradients"] == 1.0
    assert nan_res2["inf_gradients"] == 0.0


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


def test_nifti_and_pretrain_dataset_cpu_nan_inf_sanitization(tmp_path):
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

    # 2) NIfTI with float32 sentinel values (-3.4e38) that would overflow float32 variance in z-norm
    arr_sentinel = np.random.randn(40, 40, 40).astype(np.float32)
    arr_sentinel[:10, :10, :10] = -3.4e38
    sentinel_path = str(tmp_path / "scan_sentinel.nii.gz")
    nib.save(nib.Nifti1Image(arr_sentinel, np.eye(4)), sentinel_path)

    ds = PretrainDataset(
        [nii_path, sentinel_path],
        transforms=pretrain_CPU_train_transforms(patch_size=(32, 32, 32), normalize=True),
    )
    for idx in range(len(ds)):
        sample = ds[idx]["image"]
        assert sample.shape == (1, 32, 32, 32)
        assert torch.isfinite(sample).all()
