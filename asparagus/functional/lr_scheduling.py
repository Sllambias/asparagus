import lightning as L
import math
from lightning.pytorch.utilities import rank_zero_info
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, LinearLR, SequentialLR
from typing import Any, Dict, List


def get_optimizer_steps_per_epoch(trainer: L.Trainer) -> int:
    """Number of optimizer steps in one training epoch."""
    # Without max_epochs the run is probably set by max_steps, so count from limit_train_batches
    if trainer.max_epochs <= 0:
        return trainer.limit_train_batches // trainer.accumulate_grad_batches
    return trainer.estimated_stepping_batches // trainer.max_epochs


def merge_param_groups(param_groups: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge parameter groups whose settings (everything except params and name) are equal.
    merged_names lists the names of the groups that went into each merged group."""
    merged = {}
    for group in param_groups:
        settings = {key: value for key, value in group.items() if key not in ["params", "name", "merged_names"]}
        settings_key = tuple(sorted(settings.items()))
        if settings_key not in merged:
            merged[settings_key] = {"name": f"group_{len(merged)}", "params": [], "merged_names": [], **settings}
        merged[settings_key]["params"].extend(group["params"])
        merged[settings_key]["merged_names"].append(group.get("name"))
    return list(merged.values())


def sawtooth_warmup_cosine_decay_schedule(
    optimizer,
    decoder_warmup_epochs,
    warmup_epochs,
    steps_per_epoch,
    cosine_period_ratio,  # cosine_half_period is from max to min
    max_epochs,
):
    """
    Phase 1: Decoder warmup, encoder frozen
    Phase 2: Both encoder and decoder warmup
    Phase 3: Cosine annealing for both
    """
    assert max_epochs > 0 and steps_per_epoch > 0, "max_epochs and steps_per_epoch must be greater than 0"
    rank_zero_info(f"Using separate warmup: decoder for {decoder_warmup_epochs} epochs, then both for {warmup_epochs} epochs")

    decoder_warmup_steps = int(decoder_warmup_epochs * steps_per_epoch)
    encoder_decoder_warmup_steps = int(warmup_epochs * steps_per_epoch)
    assert decoder_warmup_steps > 0 and encoder_decoder_warmup_steps > 0, (
        "Warmup steps must be greater than 0 for separate warmup schedule."
    )
    total_warmup_steps = decoder_warmup_steps + encoder_decoder_warmup_steps
    cosine_steps = int(cosine_period_ratio * (max_epochs * steps_per_epoch - total_warmup_steps))

    def encoder_phase1_lambda(_step):
        return 0.0  # Encoder frozen during phase 1

    def decoder_phase1_lambda(step):
        return 0.999 * step / decoder_warmup_steps + 0.001

    # One lambda per group, chosen by name, so this also works for layerwise groups
    assert any(g["name"].startswith("encoder") for g in optimizer.param_groups), "No encoder param group found."
    assert any(g["name"].startswith("decoder") for g in optimizer.param_groups), "No decoder param group found."
    phase1_lambdas = [
        encoder_phase1_lambda if g["name"].startswith("encoder") else decoder_phase1_lambda for g in optimizer.param_groups
    ]

    phase1_scheduler = LambdaLR(optimizer, lr_lambda=phase1_lambdas)
    phase2_scheduler = LinearLR(optimizer, start_factor=1.0 / 1000, total_iters=encoder_decoder_warmup_steps)
    phase3_scheduler = CosineAnnealingLR(optimizer, T_max=cosine_steps)

    return SequentialLR(
        optimizer,
        schedulers=[phase1_scheduler, phase2_scheduler, phase3_scheduler],
        milestones=[decoder_warmup_steps, total_warmup_steps],
    )


def simple_warmup_cosine_decay_schedule(
    optimizer, warmup_epochs, steps_per_epoch, cosine_period_ratio, max_epochs=-1, max_steps=-1
):
    """
    Phase 1: Warmup for both encoder and decoder
    Phase 2: Cosine annealing for both
    """
    assert warmup_epochs >= 0, "Warmup epochs must be greater than or equal to 0."
    assert cosine_period_ratio > 0, "Cosine period ratio must be greater than 0."
    assert steps_per_epoch > 0, "Steps per epoch must be greater than 0."
    assert max_epochs > 0 or max_steps > 0, "Either max_epochs or max_steps must be greater than 0."

    # cosine_half_period is from max to min
    if max_epochs > 0:
        max_steps = max_epochs * steps_per_epoch

    total_warmup_steps = int(warmup_epochs * steps_per_epoch)
    cosine_steps = int(cosine_period_ratio * (max_steps - total_warmup_steps))
    assert max_steps > total_warmup_steps, "Max steps must be greater than total warmup steps for cosine decay schedule."

    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=cosine_steps)
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=1.0 / 1000,
        total_iters=total_warmup_steps,
    )

    rank_zero_info(f"Using warmup for {warmup_epochs} epochs ({total_warmup_steps} steps)")
    rank_zero_info(f"Cosine decay for {cosine_steps} steps after warmup")
    assert total_warmup_steps > 0, "Warmup steps must be greater than 0 for warmup schedule."
    assert cosine_steps > 0, "Cosine steps must be greater than 0 for warmup cosine decay schedule."

    return SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[total_warmup_steps],
    )


def cosine_decay_schedule(optimizer, steps_per_epoch, cosine_period_ratio, max_epochs=-1, max_steps=-1):
    """
    Phase 1: Cosine annealing for both encoder and decoder
    """
    # cosine_half_period is from max to min
    if max_epochs > 0:
        max_steps = max_epochs * steps_per_epoch
    cosine_steps = int(cosine_period_ratio * max_steps)
    assert cosine_steps > 0, "Cosine steps must be greater than 0 for cosine decay schedule."
    return CosineAnnealingLR(optimizer, T_max=cosine_steps)


def bounded_warmup_cosine_decay_schedule(
    optimizer,
    warmup_steps,
    total_steps,
    ref_lr,
    start_lr=0.0,
    final_lr=0.0,
    num_cycles=0.5,
    ipe_scale=1.0,
):
    """Linear warmup from start_lr to ref_lr, then cosine decay toward final_lr.

    ipe_scale > 1 stretches the schedule so training ends before the cosine reaches final_lr.
    """
    assert ref_lr > 0, "ref_lr must be positive."
    assert total_steps > 0, "total_steps must be greater than 0."

    if ipe_scale > 1.0:
        warmup_steps = int(warmup_steps * ipe_scale)
        total_steps = int(total_steps * ipe_scale)

    def lr_lambda(step):
        if step < warmup_steps:
            return (start_lr + (ref_lr - start_lr) * (step / max(1, warmup_steps))) / ref_lr
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        cosine = max(0.0, 0.5 * (1.0 + math.cos(math.pi * num_cycles * 2.0 * progress)))
        return (final_lr + (ref_lr - final_lr) * cosine) / ref_lr

    rank_zero_info(f"Warmup for {warmup_steps} steps from {start_lr:g} to {ref_lr:g}, then cosine toward {final_lr:g}")
    return LambdaLR(optimizer, lr_lambda)
