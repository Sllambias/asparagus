import torch
from typing import Any, Callable, Dict, List, Optional, Set


# Based on timm
# See https://github.com/huggingface/pytorch-image-models/blob/v1.0.14/timm/optim/_param_groups.py
def apply_weight_decay_to_param(clean_name: str, param: torch.Tensor, no_weight_decay_names: Set[str]) -> bool:
    """No weight decay for biases, norm weights and explicitly excluded names."""
    return not (param.ndim <= 1 or clean_name.endswith(".bias") or clean_name in no_weight_decay_names)


def clean_param_name(name: str) -> str:
    """Strip the torch.compile and LightningModule prefixes from a parameter name."""
    clean_name = name.replace("_orig_mod.", "")
    if clean_name.startswith("model."):
        clean_name = clean_name[len("model.") :]
    return clean_name


def build_layerwise_param_groups(
    named_parameters: List[tuple],
    get_layer_id: Callable[[str], int],
    get_group_role: Callable[[str], str],
    num_layers: int,
    base_lr: float,
    layer_decay: float,
    weight_decay: float,
    no_weight_decay_names: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Param groups with lr = base_lr * layer_decay ** (num_layers - layer_id).

    Randomly initialised modules must report layer_id == num_layers, or they get a near-zero lr.
    """
    if no_weight_decay_names is None:
        no_weight_decay_names = set()

    groups: Dict[tuple, Dict[str, Any]] = {}
    for name, param in named_parameters:
        if not param.requires_grad:
            continue
        clean_name = clean_param_name(name)
        layer_id = get_layer_id(clean_name)
        role = get_group_role(clean_name)
        apply_wd = apply_weight_decay_to_param(clean_name, param, no_weight_decay_names)
        key = (role, layer_id, apply_wd)
        if key not in groups:
            wd, wd_suffix = (weight_decay, "") if apply_wd else (0.0, "_no_wd")
            lr = base_lr * layer_decay ** (num_layers - layer_id)
            groups[key] = {"params": [], "lr": lr, "weight_decay": wd, "name": f"{role}_{layer_id}{wd_suffix}"}
        groups[key]["params"].append(param)

    return list(groups.values())


def build_encoder_decoder_param_groups(
    named_parameters: List[tuple],
    weight_decay: float,
    no_weight_decay_names: Set[str],
    get_group_role: Optional[Callable[[str], str]] = None,
) -> List[Dict[str, Any]]:
    """Encoder and decoder param groups, split by weight decay, for the sawtooth schedule.

    Without get_group_role, names containing "decoder" or "head" go to the decoder.
    """
    encoder_params = []
    encoder_params_no_wd = []
    decoder_params = []
    decoder_params_no_wd = []
    for name, param in named_parameters:
        name = clean_param_name(name)
        role = get_group_role(name) if get_group_role is not None else None
        apply_wd = apply_weight_decay_to_param(name, param, no_weight_decay_names)
        if role == "decoder" or (role is None and ("decoder" in name or "head" in name)):
            (decoder_params if apply_wd else decoder_params_no_wd).append(param)
        else:
            (encoder_params if apply_wd else encoder_params_no_wd).append(param)

    # All hail the almighty assert which saved my ass. Twice.
    assert len(encoder_params) > 0 and len(decoder_params) > 0, "Encoder or decoder parameters not found."
    return [
        {"params": encoder_params, "name": "encoder", "weight_decay": weight_decay},
        {"params": encoder_params_no_wd, "name": "encoder_no_wd", "weight_decay": 0.0},
        {"params": decoder_params, "name": "decoder", "weight_decay": weight_decay},
        {"params": decoder_params_no_wd, "name": "decoder_no_wd", "weight_decay": 0.0},
    ]


def build_no_weight_decay_param_groups(
    named_parameters: List[tuple],
    weight_decay: float,
    no_weight_decay_names: Set[str],
) -> List[Dict[str, Any]]:
    """Two param groups: with and without weight decay."""
    params, params_no_wd = [], []
    for name, param in named_parameters:
        name = clean_param_name(name)
        apply_wd = apply_weight_decay_to_param(name, param, no_weight_decay_names)
        (params if apply_wd else params_no_wd).append(param)

    return [
        {"params": params_no_wd, "name": "no_weight_decay", "weight_decay": 0.0},
        {"params": params, "name": "weight_decay", "weight_decay": weight_decay},
    ]
