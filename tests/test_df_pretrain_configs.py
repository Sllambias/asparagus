"""The DF pretraining configs build their CPU transforms the way asp_pretrain does."""

import os
import pytest
from asparagus.functional.hydra import fast_instantiate
from hydra import compose, initialize_config_dir


@pytest.mark.parametrize("config_name", ["ResEncUNetB_2D", "UltraDinoV2_2D", "UltraDinoV2L_2D"])
def test_pretrain_builds_the_cpu_transforms(config_name):
    """asp_pretrain passes patch_size and normalize to every CPU transform preset."""
    config_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))
    with initialize_config_dir(config_dir=config_dir, version_base="1.2"):
        cfg = compose(f"projects/DF/pretrain/{config_name}")
    for transforms in (cfg.transforms._cpu_tr_transforms, cfg.transforms._cpu_val_transforms):
        fast_instantiate(transforms, patch_size=cfg.training.patch_size, normalize=cfg.transforms.normalize)
