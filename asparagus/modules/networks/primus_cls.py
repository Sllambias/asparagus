import re
import torch
import torch.nn as nn
from asparagus.functional.tokens import spatial_to_tokens, tokens_to_spatial
from asparagus.modules.networks.components.eva import Eva
from asparagus.modules.networks.components.fusion import ConcatFusion
from gardening_tools.modules.networks.BaseNet import BaseNet
from gardening_tools.modules.networks.components.heads import ClsRegHead
from gardening_tools.modules.networks.components.transformer import PatchEmbed
from gardening_tools.modules.networks.components.weight_init import InitWeights_He
from timm.layers import RotaryEmbeddingCat
from typing import List, Optional, Tuple


class PrimusCLSREG(BaseNet):
    """Classification/regression network over a Primus encoder.

    `embed` and `encoder_eva` match the pretraining checkpoint keys. Under fusion_mode="concat"
    each modality goes through a shared 1-channel stem and the features are stacked on channels.
    """

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        embed_dim: int,
        patch_embed_size: Tuple[int, ...],
        eva_depth: int,
        eva_numheads: int,
        input_shape: Tuple[int, ...],
        dropout_rate: float = 0.0,
        num_register_tokens: int = 0,
        use_rot_pos_emb: bool = True,
        use_abs_pos_embed: bool = True,
        mlp_ratio=4 * 2 / 3,
        drop_path_rate: float = 0.0,
        proj_drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        rope_impl=RotaryEmbeddingCat,
        rope_kwargs=None,
        init_values=None,
        scale_attn_inner: bool = True,
        grad_checkpointing: bool = False,
        fusion_mode: str = "none",
    ):
        assert input_shape is not None
        assert len(input_shape) == 3, "Currently only 3d is supported"
        assert all([j % i == 0 for i, j in zip(patch_embed_size, input_shape)])
        assert num_register_tokens == 0, "Register tokens > 0 is currently not supported in PrimusCLSREG"
        assert fusion_mode in ("none", "concat"), f"Unknown fusion_mode: {fusion_mode}"

        super().__init__()

        self.num_classes = output_channels
        self.input_channels = input_channels
        self.embed_dim = embed_dim
        self.fusion_mode = fusion_mode

        self.embed = PatchEmbed(patch_embed_size, 1 if fusion_mode == "concat" else input_channels, embed_dim)
        self.embed.apply(InitWeights_He(1e-2))
        self.stem_weight_name = "embed.proj.weight"  # used during weight loading of pt for ft

        self.encoder_eva = Eva(
            embed_dim=embed_dim,
            depth=eva_depth,
            num_heads=eva_numheads,
            ref_feat_shape=tuple([i // ds for i, ds in zip(input_shape, patch_embed_size)]),
            num_reg_tokens=num_register_tokens,
            use_rot_pos_emb=use_rot_pos_emb,
            use_abs_pos_emb=use_abs_pos_embed,
            mlp_ratio=mlp_ratio,
            drop_path_rate=drop_path_rate,
            patch_drop_rate=0.0,
            proj_drop_rate=proj_drop_rate,
            attn_drop_rate=attn_drop_rate,
            rope_impl=rope_impl,
            rope_kwargs=rope_kwargs,
            init_values=init_values,
            scale_attn_inner=scale_attn_inner,
        )
        self.encoder_eva.set_grad_checkpointing(grad_checkpointing)

        self.fusion = ConcatFusion(embed_dim, input_channels) if fusion_mode == "concat" else None
        self.feature_dim = self.fusion.fused_dim if self.fusion is not None else embed_dim

        self.decoder = ClsRegHead(
            pool_op=nn.AdaptiveAvgPool3d,
            input_channels=self.feature_dim,
            output_channels=output_channels,
            dropout_rate=dropout_rate,
        )

    def encode_single(self, x: torch.Tensor, layers: Optional[List[int]] = None) -> torch.Tensor:
        """(B, C_in, *vol) -> (B, C, *grid). With `layers`, the mean of those 1-based blocks' normed outputs."""
        x = self.embed(x)
        W, H, D = x.shape[2:]
        tokens, keep_indices, intermediates = self.encoder_eva.forward_features(
            spatial_to_tokens(x), return_at=layers, norm_intermediates=True
        )
        assert keep_indices is None, "Patch dropout is not supported for classification"
        if layers is not None:
            tokens = torch.stack(intermediates).mean(0)
        return tokens_to_spatial(tokens, W=W, H=H, D=D)

    def encode_features(self, x: torch.Tensor, layers: Optional[List[int]] = None) -> torch.Tensor:
        """Per-modality features before fusion: (B, K, *vol) -> (B, K, C, *grid)."""
        if self.fusion_mode == "none":
            raise ValueError("encode_features needs fusion_mode='concat'")
        B, K = x.shape[:2]
        assert K == self.input_channels, f"Expected {self.input_channels} modalities, got {K}"
        feats = self.encode_single(x.reshape(B * K, 1, *x.shape[2:]), layers)
        return feats.reshape(B, K, *feats.shape[1:])

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.fusion_mode == "none":
            return self.encode_single(x)
        return self.fusion(self.encode_features(x))

    def forward(self, x):
        return self.decoder([self.encode(x)])

    def forward_with_features(self, x):
        features = self.encode(x)
        return self.decoder([features]), features

    def freeze_backbone(self):
        """Freeze the stem and trunk for probing."""
        for module in (self.embed, self.encoder_eva):
            for param in module.parameters():
                param.requires_grad = False
            module.eval()

    @property
    # Used by layer-wise lr decay
    def num_layers(self) -> int:
        return len(self.encoder_eva.blocks) + 2

    # Used by layer-wise lr decay
    def get_layer_id(self, param_name: str) -> int:
        if param_name.startswith("decoder"):
            return self.num_layers
        if param_name.startswith("embed"):
            return 0
        if re.match(r"^encoder_eva\.pos_embed$", param_name):
            return 0
        m = re.match(r"^encoder_eva\.blocks\.(\d+)\.", param_name)
        if m:
            return int(m.group(1)) + 1
        if re.match(r"^encoder_eva\.norm", param_name):
            return len(self.encoder_eva.blocks) + 1
        return 0

    # Used by layer-wise lr decay
    def get_group_role(self, param_name: str) -> str:
        return "decoder" if param_name.startswith("decoder") else "encoder"

    def no_weight_decay(self) -> set:
        return {"encoder_eva.pos_embed"}


# The widths match primus_seg.py and primus_mae.py
def build_primus_clsreg(
    embed_dim,
    eva_depth,
    eva_numheads,
    input_channels,
    output_channels,
    input_shape,
    patch_embed_size,
    dropout_rate,
    drop_path_rate,
    grad_checkpointing,
    fusion_mode,
):
    return PrimusCLSREG(
        input_channels=input_channels,
        output_channels=output_channels,
        embed_dim=embed_dim,
        patch_embed_size=(patch_embed_size,) * len(input_shape),
        eva_depth=eva_depth,
        eva_numheads=eva_numheads,
        input_shape=input_shape,
        dropout_rate=dropout_rate,
        drop_path_rate=drop_path_rate,
        scale_attn_inner=True,
        init_values=0.1,
        grad_checkpointing=grad_checkpointing,
        fusion_mode=fusion_mode,
    )


def primus_s_clsreg(
    input_channels,
    output_channels,
    input_shape,
    patch_embed_size=8,
    dropout_rate=0.0,
    drop_path_rate=0.0,
    grad_checkpointing=False,
    fusion_mode="none",
):
    return build_primus_clsreg(
        embed_dim=396,
        eva_depth=12,
        eva_numheads=6,
        input_channels=input_channels,
        output_channels=output_channels,
        input_shape=input_shape,
        patch_embed_size=patch_embed_size,
        dropout_rate=dropout_rate,
        drop_path_rate=drop_path_rate,
        grad_checkpointing=grad_checkpointing,
        fusion_mode=fusion_mode,
    )


def primus_b_clsreg(
    input_channels,
    output_channels,
    input_shape,
    patch_embed_size=8,
    dropout_rate=0.0,
    drop_path_rate=0.0,
    grad_checkpointing=False,
    fusion_mode="none",
):
    return build_primus_clsreg(
        embed_dim=792,
        eva_depth=12,
        eva_numheads=12,
        input_channels=input_channels,
        output_channels=output_channels,
        input_shape=input_shape,
        patch_embed_size=patch_embed_size,
        dropout_rate=dropout_rate,
        drop_path_rate=drop_path_rate,
        grad_checkpointing=grad_checkpointing,
        fusion_mode=fusion_mode,
    )


def primus_m_clsreg(
    input_channels,
    output_channels,
    input_shape,
    patch_embed_size=8,
    dropout_rate=0.0,
    drop_path_rate=0.0,
    grad_checkpointing=False,
    fusion_mode="none",
):
    return build_primus_clsreg(
        embed_dim=864,
        eva_depth=16,
        eva_numheads=12,
        input_channels=input_channels,
        output_channels=output_channels,
        input_shape=input_shape,
        patch_embed_size=patch_embed_size,
        dropout_rate=dropout_rate,
        drop_path_rate=drop_path_rate,
        grad_checkpointing=grad_checkpointing,
        fusion_mode=fusion_mode,
    )


def primus_l_clsreg(
    input_channels,
    output_channels,
    input_shape,
    patch_embed_size=8,
    dropout_rate=0.0,
    drop_path_rate=0.0,
    grad_checkpointing=False,
    fusion_mode="none",
):
    return build_primus_clsreg(
        embed_dim=1056,
        eva_depth=24,
        eva_numheads=16,
        input_channels=input_channels,
        output_channels=output_channels,
        input_shape=input_shape,
        patch_embed_size=patch_embed_size,
        dropout_rate=dropout_rate,
        drop_path_rate=drop_path_rate,
        grad_checkpointing=grad_checkpointing,
        fusion_mode=fusion_mode,
    )


def primus_h_clsreg(
    input_channels,
    output_channels,
    input_shape,
    patch_embed_size=8,
    dropout_rate=0.0,
    drop_path_rate=0.0,
    grad_checkpointing=False,
    fusion_mode="none",
):
    return build_primus_clsreg(
        embed_dim=1248,
        eva_depth=32,
        eva_numheads=16,
        input_channels=input_channels,
        output_channels=output_channels,
        input_shape=input_shape,
        patch_embed_size=patch_embed_size,
        dropout_rate=dropout_rate,
        drop_path_rate=drop_path_rate,
        grad_checkpointing=grad_checkpointing,
        fusion_mode=fusion_mode,
    )


def primus_g_clsreg(
    input_channels,
    output_channels,
    input_shape,
    patch_embed_size=8,
    dropout_rate=0.0,
    drop_path_rate=0.0,
    grad_checkpointing=False,
    fusion_mode="none",
):
    return build_primus_clsreg(
        embed_dim=1584,
        eva_depth=32,
        eva_numheads=24,
        input_channels=input_channels,
        output_channels=output_channels,
        input_shape=input_shape,
        patch_embed_size=patch_embed_size,
        dropout_rate=dropout_rate,
        drop_path_rate=drop_path_rate,
        grad_checkpointing=grad_checkpointing,
        fusion_mode=fusion_mode,
    )
