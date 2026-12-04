import re
import torch.nn as nn
from asparagus.functional.tokens import spatial_to_tokens, tokens_to_spatial
from asparagus.modules.networks.components.eva import Eva
from asparagus.modules.networks.components.fusion import ChannelFusion
from asparagus.modules.networks.components.primus_decoders import (
    PrimusSegDecoderInterpolate,
    PrimusSegDecoderUpConv,
)
from gardening_tools.modules.networks.BaseNet import BaseNet
from gardening_tools.modules.networks.components.layers import LayerNormNd
from gardening_tools.modules.networks.components.transformer import PatchDecode, PatchEmbed
from gardening_tools.modules.networks.components.weight_init import InitWeights_He
from timm.layers import RotaryEmbeddingCat
from typing import Tuple


class PrimusSEG(BaseNet):
    def __init__(
        self,
        input_channels: int,
        embed_dim: int,
        patch_embed_size: Tuple[int, ...],
        num_classes: int,
        eva_depth: int = 24,
        eva_numheads: int = 16,
        input_shape: Tuple[int, ...] = None,
        head_norm=LayerNormNd,
        head_act=nn.GELU,
        num_register_tokens: int = 0,
        use_rot_pos_emb: bool = True,
        use_abs_pos_embed: bool = True,
        mlp_ratio=4 * 2 / 3,
        drop_path_rate=0,
        proj_drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        rope_impl=RotaryEmbeddingCat,
        rope_kwargs=None,
        init_values=None,
        scale_attn_inner=True,
        decoder_type: str = "patch",
        decoder_features: Tuple[int, ...] = (128, 64, 32),
        first_intermediate_idx: int = 2,
        skip_upsample_mode: str = "interpolate",
        n_conv_per_stage: int = 1,
        grad_checkpointing: bool = False,
        fusion_mode: str = "none",
        conv_stem_features=None,
    ):
        """
        Architecture as proposed in the Primus paper (https://arxiv.org/pdf/2503.01835)
        `Primus: Enforcing Attention Usage for 3D Medical Image Segmentation`

        consists of simple patch_embedding, a EVA ViT encoder with a few adatptations and a simple patch decoder.
        """
        assert input_shape is not None
        assert len(input_shape) == 3, "Currently only 3d is supported"
        assert all([j % i == 0 for i, j in zip(patch_embed_size, input_shape)])
        assert num_register_tokens == 0, "Register tokens > 0 is currently not supported in PrimusSEG"
        assert fusion_mode in ("none", "late"), f"Unknown fusion_mode: {fusion_mode}"

        super().__init__()

        embed_input_channels = input_channels

        self.fusion_mode = fusion_mode
        self.num_fusion_channels = input_channels if fusion_mode != "none" else None

        # Under late fusion one 1-channel stem and trunk are shared by all channels
        self.embed = PatchEmbed(patch_embed_size, embed_input_channels if fusion_mode == "none" else 1, embed_dim)
        self.embed.apply(InitWeights_He(1e-2))
        self.stem_weight_name = "embed.proj.weight"  # used during weight loading of pt for ft

        eva_kwargs = dict(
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
        self.encoder_eva = Eva(**eva_kwargs)
        self.encoder_eva.set_grad_checkpointing(grad_checkpointing)

        self.num_classes = num_classes
        self.decoder_type = decoder_type

        if decoder_type == "segdec":
            n_stages = len(decoder_features)
            self.intermediate_at = sorted(
                {
                    round(first_intermediate_idx + (eva_depth - first_intermediate_idx) * i / n_stages)
                    for i in range(n_stages + 1)
                }
            )
            if skip_upsample_mode == "interpolate":
                decoder = PrimusSegDecoderInterpolate
            elif skip_upsample_mode == "conv":
                decoder = PrimusSegDecoderUpConv
            else:
                raise ValueError(f"Unknown skip_upsample_mode: {skip_upsample_mode}")

            head_kwargs = dict(n_conv_per_stage=n_conv_per_stage)
            if decoder is PrimusSegDecoderUpConv:
                head_kwargs.update(
                    input_channels=input_channels,
                    conv_stem_features=conv_stem_features,
                )
            self.head = decoder(embed_dim, num_classes, decoder_features, **head_kwargs)
        elif decoder_type == "patch":
            self.intermediate_at = None
            self.head = PatchDecode(patch_embed_size, embed_dim, num_classes, norm=head_norm, activation=head_act)

        self.head_takes_raw = bool(conv_stem_features) and decoder_type == "segdec" and skip_upsample_mode == "conv"

        # Applied both SegDec and PatchDecode
        self.head.apply(InitWeights_He(1e-2))

        # One fusion per bottleneck and skip level, ordered [bottleneck, shallow skip, ..., deep skip]
        if fusion_mode == "late":
            n_fusion_points = len(self.intermediate_at) if self.intermediate_at is not None else 1
            self.decoder_fusion = nn.ModuleList([ChannelFusion(embed_dim, input_channels) for _ in range(n_fusion_points)])
            for fm in self.decoder_fusion:
                fm.apply(InitWeights_He(1e-2))
        else:
            self.decoder_fusion = None

    def forward(self, x):
        if self.fusion_mode == "none":
            x_raw = x
            x = self.embed(x)
            W, H, D = x.shape[2:]
            x = spatial_to_tokens(x)
            return self.decode(x, W, H, D, x_raw=x_raw)

        K = self.num_fusion_channels
        assert x.shape[1] == K, f"Expected {K} input channels for fusion_mode={self.fusion_mode!r}, got {x.shape[1]}"

        per_channel_features, per_channel_skips = [], []
        W = H = D = None
        for k in range(K):
            xk = self.embed(x[:, k : k + 1])
            if W is None:
                W, H, D = xk.shape[2:]
            xk = spatial_to_tokens(xk)
            if self.decoder_type == "segdec":
                feats_k, skips_k = self.encode(xk, return_at=self.intermediate_at[:-1])
            elif self.decoder_type == "patch":
                feats_k, skips_k = self.encode(xk), []
            else:
                raise ValueError(f"Unknown decoder type: {self.decoder_type}")
            per_channel_features.append(feats_k)
            per_channel_skips.append(skips_k)

        fused_features = self.decoder_fusion[0](per_channel_features)
        if self.decoder_type == "segdec":
            fused_skips = [
                self.decoder_fusion[i + 1]([per_channel_skips[k][i] for k in range(K)])
                for i in range(len(per_channel_skips[0]))
            ]
            if self.head_takes_raw:
                return self.head(fused_features, fused_skips, shape=(W, H, D), x_raw=x)
            return self.head(fused_features, fused_skips, shape=(W, H, D))
        return self.head(tokens_to_spatial(fused_features, W=W, H=H, D=D))

    def decode(self, x, W, H, D, x_raw=None):
        if self.decoder_type == "segdec":
            features, skips = self.encode(x, return_at=self.intermediate_at[:-1])
            if self.head_takes_raw:
                return self.head(features, skips, shape=(W, H, D), x_raw=x_raw)
            return self.head(features, skips, shape=(W, H, D))
        if self.decoder_type == "patch":
            features = self.encode(x)
            return self.head(tokens_to_spatial(features, W=W, H=H, D=D))
        else:
            raise ValueError(f"Unknown decoder type: {self.decoder_type}")

    def encode(self, x, return_at=None):
        x, _, intermediates = self.encoder_eva.forward_features(x, return_at=return_at)
        if return_at is not None:
            return x, intermediates
        return x

    @property
    # Used by layer-wise lr decay
    def num_layers(self) -> int:
        return len(self.encoder_eva.blocks) + 2

    # Used by layer-wise lr decay. Randomly initialised modules get the top layer id.
    def get_layer_id(self, param_name: str) -> int:
        if param_name.startswith(("head", "decoder_fusion")):
            return self.num_layers
        if param_name.startswith(("embed", "register_tokens")):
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
        if param_name.startswith("decoder_fusion"):
            return "decoder_fusion"
        if param_name.startswith("head"):
            return "decoder"
        return "encoder"

    def no_weight_decay(self) -> set:
        return {"encoder_eva.pos_embed"}


# The widths match primus_cls.py and primus_mae.py
def build_primus_seg(
    embed_dim,
    eva_depth,
    eva_numheads,
    input_channels,
    output_channels,
    patch_size,
    patch_embed_size,
    drop_path_rate,
    decoder_type,
    decoder_features,
    first_intermediate_idx,
    skip_upsample_mode,
    n_conv_per_stage,
    grad_checkpointing,
    fusion_mode,
    conv_stem_features,
):
    return PrimusSEG(
        input_channels=input_channels,
        embed_dim=embed_dim,
        patch_embed_size=(patch_embed_size,) * len(patch_size),
        num_classes=output_channels,
        eva_depth=eva_depth,
        eva_numheads=eva_numheads,
        input_shape=patch_size,
        drop_path_rate=drop_path_rate,
        scale_attn_inner=True,
        init_values=0.1,
        decoder_type=decoder_type,
        decoder_features=decoder_features,
        first_intermediate_idx=first_intermediate_idx,
        skip_upsample_mode=skip_upsample_mode,
        n_conv_per_stage=n_conv_per_stage,
        grad_checkpointing=grad_checkpointing,
        fusion_mode=fusion_mode,
        conv_stem_features=conv_stem_features,
    )


def primus_seg_s(
    input_channels,
    output_channels,
    patch_size,
    patch_embed_size=8,
    drop_path_rate=0.0,
    decoder_type="patch",
    decoder_features=(128, 64, 32),
    first_intermediate_idx=2,
    skip_upsample_mode="interpolate",
    n_conv_per_stage=1,
    grad_checkpointing=False,
    fusion_mode="none",
    conv_stem_features=None,
):
    return build_primus_seg(
        embed_dim=396,
        eva_depth=12,
        eva_numheads=6,
        input_channels=input_channels,
        output_channels=output_channels,
        patch_size=patch_size,
        patch_embed_size=patch_embed_size,
        drop_path_rate=drop_path_rate,
        decoder_type=decoder_type,
        decoder_features=decoder_features,
        first_intermediate_idx=first_intermediate_idx,
        skip_upsample_mode=skip_upsample_mode,
        n_conv_per_stage=n_conv_per_stage,
        grad_checkpointing=grad_checkpointing,
        fusion_mode=fusion_mode,
        conv_stem_features=conv_stem_features,
    )


def primus_seg_b(
    input_channels,
    output_channels,
    patch_size,
    patch_embed_size=8,
    drop_path_rate=0.0,
    decoder_type="patch",
    decoder_features=(128, 64, 32),
    first_intermediate_idx=2,
    skip_upsample_mode="interpolate",
    n_conv_per_stage=1,
    grad_checkpointing=False,
    fusion_mode="none",
    conv_stem_features=None,
):
    return build_primus_seg(
        embed_dim=792,
        eva_depth=12,
        eva_numheads=12,
        input_channels=input_channels,
        output_channels=output_channels,
        patch_size=patch_size,
        patch_embed_size=patch_embed_size,
        drop_path_rate=drop_path_rate,
        decoder_type=decoder_type,
        decoder_features=decoder_features,
        first_intermediate_idx=first_intermediate_idx,
        skip_upsample_mode=skip_upsample_mode,
        n_conv_per_stage=n_conv_per_stage,
        grad_checkpointing=grad_checkpointing,
        fusion_mode=fusion_mode,
        conv_stem_features=conv_stem_features,
    )


def primus_seg_m(
    input_channels,
    output_channels,
    patch_size,
    patch_embed_size=8,
    drop_path_rate=0.0,
    decoder_type="patch",
    decoder_features=(128, 64, 32),
    first_intermediate_idx=2,
    skip_upsample_mode="interpolate",
    n_conv_per_stage=1,
    grad_checkpointing=False,
    fusion_mode="none",
    conv_stem_features=None,
):
    return build_primus_seg(
        embed_dim=864,
        eva_depth=16,
        eva_numheads=12,
        input_channels=input_channels,
        output_channels=output_channels,
        patch_size=patch_size,
        patch_embed_size=patch_embed_size,
        drop_path_rate=drop_path_rate,
        decoder_type=decoder_type,
        decoder_features=decoder_features,
        first_intermediate_idx=first_intermediate_idx,
        skip_upsample_mode=skip_upsample_mode,
        n_conv_per_stage=n_conv_per_stage,
        grad_checkpointing=grad_checkpointing,
        fusion_mode=fusion_mode,
        conv_stem_features=conv_stem_features,
    )


def primus_seg_l(
    input_channels,
    output_channels,
    patch_size,
    patch_embed_size=8,
    drop_path_rate=0.0,
    decoder_type="patch",
    decoder_features=(128, 64, 32),
    first_intermediate_idx=2,
    skip_upsample_mode="interpolate",
    n_conv_per_stage=1,
    grad_checkpointing=False,
    fusion_mode="none",
    conv_stem_features=None,
):
    return build_primus_seg(
        embed_dim=1056,
        eva_depth=24,
        eva_numheads=16,
        input_channels=input_channels,
        output_channels=output_channels,
        patch_size=patch_size,
        patch_embed_size=patch_embed_size,
        drop_path_rate=drop_path_rate,
        decoder_type=decoder_type,
        decoder_features=decoder_features,
        first_intermediate_idx=first_intermediate_idx,
        skip_upsample_mode=skip_upsample_mode,
        n_conv_per_stage=n_conv_per_stage,
        grad_checkpointing=grad_checkpointing,
        fusion_mode=fusion_mode,
        conv_stem_features=conv_stem_features,
    )


def primus_seg_h(
    input_channels,
    output_channels,
    patch_size,
    patch_embed_size=8,
    drop_path_rate=0.0,
    decoder_type="patch",
    decoder_features=(128, 64, 32),
    first_intermediate_idx=2,
    skip_upsample_mode="interpolate",
    n_conv_per_stage=1,
    grad_checkpointing=False,
    fusion_mode="none",
    conv_stem_features=None,
):
    return build_primus_seg(
        embed_dim=1248,
        eva_depth=32,
        eva_numheads=16,
        input_channels=input_channels,
        output_channels=output_channels,
        patch_size=patch_size,
        patch_embed_size=patch_embed_size,
        drop_path_rate=drop_path_rate,
        decoder_type=decoder_type,
        decoder_features=decoder_features,
        first_intermediate_idx=first_intermediate_idx,
        skip_upsample_mode=skip_upsample_mode,
        n_conv_per_stage=n_conv_per_stage,
        grad_checkpointing=grad_checkpointing,
        fusion_mode=fusion_mode,
        conv_stem_features=conv_stem_features,
    )


def primus_seg_g(
    input_channels,
    output_channels,
    patch_size,
    patch_embed_size=8,
    drop_path_rate=0.0,
    decoder_type="patch",
    decoder_features=(128, 64, 32),
    first_intermediate_idx=2,
    skip_upsample_mode="interpolate",
    n_conv_per_stage=1,
    grad_checkpointing=False,
    fusion_mode="none",
    conv_stem_features=None,
):
    return build_primus_seg(
        embed_dim=1584,
        eva_depth=32,
        eva_numheads=24,
        input_channels=input_channels,
        output_channels=output_channels,
        patch_size=patch_size,
        patch_embed_size=patch_embed_size,
        drop_path_rate=drop_path_rate,
        decoder_type=decoder_type,
        decoder_features=decoder_features,
        first_intermediate_idx=first_intermediate_idx,
        skip_upsample_mode=skip_upsample_mode,
        n_conv_per_stage=n_conv_per_stage,
        grad_checkpointing=grad_checkpointing,
        fusion_mode=fusion_mode,
        conv_stem_features=conv_stem_features,
    )


def primus_seg_debug(input_channels, output_channels, patch_size=(32, 32, 32)):
    return PrimusSEG(
        input_channels=input_channels,
        embed_dim=24,
        patch_embed_size=(8, 8, 8),
        num_classes=output_channels,
        eva_depth=4,
        eva_numheads=4,
        input_shape=patch_size,
    )


if __name__ == "__main__":
    net = primus_seg_s(1, 1, (64, 64, 64))
