import torch
import torch.nn as nn
import torch.nn.functional as F
from asparagus.functional.tokens import tokens_to_spatial
from gardening_tools.modules.networks.components.blocks import ConvDropoutNormNonlin
from typing import List, Optional, Tuple


def conv_block(first_ch: int, ch: int, n: int) -> nn.Module:
    """n 3x3x3 conv-instancenorm-leakyrelu layers, the first taking first_ch channels."""
    return nn.Sequential(
        *[
            ConvDropoutNormNonlin(
                first_ch if i == 0 else ch,
                ch,
                conv_op=nn.Conv3d,
                conv_kwargs={"kernel_size": 3, "stride": 1, "bias": True},
                norm_op=nn.InstanceNorm3d,
                norm_op_kwargs={"eps": 1e-5, "affine": True},
                dropout_op=None,
                dropout_op_kwargs=None,
                nonlin=nn.LeakyReLU,
                nonlin_kwargs={"negative_slope": 1e-2, "inplace": True},
            )
            for i in range(n)
        ]
    )


class PrimusSegDecoderInterpolate(nn.Module):
    """UNETR-style decoder for Primus that interpolates the skip tokens to each stage's size."""

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        decoder_features: Tuple[int, ...] = (256, 128, 64),
        n_conv_per_stage: int = 1,
    ):
        super().__init__()
        n_stages = len(decoder_features)

        self.bottleneck_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, decoder_features[0]),
        )

        in_chs = [decoder_features[0]] + list(decoder_features[:-1])
        self.upsamples = nn.ModuleList(
            [nn.ConvTranspose3d(in_chs[i], decoder_features[i], kernel_size=2, stride=2) for i in range(n_stages)]
        )

        self.projections = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, decoder_features[i])) for i in range(n_stages)]
        )

        self.convs = nn.ModuleList(
            [conv_block(2 * decoder_features[i], decoder_features[i], n=n_conv_per_stage) for i in range(n_stages)]
        )
        self.out_conv = nn.Conv3d(decoder_features[-1], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor, skips: List[torch.Tensor], shape: Tuple[int, int, int]) -> torch.Tensor:
        """Bottleneck tokens x and skip tokens (shallow to deep) on the (Wp, Hp, Dp) patch grid."""
        Wp, Hp, Dp = shape
        x = self.bottleneck_proj(x)
        x = tokens_to_spatial(x, W=Wp, H=Hp, D=Dp)

        skips = skips[::-1]

        for i in range(len(skips)):
            x = self.upsamples[i](x)
            s = skips[i]
            s = self.projections[i](s)
            s = tokens_to_spatial(s, W=Wp, H=Hp, D=Dp)
            s = F.interpolate(s, size=x.shape[2:], mode="trilinear", align_corners=False)

            x = self.convs[i](torch.cat([x, s], dim=1))

        return self.out_conv(x)


class RawInputConvStem(nn.Module):
    """Conv branch on the raw input that gives each decoder stage full-resolution features.

    `features` is in decoder stage order, coarsest first.
    """

    def __init__(self, input_channels: int, features: Tuple[int, ...]):
        super().__init__()
        blocks, in_ch = [], input_channels
        for i, ch in enumerate(reversed(features)):
            blocks.append(
                ConvDropoutNormNonlin(
                    in_ch,
                    ch,
                    conv_op=nn.Conv3d,
                    conv_kwargs={"kernel_size": 3, "stride": 1 if i == 0 else 2, "bias": True},
                    norm_op=nn.InstanceNorm3d,
                    norm_op_kwargs={"eps": 1e-5, "affine": True},
                    dropout_op=None,
                    dropout_op_kwargs=None,
                    nonlin=nn.LeakyReLU,
                    nonlin_kwargs={"negative_slope": 1e-2, "inplace": True},
                )
            )
            in_ch = ch
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x_raw: torch.Tensor) -> List[torch.Tensor]:
        outs, h = [], x_raw
        for blk in self.blocks:
            h = blk(h)
            outs.append(h)
        return outs[::-1]


class PrimusSegDecoderUpConv(nn.Module):
    """UNETR-style decoder for Primus that upsamples the skip tokens with transposed convs."""

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        decoder_features: Tuple[int, ...] = (256, 128, 64),
        n_conv_per_stage: int = 1,
        input_channels: int = 1,
        conv_stem_features: Optional[Tuple[int, ...]] = None,
    ):
        """conv_stem_features turns on the RawInputConvStem branch."""
        super().__init__()
        n_stages = len(decoder_features)

        self.bottleneck_proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, decoder_features[0]),
        )

        in_chs = [decoder_features[0]] + list(decoder_features[:-1])
        self.upsamples = nn.ModuleList(
            [nn.ConvTranspose3d(in_chs[i], decoder_features[i], kernel_size=2, stride=2) for i in range(n_stages)]
        )

        self.skip_upsamples = nn.ModuleList(
            [self.skip_upsample_block(embed_dim, decoder_features[i], i + 1) for i in range(n_stages)]
        )

        self.conv_stem = RawInputConvStem(input_channels, conv_stem_features) if conv_stem_features else None

        stem_ch = list(conv_stem_features) if conv_stem_features else [0] * n_stages
        assert len(stem_ch) == n_stages, "conv_stem_features must have one entry per decoder stage"

        self.convs = nn.ModuleList(
            [
                conv_block(2 * decoder_features[i] + stem_ch[i], decoder_features[i], n=n_conv_per_stage)
                for i in range(n_stages)
            ]
        )
        self.out_conv = nn.Conv3d(decoder_features[-1], num_classes, kernel_size=1)

    def skip_upsample_block(self, in_ch: int, out_ch: int, n_upsamples: int) -> nn.Module:
        layers = []
        for i in range(n_upsamples):
            layers.append(nn.ConvTranspose3d(in_ch if i == 0 else out_ch, out_ch, 2, stride=2))
            layers.append(conv_block(out_ch, out_ch, n=1))

        return nn.Sequential(*layers)

    def forward(
        self,
        x: torch.Tensor,
        skips: List[torch.Tensor],
        shape: Tuple[int, int, int],
        x_raw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Bottleneck tokens x and skip tokens (shallow to deep) on the (Wp, Hp, Dp) patch grid.

        x_raw is the network input, used only by the conv stem.
        """
        Wp, Hp, Dp = shape
        x = self.bottleneck_proj(x)
        x = tokens_to_spatial(x, W=Wp, H=Hp, D=Dp)

        skips = skips[::-1]

        if self.conv_stem is not None:
            assert x_raw is not None, "conv_stem is enabled but x_raw was not passed to the decoder"
            stem_feats = self.conv_stem(x_raw)
        else:
            stem_feats = None

        for i in range(len(skips)):
            x = self.upsamples[i](x)
            s = skips[i]
            s = tokens_to_spatial(s, W=Wp, H=Hp, D=Dp)
            s = self.skip_upsamples[i](s)

            parts = [x, s]
            if stem_feats is not None:
                parts.append(stem_feats[i])

            x = self.convs[i](torch.cat(parts, dim=1))

        return self.out_conv(x)
