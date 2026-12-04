import logging
import torch
import torch.nn as nn
from asparagus.modules.networks.components.blocks import ResidualBlock
from asparagus.modules.networks.components.encoders import ResidualUNetEncoder
from asparagus.modules.networks.components.fusion import ChannelFusion, ConcatFusion
from gardening_tools.modules.networks.BaseNet import BaseNet
from gardening_tools.modules.networks.components.blocks import MultiLayerConvDropoutNormNonlin
from gardening_tools.modules.networks.components.decoders import ResidualUNetDecoder
from gardening_tools.modules.networks.components.heads import ClsRegHead
from typing import List, Tuple, Type, Union


class ResidualEncoderUNet(BaseNet):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        dimensions: str,
        kernel_size: int,
        stride: int,
        features_per_stage: list,
        n_blocks_per_stage: Union[int, List[int], Tuple[int, ...]],
        n_conv_per_stage_decoder: Union[int, Tuple[int, ...], List[int]],
        conv_bias: bool = True,
        deep_supervision: bool = False,
        encoder_basic_block: Type[ResidualBlock] = ResidualBlock,
        decoder_basic_block: Type[MultiLayerConvDropoutNormNonlin] = MultiLayerConvDropoutNormNonlin,
        norm_op_kwargs={"eps": 1e-05, "affine": True},
        dropout_op=None,
        dropout_op_kwargs=None,
        nonlin=torch.nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        use_skip_connections: bool = True,
        drop_path_rate: float = 0.0,
        fusion_mode: str = "none",
    ):
        super().__init__()
        assert fusion_mode in ("none", "late"), f"Unknown fusion_mode: {fusion_mode}"

        if dimensions == "2D":
            conv_op = nn.Conv2d
            norm_op = nn.InstanceNorm2d
            upsample_op = torch.nn.ConvTranspose2d
            pool_op = nn.AvgPool2d
        elif dimensions == "3D":
            conv_op = nn.Conv3d
            norm_op = nn.InstanceNorm3d
            upsample_op = torch.nn.ConvTranspose3d
            pool_op = nn.AvgPool3d
        else:
            logging.warn("Uuh, dimensions not in ['2D', '3D']")

        self.num_classes = output_channels
        self.input_channels = input_channels
        self.fusion_mode = fusion_mode

        # Used by SelfSupervisedModule; only PrimusMAE masks internally
        self.model_will_mask = False
        self.patch_level_loss = False
        self.norm_pix_loss = False

        self.stem_weight_name = "encoder.stem.conv1.conv.weight"

        self.encoder = ResidualUNetEncoder(
            input_channels=1 if fusion_mode == "late" else input_channels,
            features_per_stage=features_per_stage,
            conv_op=conv_op,
            kernel_size=kernel_size,
            stride=stride,
            n_blocks_per_stage=n_blocks_per_stage,
            conv_bias=conv_bias,
            norm_op=norm_op,
            norm_op_kwargs=norm_op_kwargs,
            dropout_op=dropout_op,
            dropout_op_kwargs=dropout_op_kwargs,
            nonlin=nonlin,
            nonlin_kwargs=nonlin_kwargs,
            block=encoder_basic_block,
            pool_op=pool_op,
            drop_path_rate=drop_path_rate,
        )
        self.decoder = ResidualUNetDecoder(
            output_channels=output_channels,
            features_per_stage=features_per_stage[::-1],
            n_conv_per_stage=n_conv_per_stage_decoder,
            basic_block=decoder_basic_block,
            deep_supervision=deep_supervision,
            conv_op=conv_op,
            conv_kwargs={
                "kernel_size": kernel_size,
                "bias": conv_bias,
            },
            stride_for_transpose_conv=stride,
            upsample_op=upsample_op,
            norm_op=norm_op,
            norm_op_kwargs=norm_op_kwargs,
            nonlin=nonlin,
            nonlin_kwargs=nonlin_kwargs,
            use_skip_connections=use_skip_connections,
        )

        if fusion_mode == "late":
            # The "decoder" prefix puts these randomly initialised layers in the decoder param group
            self.decoder_fusion = nn.ModuleList(
                ChannelFusion(features, input_channels, channel_dim=1) for features in features_per_stage
            )
        else:
            self.decoder_fusion = None

    def encode(self, x):
        if self.fusion_mode == "none":
            return self.encoder(x)

        k = x.shape[1]
        assert k == self.input_channels, f"Expected {self.input_channels} modalities, got {k}"
        per_modality = [self.encoder(x[:, i : i + 1]) for i in range(k)]
        fused = []
        for level, fusion in enumerate(self.decoder_fusion):
            fused.append(fusion([skips[level] for skips in per_modality]))
        return fused

    def forward(self, x):
        skips = self.encode(x)
        return self.decoder(skips)

    def forward_with_features(self, x):
        skips = self.encode(x)
        output = self.decoder(skips)
        return output, skips[-1]


class ResidualEncoderUNetCLSREG(BaseNet):
    """Classification/regression network over a ResEnc encoder.

    Under fusion_mode="concat" each modality goes through a shared 1-channel encoder and the
    deepest features are stacked on channels before the ClsRegHead.
    """

    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        dimensions: str,
        kernel_size: int,
        stride: int,
        features_per_stage: list,
        n_blocks_per_stage: Union[int, List[int], Tuple[int, ...]],
        conv_bias: bool = True,
        encoder_basic_block: Type[ResidualBlock] = ResidualBlock,
        decoder: nn.Module = ClsRegHead,
        norm_op_kwargs={"eps": 1e-05, "affine": True},
        dropout_op=None,
        dropout_op_kwargs=None,
        nonlin=torch.nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        fusion_mode: str = "none",
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        assert fusion_mode in ("none", "concat"), f"Unknown fusion_mode: {fusion_mode}"

        # Extract dropout rates from kwargs
        if dropout_op_kwargs is None:
            dropout_op_kwargs = {}

        encoder_dropout_rate = dropout_op_kwargs.get("encoder_dropout_rate", 0.0)
        decoder_dropout_rate = dropout_op_kwargs.get("decoder_dropout_rate", 0.0)
        inplace = dropout_op_kwargs.get("inplace", True)

        if dimensions == "2D":
            conv_op = nn.Conv2d
            norm_op = nn.InstanceNorm2d
            pool_op = nn.MaxPool2d
            clsreg_pool_op = nn.AdaptiveAvgPool2d
            if encoder_dropout_rate > 0.0:
                dropout_op = nn.Dropout2d
        elif dimensions == "3D":
            conv_op = nn.Conv3d
            norm_op = nn.InstanceNorm3d
            pool_op = nn.MaxPool3d
            clsreg_pool_op = nn.AdaptiveAvgPool3d
            if encoder_dropout_rate > 0.0:
                dropout_op = nn.Dropout3d
        else:
            logging.warning("Uuh, dimensions not in ['2D', '3D']")

        self.num_classes = output_channels
        self.input_channels = input_channels
        self.embed_dim = features_per_stage[-1]
        self.fusion_mode = fusion_mode

        self.encoder = ResidualUNetEncoder(
            input_channels=1 if fusion_mode == "concat" else input_channels,
            features_per_stage=features_per_stage,
            conv_op=conv_op,
            kernel_size=kernel_size,
            stride=stride,
            n_blocks_per_stage=n_blocks_per_stage,
            conv_bias=conv_bias,
            norm_op=norm_op,
            norm_op_kwargs=norm_op_kwargs,
            dropout_op=dropout_op,
            dropout_op_kwargs={"p": encoder_dropout_rate, "inplace": inplace},
            nonlin=nonlin,
            nonlin_kwargs=nonlin_kwargs,
            block=encoder_basic_block,
            pool_op=pool_op,
            drop_path_rate=drop_path_rate,
        )

        self.fusion = ConcatFusion(self.embed_dim, input_channels) if fusion_mode == "concat" else None
        self.feature_dim = self.fusion.fused_dim if self.fusion is not None else self.embed_dim

        self.decoder = decoder(
            pool_op=clsreg_pool_op,
            input_channels=self.feature_dim,
            output_channels=output_channels,
            dropout_rate=decoder_dropout_rate,
        )

    def encode_features(self, x):
        """Per-modality features before fusion: (B, K, *vol) -> (B, K, C, *grid)."""
        if self.fusion_mode == "none":
            raise ValueError("encode_features needs fusion_mode='concat'")
        B, K = x.shape[:2]
        assert K == self.input_channels, f"Expected {self.input_channels} modalities, got {K}"
        deepest = self.encoder(x.reshape(B * K, 1, *x.shape[2:]))[-1]
        return deepest.reshape(B, K, *deepest.shape[1:])

    def encode(self, x):
        if self.fusion_mode == "none":
            return self.encoder(x)

        # Only the deepest skip is read by the head, so only it is fused
        return [self.fusion(self.encode_features(x))]

    def forward(self, x):
        skips = self.encode(x)
        return self.decoder(skips)

    def forward_with_features(self, x):
        skips = self.encode(x)
        output = self.decoder(skips)
        return output, skips[-1]

    def freeze_backbone(self):
        """Freeze the encoder backbone for linear probing."""
        for param in self.encoder.parameters():
            param.requires_grad = False
        self.encoder.eval()


# Encoder 29M parameters
# Full model 42M parameters
# This is the "classic" unet, but with residual encoder blocks
def resenc_unet_s(
    dimensions,
    input_channels,
    output_channels,
    deep_supervision=False,
    drop_path_rate: float = 0.0,
    fusion_mode: str = "none",
):
    return ResidualEncoderUNet(
        dimensions=dimensions,
        input_channels=input_channels,
        output_channels=output_channels,
        features_per_stage=(32, 64, 128, 256, 320, 320),
        stride=2,
        kernel_size=3,
        n_blocks_per_stage=(2, 2, 2, 2, 2, 2),
        n_conv_per_stage_decoder=(1, 1, 1, 1, 1),
        deep_supervision=deep_supervision,
        drop_path_rate=drop_path_rate,
        fusion_mode=fusion_mode,
    )


# Encoder 90M parameters
# Full model 102M parameters
def resenc_unet_b(
    dimensions,
    input_channels,
    output_channels,
    deep_supervision=False,
    use_skip_connections=True,
    drop_path_rate: float = 0.0,
    fusion_mode: str = "none",
):
    return ResidualEncoderUNet(
        dimensions=dimensions,
        input_channels=input_channels,
        output_channels=output_channels,
        features_per_stage=(32, 64, 128, 256, 320, 320),
        stride=2,
        kernel_size=3,
        n_blocks_per_stage=(1, 3, 4, 6, 6, 6),
        n_conv_per_stage_decoder=(1, 1, 1, 1, 1),
        deep_supervision=deep_supervision,
        use_skip_connections=use_skip_connections,
        drop_path_rate=drop_path_rate,
        fusion_mode=fusion_mode,
    )


# Encoder 90M parameters
# Full model - 90.3 M    Total params
def resenc_unet_b_clsreg(
    input_channels: int = 1,
    output_channels: int = 1,
    dimensions: str = "3D",
    dropout_op_kwargs: dict = None,
    fusion_mode: str = "none",
    drop_path_rate: float = 0.0,
):
    return ResidualEncoderUNetCLSREG(
        dimensions=dimensions,
        input_channels=input_channels,
        output_channels=output_channels,
        features_per_stage=(32, 64, 128, 256, 320, 320),
        stride=2,
        kernel_size=3,
        n_blocks_per_stage=(1, 3, 4, 6, 6, 6),
        dropout_op_kwargs=dropout_op_kwargs,
        fusion_mode=fusion_mode,
        drop_path_rate=drop_path_rate,
    )


# Encoder 345M parameters
# Full model 391M parameters
def resenc_unet_l(
    dimensions,
    input_channels,
    output_channels,
    deep_supervision=False,
    use_skip_connections=True,
    drop_path_rate: float = 0.0,
    fusion_mode: str = "none",
):
    return ResidualEncoderUNet(
        dimensions=dimensions,
        input_channels=input_channels,
        output_channels=output_channels,
        features_per_stage=(64, 128, 256, 512, 620, 620),
        stride=2,
        kernel_size=3,
        n_blocks_per_stage=(1, 3, 4, 6, 6, 6),
        n_conv_per_stage_decoder=(1, 1, 1, 1, 1),
        deep_supervision=deep_supervision,
        use_skip_connections=use_skip_connections,
        drop_path_rate=drop_path_rate,
        fusion_mode=fusion_mode,
    )


def resenc_unet_l_clsreg(
    input_channels: int = 1,
    output_channels: int = 1,
    dimensions: str = "3D",
    dropout_op_kwargs: dict = None,
    fusion_mode: str = "none",
    drop_path_rate: float = 0.0,
):
    return ResidualEncoderUNetCLSREG(
        dimensions=dimensions,
        input_channels=input_channels,
        output_channels=output_channels,
        features_per_stage=(64, 128, 256, 512, 620, 620),
        stride=2,
        kernel_size=3,
        n_blocks_per_stage=(1, 3, 4, 6, 6, 6),
        dropout_op_kwargs=dropout_op_kwargs,
        fusion_mode=fusion_mode,
        drop_path_rate=drop_path_rate,
    )


# Encoder 602M parameters
# Full model 662M parameters
def resenc_unet_h(
    dimensions,
    input_channels,
    output_channels,
    deep_supervision=False,
    use_skip_connections=True,
    drop_path_rate: float = 0.0,
    fusion_mode: str = "none",
):
    return ResidualEncoderUNet(
        dimensions=dimensions,
        input_channels=input_channels,
        output_channels=output_channels,
        features_per_stage=(64, 128, 256, 512, 768, 768),
        stride=2,
        kernel_size=3,
        n_blocks_per_stage=(1, 3, 4, 6, 8, 8),
        n_conv_per_stage_decoder=(1, 1, 1, 1, 1),
        deep_supervision=deep_supervision,
        use_skip_connections=use_skip_connections,
        drop_path_rate=drop_path_rate,
        fusion_mode=fusion_mode,
    )


def resenc_unet_h_clsreg(
    input_channels: int = 1,
    output_channels: int = 1,
    dimensions: str = "3D",
    dropout_op_kwargs: dict = None,
    fusion_mode: str = "none",
    drop_path_rate: float = 0.0,
):
    return ResidualEncoderUNetCLSREG(
        dimensions=dimensions,
        input_channels=input_channels,
        output_channels=output_channels,
        features_per_stage=(64, 128, 256, 512, 768, 768),
        stride=2,
        kernel_size=3,
        n_blocks_per_stage=(1, 3, 4, 6, 8, 8),
        dropout_op_kwargs=dropout_op_kwargs,
        fusion_mode=fusion_mode,
        drop_path_rate=drop_path_rate,
    )


# Encoder 989M parameters
# Full model 1079M parameters
def resenc_unet_g(
    dimensions,
    input_channels,
    output_channels,
    deep_supervision=False,
    use_skip_connections=True,
    drop_path_rate: float = 0.0,
    fusion_mode: str = "none",
):
    return ResidualEncoderUNet(
        dimensions=dimensions,
        input_channels=input_channels,
        output_channels=output_channels,
        features_per_stage=(64, 128, 256, 512, 1024, 1024),
        stride=2,
        kernel_size=3,
        n_blocks_per_stage=(1, 3, 4, 6, 8, 8),
        n_conv_per_stage_decoder=(1, 1, 1, 1, 1),
        deep_supervision=deep_supervision,
        use_skip_connections=use_skip_connections,
        drop_path_rate=drop_path_rate,
        fusion_mode=fusion_mode,
    )


def resenc_unet_g_clsreg(
    input_channels: int = 1,
    output_channels: int = 1,
    dimensions: str = "3D",
    dropout_op_kwargs: dict = None,
    fusion_mode: str = "none",
    drop_path_rate: float = 0.0,
):
    return ResidualEncoderUNetCLSREG(
        dimensions=dimensions,
        input_channels=input_channels,
        output_channels=output_channels,
        features_per_stage=(64, 128, 256, 512, 1024, 1024),
        stride=2,
        kernel_size=3,
        n_blocks_per_stage=(1, 3, 4, 6, 8, 8),
        dropout_op_kwargs=dropout_op_kwargs,
        fusion_mode=fusion_mode,
        drop_path_rate=drop_path_rate,
    )


def resenc_unet_debug(
    dimensions,
    input_channels,
    output_channels,
    deep_supervision=False,
):
    return ResidualEncoderUNet(
        dimensions=dimensions,
        input_channels=input_channels,
        output_channels=output_channels,
        features_per_stage=(4, 8, 4, 4),
        stride=2,
        kernel_size=3,
        n_blocks_per_stage=(1, 1, 1, 1),
        n_conv_per_stage_decoder=(1, 1, 1),
        deep_supervision=deep_supervision,
    )
