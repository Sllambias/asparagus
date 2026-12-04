import torch
import torch.nn as nn
from asparagus.modules.networks.components.blocks import ResidualBlock, StackedResidualBlocks
from gardening_tools.modules.networks.components.blocks import MultiLayerConvDropoutNormNonlin
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.dropout import _DropoutNd
from typing import List, Tuple, Type, Union


class ResidualUNetEncoder(nn.Module):
    """gardening_tools' ResidualUNetEncoder with stochastic depth increasing linearly over the blocks."""

    def __init__(
        self,
        input_channels: int,
        features_per_stage: Union[int, List[int], Tuple[int, ...]],
        conv_op: Type[_ConvNd],
        pool_op: Union[nn.AvgPool2d, nn.AvgPool3d],
        kernel_size: int,
        stride: int,
        n_blocks_per_stage: Union[int, List[int], Tuple[int, ...]],
        conv_bias: bool = True,
        norm_op: Union[None, Type[nn.Module]] = None,
        norm_op_kwargs: dict = None,
        dropout_op: Union[None, Type[_DropoutNd]] = None,
        dropout_op_kwargs: dict = None,
        nonlin: Union[None, Type[torch.nn.Module]] = None,
        nonlin_kwargs: dict = None,
        block: Type[ResidualBlock] = ResidualBlock,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()

        stem_channels = features_per_stage[0]

        self.stem = MultiLayerConvDropoutNormNonlin(
            input_channels=input_channels,
            output_channels=stem_channels,
            num_layers=1,
            conv_op=conv_op,
            conv_kwargs={
                "kernel_size": kernel_size,
                "stride": 1,
                "bias": conv_bias,
            },
            norm_op=norm_op,
            norm_op_kwargs=norm_op_kwargs,
            dropout_op=dropout_op,
            dropout_op_kwargs=dropout_op_kwargs,
            nonlin=nonlin,
            nonlin_kwargs=nonlin_kwargs,
        )

        input_channels = stem_channels

        total_blocks = sum(n_blocks_per_stage)
        all_rates = [drop_path_rate * i / max(total_blocks - 1, 1) for i in range(total_blocks)]

        stages = []
        block_offset = 0
        for s in range(len(features_per_stage)):
            stage_rates = all_rates[block_offset : block_offset + n_blocks_per_stage[s]]
            stage = StackedResidualBlocks(
                n_blocks=n_blocks_per_stage[s],
                conv_op=conv_op,
                input_channels=input_channels,
                output_channels=features_per_stage[s],
                kernel_size=kernel_size,
                initial_stride=stride if s != 0 else 1,
                conv_bias=conv_bias,
                norm_op=norm_op,
                norm_op_kwargs=norm_op_kwargs,
                dropout_op=dropout_op,
                dropout_op_kwargs=dropout_op_kwargs,
                nonlin=nonlin,
                nonlin_kwargs=nonlin_kwargs,
                block=block,
                pool_op=pool_op,
                drop_path_rates=stage_rates,
            )
            block_offset += n_blocks_per_stage[s]

            stages.append(stage)
            input_channels = features_per_stage[s]

        self.stages = nn.Sequential(*stages)

    def forward(self, x):
        if self.stem is not None:
            x = self.stem(x)
        ret = []
        for s in self.stages:
            x = s(x)
            ret.append(x)
        return ret
