import torch
import torch.nn as nn
from gardening_tools.modules.networks.components import blocks
from timm.layers import DropPath
from torch.nn.modules.conv import _ConvNd
from torch.nn.modules.dropout import _DropoutNd
from typing import List, Tuple, Type, Union


class ResidualBlock(blocks.ResidualBlock):
    """gardening_tools' ResidualBlock with stochastic depth on the residual branch."""

    def __init__(
        self,
        conv_op: Type[_ConvNd],
        pool_op: Union[nn.AvgPool2d, nn.AvgPool3d],
        input_channels: int,
        output_channels: int,
        kernel_size: int,
        stride: int,
        conv_bias: bool = True,
        norm_op: Union[None, Type[nn.Module]] = None,
        norm_op_kwargs: dict = None,
        dropout_op: Union[None, Type[_DropoutNd]] = None,
        dropout_op_kwargs: dict = None,
        nonlin: Union[None, Type[torch.nn.Module]] = None,
        nonlin_kwargs: dict = None,
        drop_path_rate: float = 0.0,
    ):
        super().__init__(
            conv_op=conv_op,
            pool_op=pool_op,
            input_channels=input_channels,
            output_channels=output_channels,
            kernel_size=kernel_size,
            stride=stride,
            conv_bias=conv_bias,
            norm_op=norm_op,
            norm_op_kwargs=norm_op_kwargs,
            dropout_op=dropout_op,
            dropout_op_kwargs=dropout_op_kwargs,
            nonlin=nonlin,
            nonlin_kwargs=nonlin_kwargs,
        )
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

    def forward(self, x):
        residual = self.skip(x)
        out = self.conv2(self.conv1(x))
        out = self.drop_path(out) + residual
        return self.nonlin2(out)


class StackedResidualBlocks(nn.Module):
    """gardening_tools' StackedResidualBlocks with one drop path rate per block."""

    def __init__(
        self,
        n_blocks: int,
        conv_op: Type[_ConvNd],
        pool_op: Union[nn.AvgPool2d, nn.AvgPool3d],
        input_channels: int,
        output_channels: Union[int, List[int], Tuple[int, ...]],
        kernel_size: Union[int, List[int], Tuple[int, ...]],
        initial_stride: Union[int, List[int], Tuple[int, ...]],
        conv_bias: bool = False,
        norm_op: Union[None, Type[nn.Module]] = None,
        norm_op_kwargs: dict = None,
        dropout_op: Union[None, Type[_DropoutNd]] = None,
        dropout_op_kwargs: dict = None,
        nonlin: Union[None, Type[torch.nn.Module]] = None,
        nonlin_kwargs: dict = None,
        block: Type[ResidualBlock] = ResidualBlock,
        drop_path_rates: List[float] = None,
    ):
        super().__init__()
        if not isinstance(output_channels, (tuple, list)):
            output_channels = [output_channels] * n_blocks
        if drop_path_rates is None:
            drop_path_rates = [0.0] * n_blocks

        blocks = nn.Sequential(
            block(
                conv_op=conv_op,
                input_channels=input_channels,
                output_channels=output_channels[0],
                kernel_size=kernel_size,
                stride=initial_stride,
                conv_bias=conv_bias,
                norm_op=norm_op,
                norm_op_kwargs=norm_op_kwargs,
                dropout_op=dropout_op,
                dropout_op_kwargs=dropout_op_kwargs,
                nonlin=nonlin,
                nonlin_kwargs=nonlin_kwargs,
                pool_op=pool_op,
                drop_path_rate=drop_path_rates[0],
            ),
            *[
                block(
                    conv_op=conv_op,
                    input_channels=output_channels[n - 1],
                    output_channels=output_channels[n],
                    kernel_size=kernel_size,
                    stride=1,
                    conv_bias=conv_bias,
                    norm_op=norm_op,
                    norm_op_kwargs=norm_op_kwargs,
                    dropout_op=dropout_op,
                    dropout_op_kwargs=dropout_op_kwargs,
                    nonlin=nonlin,
                    nonlin_kwargs=nonlin_kwargs,
                    pool_op=pool_op,
                    drop_path_rate=drop_path_rates[n],
                )
                for n in range(1, n_blocks)
            ],
        )

        self.blocks = blocks
        self.output_channels = output_channels[-1]

    def forward(self, x):
        return self.blocks(x)
