"""Attention-gated residual 3D U-Net backbone."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from models.attention_modules import AttentionGate3D
from models.film_conditioning import FiLMLayer

RES_BLOCK_TYPES = ("dense", "bottleneck")


def _validate_res_block_args(res_block_type: str, kernel_size: int, bottleneck_ratio: int) -> None:
    if res_block_type not in RES_BLOCK_TYPES:
        raise ValueError(f"Unsupported res_block_type={res_block_type!r}; expected one of {RES_BLOCK_TYPES}")
    if kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer; got {kernel_size}")
    if bottleneck_ratio < 2:
        raise ValueError(f"bottleneck_ratio must be >= 2; got {bottleneck_ratio}")


def make_res_block(
    channels: int,
    *,
    res_block_type: str = "dense",
    kernel_size: int = 3,
    bottleneck_ratio: int = 4,
) -> nn.Module:
    """Build a residual body; default dense k=3 matches the original 160M model."""
    _validate_res_block_args(res_block_type, kernel_size, bottleneck_ratio)
    if res_block_type == "dense":
        return ResBlock3D(channels, kernel_size=kernel_size)
    return BottleneckResBlock3D(channels, kernel_size=kernel_size, ratio=bottleneck_ratio)


class ResBlock3D(nn.Module):
    """Two normalized 3D convolutions with a residual connection."""

    def __init__(self, channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer; got {kernel_size}")
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size, padding=padding, bias=False),
            nn.InstanceNorm3d(channels, affine=True), nn.PReLU(channels),
            nn.Conv3d(channels, channels, kernel_size, padding=padding, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
        )
        self.act = nn.PReLU(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class BottleneckResBlock3D(nn.Module):
    """Two bottleneck stacks (1x1 → k×k×k → 1x1) with a residual connection.

    mid channels = max(channels // ratio, 1). With ratio=4 this is the ramping
    block used by the ~32.5M paper-small experiment (k=5, b=64, n_bot=4).
    """

    def __init__(self, channels: int, kernel_size: int = 5, ratio: int = 4) -> None:
        super().__init__()
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be a positive odd integer; got {kernel_size}")
        if ratio < 2:
            raise ValueError(f"ratio must be >= 2; got {ratio}")
        mid = max(channels // ratio, 1)
        pad = kernel_size // 2

        def _stack() -> nn.Sequential:
            return nn.Sequential(
                nn.Conv3d(channels, mid, kernel_size=1, bias=False),
                nn.InstanceNorm3d(mid, affine=True),
                nn.PReLU(mid),
                nn.Conv3d(mid, mid, kernel_size, padding=pad, bias=False),
                nn.InstanceNorm3d(mid, affine=True),
                nn.PReLU(mid),
                nn.Conv3d(mid, channels, kernel_size=1, bias=False),
                nn.InstanceNorm3d(channels, affine=True),
            )

        # Two stacks mirror the two full convs in ResBlock3D.
        self.block = nn.Sequential(_stack(), _stack())
        self.act = nn.PReLU(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class ResDoubleConv(nn.Module):
    """Project channels when required, then apply two residual blocks."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        res_block_type: str = "dense",
        kernel_size: int = 3,
        bottleneck_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.proj = (
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)
            if in_channels != out_channels else nn.Identity()
        )
        self.res1 = make_res_block(
            out_channels,
            res_block_type=res_block_type,
            kernel_size=kernel_size,
            bottleneck_ratio=bottleneck_ratio,
        )
        self.res2 = make_res_block(
            out_channels,
            res_block_type=res_block_type,
            kernel_size=kernel_size,
            bottleneck_ratio=bottleneck_ratio,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        return self.res2(self.res1(x))


class Down(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        res_block_type: str = "dense",
        kernel_size: int = 3,
        bottleneck_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool3d(2),
            ResDoubleConv(
                in_channels,
                out_channels,
                res_block_type=res_block_type,
                kernel_size=kernel_size,
                bottleneck_ratio=bottleneck_ratio,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool_conv(x)


class Up(nn.Module):
    def __init__(
        self,
        decoder_channels: int,
        out_channels: int,
        skip_channels: int,
        *,
        res_block_type: str = "dense",
        kernel_size: int = 3,
        bottleneck_ratio: int = 4,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=True)
        self.use_attention = use_attention
        if use_attention:
            self.attention = AttentionGate3D(decoder_channels, skip_channels, max(skip_channels // 2, 1))
        self.conv = ResDoubleConv(
            decoder_channels + skip_channels,
            out_channels,
            res_block_type=res_block_type,
            kernel_size=kernel_size,
            bottleneck_ratio=bottleneck_ratio,
        )

    def forward(self, decoder: torch.Tensor, encoder: torch.Tensor) -> torch.Tensor:
        decoder = self.up(decoder)
        differences = [encoder.size(i) - decoder.size(i) for i in (2, 3, 4)]
        decoder = F.pad(
            decoder,
            [differences[2] // 2, differences[2] - differences[2] // 2,
             differences[1] // 2, differences[1] - differences[1] // 2,
             differences[0] // 2, differences[0] - differences[0] // 2],
        )
        if self.use_attention:
            skip = self.attention(decoder, encoder)
        else:
            skip = encoder
        return self.conv(torch.cat([skip, decoder], dim=1))


class AttentionResUNet3D(nn.Module):
    """Four-level residual U-Net with attention gates and bottleneck FiLM."""

    def __init__(
        self,
        in_channels: int = 6,
        out_channels: int = 1,
        base_channels: int = 64,
        n_bottleneck_blocks: int = 8,
        film_dim: int = 16,
        output_act: str = "identity",
        use_checkpoint: bool = False,
        res_block_type: str = "dense",
        kernel_size: int = 3,
        bottleneck_ratio: int = 4,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        _validate_res_block_args(res_block_type, kernel_size, bottleneck_ratio)
        b = base_channels
        block_kwargs = dict(
            res_block_type=res_block_type,
            kernel_size=kernel_size,
            bottleneck_ratio=bottleneck_ratio,
        )
        self.use_checkpoint = use_checkpoint
        self.inc = ResDoubleConv(in_channels, b, **block_kwargs)
        self.down1 = Down(b, 2 * b, **block_kwargs)
        self.down2 = Down(2 * b, 4 * b, **block_kwargs)
        self.down3 = Down(4 * b, 8 * b, **block_kwargs)
        self.bottleneck = nn.Sequential(
            *[make_res_block(8 * b, **block_kwargs) for _ in range(n_bottleneck_blocks)]
        )
        self.film = FiLMLayer(film_dim, 8 * b) if film_dim > 0 else None
        self.up1 = Up(8 * b, 4 * b, 4 * b, use_attention=use_attention, **block_kwargs)
        self.up2 = Up(4 * b, 2 * b, 2 * b, use_attention=use_attention, **block_kwargs)
        self.up3 = Up(2 * b, b, b, use_attention=use_attention, **block_kwargs)
        self.outc = nn.Conv3d(b, out_channels, kernel_size=1)
        activations = {
            "identity": nn.Identity(), "relu": nn.ReLU(),
            "softplus1": nn.Softplus(beta=1), "softplus5": nn.Softplus(beta=5),
        }
        if output_act not in activations:
            raise ValueError(f"Unsupported output activation: {output_act}")
        self.last_act = activations[output_act]

    def _cp(self, fn, *args):
        if self.use_checkpoint and self.training:
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def forward(self, x: torch.Tensor, film_vec: torch.Tensor | None = None) -> torch.Tensor:
        x1 = self._cp(self.inc, x)
        x2 = self._cp(self.down1, x1)
        x3 = self._cp(self.down2, x2)
        x4 = self._cp(self.down3, x3)
        x4 = self._cp(self.bottleneck, x4)
        if self.film is not None and film_vec is not None:
            x4 = self.film(x4, film_vec)
        x = self._cp(self.up1, x4, x3)
        x = self._cp(self.up2, x, x2)
        x = self._cp(self.up3, x, x1)
        return self.last_act(self.outc(x))
