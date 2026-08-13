"""Attention modules used by the 3D Attention Res-U-Net."""
from __future__ import annotations

import torch
from torch import nn


class AttentionGate3D(nn.Module):
    """Filter an encoder skip feature map using the upsampled decoder context."""

    def __init__(self, F_g: int, F_l: int, F_int: int) -> None:
        super().__init__()
        self.W_g = nn.Conv3d(F_g, F_int, kernel_size=1, bias=False)
        self.W_x = nn.Conv3d(F_l, F_int, kernel_size=1, bias=False)
        self.psi = nn.Sequential(nn.Conv3d(F_int, 1, kernel_size=1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        alpha = self.psi(self.relu(self.W_g(g) + self.W_x(x)))
        return x * alpha


class SEBlock3D(nn.Module):
    """Optional squeeze-and-excitation channel attention for 3D features."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(channels, hidden),
            nn.ReLU(inplace=True), nn.Linear(hidden, channels), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.net(x)[..., None, None, None]
        return x * weights

