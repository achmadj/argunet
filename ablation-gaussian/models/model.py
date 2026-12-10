"""Top-level attention residual SAD model (option-B Gaussian ablation copy).

Delta vs canonical models/model.py:
  - GAUSSIAN_BG_CHANNEL: for a trailing constant background channel the
    normalized grid is kept at raw value 1.0 instead of being divided by a
    degenerate (clamped) std.  Mirrors the legacy VoxelProjection convention
    (safe_std[-1] = 1.0 on a zero-mean background).  No-op for SAD mode.
"""
from __future__ import annotations

import pathlib

import torch
from torch import nn

from models.attention_resunet import AttentionResUNet3D
from models.film_conditioning import CompositionEncoder

GAUSSIAN_BG_CHANNEL = -1  # index of the constant background channel (6ch mode)


class AttentionResUNetSADModel(nn.Module):
    """Six-channel SAD model with composition-conditioned residual U-Net."""

    def __init__(
        self, in_channels: int = 6, base_channels: int = 64,
        global_stats_path: str | None = None, norm_mode: str = "scale_only",
        output_act: str = "identity", use_checkpoint: bool = False,
        n_bottleneck_blocks: int = 8, film_dim: int = 16,
        res_block_type: str = "dense", kernel_size: int = 3, bottleneck_ratio: int = 4,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.norm_mode = norm_mode
        self.res_block_type = res_block_type
        self.kernel_size = kernel_size
        self.bottleneck_ratio = bottleneck_ratio
        self.use_attention = use_attention
        self.register_buffer("global_mean", torch.zeros(in_channels))
        self.register_buffer("global_std", torch.ones(in_channels))
        if global_stats_path is not None:
            stats = torch.load(pathlib.Path(global_stats_path), map_location="cpu", weights_only=True)
            mean = torch.as_tensor(stats["mean"]).flatten()
            std = torch.as_tensor(stats["std"]).flatten()
            if mean.numel() != in_channels or std.numel() != in_channels:
                raise ValueError(
                    f"Statistics contain {mean.numel()} channels; model requires {in_channels}."
                )
            self.global_mean.copy_(mean)
            self.global_std.copy_(std)
        self.comp_encoder = CompositionEncoder(film_dim=film_dim) if film_dim > 0 else None
        self.unet = AttentionResUNet3D(
            in_channels=in_channels, out_channels=1, base_channels=base_channels,
            n_bottleneck_blocks=n_bottleneck_blocks, film_dim=film_dim,
            output_act=output_act, use_checkpoint=use_checkpoint,
            res_block_type=res_block_type, kernel_size=kernel_size,
            bottleneck_ratio=bottleneck_ratio, use_attention=use_attention,
        )

    def forward(
        self, sad_grid: torch.Tensor, composition: torch.Tensor | None = None,
        grid_shape=None,
    ) -> torch.Tensor:
        if sad_grid.dim() == 3:
            sad_grid = sad_grid[None, None]
        elif sad_grid.dim() == 4:
            sad_grid = sad_grid[None]
        if sad_grid.dim() != 5:
            raise ValueError(f"Expected a 3D, 4D, or 5D SAD tensor; got {sad_grid.dim()}D.")
        if sad_grid.size(1) != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} SAD channels; got {sad_grid.size(1)}.")
        _, _, dx, dy, dz = sad_grid.shape
        grid = sad_grid
        if self.norm_mode == "scale_only":
            grid = grid / self.global_std.clamp(min=0.01)[None, :, None, None, None]
            if self.in_channels == 6:
                # Keep the constant background channel at raw value 1.0 instead
                # of dividing by a degenerate std.
                grid[:, GAUSSIAN_BG_CHANNEL] = 1.0
        elif self.norm_mode == "zscore":
            grid = (grid - grid.mean(dim=(2, 3, 4), keepdim=True)) / (
                grid.std(dim=(2, 3, 4), keepdim=True).clamp(min=1e-6)
            )
        px, py, pz = [((v + 7) // 8) * 8 for v in grid.shape[2:]]
        if (px, py, pz) != grid.shape[2:]:
            padded = grid.new_zeros((grid.size(0), grid.size(1), px, py, pz))
            padded[:, :, : grid.shape[2], : grid.shape[3], : grid.shape[4]] = grid
            grid = padded
        film_vec = self.comp_encoder(composition) if self.comp_encoder is not None and composition is not None else None
        return self.unet(grid, film_vec=film_vec)[:, :, :dx, :dy, :dz]