"""FiLM conditioning from QM9 elemental composition."""
from __future__ import annotations

import torch
from torch import nn


class CompositionEncoder(nn.Module):
    """Encode [n_H, n_C, n_N, n_O, n_F] counts into a FiLM vector."""

    def __init__(self, n_elements: int = 5, film_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_elements, 32), nn.ReLU(inplace=True), nn.Linear(32, film_dim)
        )

    def forward(self, composition: torch.Tensor) -> torch.Tensor:
        return self.net(composition.float())


class FiLMLayer(nn.Module):
    """Apply feature-wise affine modulation x -> gamma(z) * x + beta(z)."""

    def __init__(self, film_dim: int, n_channels: int) -> None:
        super().__init__()
        self.gamma_net = nn.Linear(film_dim, n_channels)
        self.beta_net = nn.Linear(film_dim, n_channels)
        # Start as the identity transform; learning can then introduce modulation.
        nn.init.zeros_(self.gamma_net.weight)
        nn.init.ones_(self.gamma_net.bias)
        nn.init.zeros_(self.beta_net.weight)
        nn.init.zeros_(self.beta_net.bias)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        gamma = self.gamma_net(z)[..., None, None, None]
        beta = self.beta_net(z)[..., None, None, None]
        return gamma * x + beta

