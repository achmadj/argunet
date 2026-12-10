"""Element-resolved Gaussian proxy density (option B ablation, shared math).

Single source of truth for:
  - scripts/build_gaussian_representation.py (precomputes channels to H5)
  - models/dataset.py (on-the-fly fallback when the precomputed file is absent)

Convention (documented in PLAN.md section 1):
  G_s(r) = sum_{I in species s} Z_I * exp(-|r - R_I|^2 / (2 sigma_s^2))
  sigma_A per species in Angstrom, Z-weighting on, 3-sigma truncation,
  background channel constant 1.0, positions centered via
  Atoms.center(vacuum=4.0 * Bohr).
"""
from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.units import Bohr

ELEMENTS = (1, 6, 7, 8, 9)  # H, C, N, O, F
ELEMENT_NAMES = ("H", "C", "N", "O", "F")
SIGMA_ANGSTROM = np.asarray((0.50, 0.90, 0.85, 0.80, 0.75), dtype=np.float32)
N_CHANNELS = 6  # H, C, N, O, F, background


def centered_positions(numbers: np.ndarray, positions: np.ndarray) -> np.ndarray:
    atoms = Atoms(numbers=numbers, positions=positions)
    atoms.center(vacuum=4.0 * Bohr)
    return atoms.get_positions().astype(np.float32)


def gaussian_channels(
    positions: np.ndarray,
    numbers: np.ndarray,
    cell: np.ndarray,
    shape: tuple[int, int, int],
    sigma_scale: float = 1.0,
    z_weight: bool = True,
) -> np.ndarray:
    """Element-resolved Gaussian channels, shape (5, dx, dy, dz), float32."""
    dx, dy, dz = int(shape[0]), int(shape[1]), int(shape[2])
    output = np.zeros((5, dx, dy, dz), dtype=np.float32)
    spacing = np.asarray(
        (cell[0, 0] / dx, cell[1, 1] / dy, cell[2, 2] / dz), dtype=np.float32
    )
    sigma_grid = SIGMA_ANGSTROM * float(sigma_scale)
    species = {atomic_number: index for index, atomic_number in enumerate(ELEMENTS)}
    for position, number in zip(positions, numbers):
        channel = species.get(int(number))
        if channel is None:
            continue
        sg = sigma_grid[channel] / np.maximum(spacing, 1e-8)
        center = position / np.maximum(spacing, 1e-8)
        radius = int(np.ceil(3.0 * float(sg.max())))
        bounds = [
            (max(0, int(np.floor(center[axis] - radius))), min(shape[axis], int(np.ceil(center[axis] + radius)) + 1))
            for axis in range(3)
        ]
        if any(upper <= lower for lower, upper in bounds):
            continue
        axes = [np.arange(lower, upper, dtype=np.float32) for lower, upper in bounds]
        xx, yy, zz = np.meshgrid(*axes, indexing="ij")
        exponent = (
            (xx - center[0]) ** 2 / (2 * sg[0] ** 2 + 1e-8)
            + (yy - center[1]) ** 2 / (2 * sg[1] ** 2 + 1e-8)
            + (zz - center[2]) ** 2 / (2 * sg[2] ** 2 + 1e-8)
        )
        weight = float(number) if z_weight else 1.0
        lower = tuple(pair[0] for pair in bounds)
        upper = tuple(pair[1] for pair in bounds)
        output[(channel, *[slice(lo, hi) for lo, hi in zip(lower, upper)])] += weight * np.exp(-exponent)
    return output


def full_input_channels(
    positions: np.ndarray,
    numbers: np.ndarray,
    cell: np.ndarray,
    shape: tuple[int, int, int],
    sigma_scale: float = 1.0,
    z_weight: bool = True,
) -> np.ndarray:
    """Six input channels [H, C, N, O, F, bg] with bg = 1.0, shape (6, dx, dy, dz)."""
    five = gaussian_channels(positions, numbers, cell, shape, sigma_scale, z_weight)
    background = np.ones((1, *shape), dtype=np.float32)
    return np.concatenate([five, background], axis=0)