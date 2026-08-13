"""HDF5 SAD data set and collation for attention residual U-Net training."""
from __future__ import annotations

import h5py
import numpy as np
import torch
from ase import Atoms
from ase.units import Bohr
from torch.utils.data import Dataset


ELEMENTS = (1, 6, 7, 8, 9)  # H, C, N, O, F
ELEMENT_NAMES = ("H", "C", "N", "O", "F")
SIGMA_ANGSTROM = np.asarray((0.50, 0.90, 0.85, 0.80, 0.75), dtype=np.float32)


class SADDataset(Dataset):
    """Load a total SAD grid and optionally construct/use six input channels.

    With ``multi_channel=True`` precomputed ``sad_H`` ... ``sad_F`` datasets
    are preferred.  The current production SAD file has only total SAD, so the
    fallback generates the five element-resolved Gaussian proxy channels from
    the centered QM9 geometry.  Channel order is total, H, C, N, O, F.
    """

    def __init__(
        self, training_h5: str, raw_h5: str, sad_h5: str, max_samples: int | None = None,
        keys: list[str] | None = None, residual: bool = False, multi_channel: bool = False,
    ) -> None:
        """Build an ordered key list from the three HDF5 intersections.

        Parameters
        ----------
        keys:
            Optional explicit membership (order preserved). Missing keys relative
            to the H5 intersection are dropped silently here; prefer filtering in
            ``models.splits`` so missing counts are logged.
        max_samples:
            If ``> 0``, keep only the first N keys after filtering (prefix cut).
            For paper/external fixed membership pass ``None`` or ``0`` and supply
            the full key list via ``keys``.
        """
        self.training_h5 = str(training_h5)
        self.raw_h5 = str(raw_h5)
        self.sad_h5 = str(sad_h5)
        self.residual = residual
        self.multi_channel = multi_channel
        self._train_file: h5py.File | None = None
        self._raw_file: h5py.File | None = None
        self._sad_file: h5py.File | None = None
        with h5py.File(self.training_h5, "r") as training, h5py.File(self.raw_h5, "r") as raw, h5py.File(self.sad_h5, "r") as sad:
            common = set(training) & set(raw) & set(sad)
            ordered = [key for key in keys if key in common] if keys is not None else sorted(common)
        if max_samples is not None and max_samples > 0:
            ordered = ordered[:max_samples]
        if not ordered:
            raise ValueError("No common molecule keys across target, raw, and SAD HDF5 files.")
        self.keys = ordered

    def __len__(self) -> int:
        return len(self.keys)

    def _file_train(self) -> h5py.File:
        if self._train_file is None:
            self._train_file = h5py.File(self.training_h5, "r")
        return self._train_file

    def _file_raw(self) -> h5py.File:
        if self._raw_file is None:
            self._raw_file = h5py.File(self.raw_h5, "r")
        return self._raw_file

    def _file_sad(self) -> h5py.File:
        if self._sad_file is None:
            self._sad_file = h5py.File(self.sad_h5, "r")
        return self._sad_file

    def load_formulas(self) -> dict[str, str]:
        with h5py.File(self.training_h5, "r") as training:
            return {
                key: training[key].attrs.get("formula", "unknown").decode()
                if isinstance(training[key].attrs.get("formula", "unknown"), bytes)
                else str(training[key].attrs.get("formula", "unknown"))
                for key in self.keys
            }

    @staticmethod
    def _centered_positions(numbers: np.ndarray, positions: np.ndarray) -> np.ndarray:
        atoms = Atoms(numbers=numbers, positions=positions)
        atoms.center(vacuum=4.0 * Bohr)
        return atoms.get_positions().astype(np.float32)

    @staticmethod
    def _gaussian_channels(
        positions: np.ndarray, numbers: np.ndarray, cell: np.ndarray, shape: tuple[int, int, int],
    ) -> np.ndarray:
        """Generate the plan's option-B element-resolved Gaussian proxy."""
        dx, dy, dz = shape
        output = np.zeros((5, dx, dy, dz), dtype=np.float32)
        spacing = np.asarray((cell[0, 0] / dx, cell[1, 1] / dy, cell[2, 2] / dz), dtype=np.float32)
        species = {atomic_number: index for index, atomic_number in enumerate(ELEMENTS)}
        for position, number in zip(positions, numbers):
            channel = species.get(int(number))
            if channel is None:
                continue
            sigma_grid = SIGMA_ANGSTROM[channel] / np.maximum(spacing, 1e-8)
            center = position / np.maximum(spacing, 1e-8)
            radius = int(np.ceil(3.0 * float(sigma_grid.max())))
            bounds = [
                (max(0, int(np.floor(center[axis] - radius))), min(shape[axis], int(np.ceil(center[axis] + radius)) + 1))
                for axis in range(3)
            ]
            if any(upper <= lower for lower, upper in bounds):
                continue
            axes = [np.arange(lower, upper, dtype=np.float32) for lower, upper in bounds]
            xx, yy, zz = np.meshgrid(*axes, indexing="ij")
            exponent = (
                (xx - center[0]) ** 2 / (2 * sigma_grid[0] ** 2 + 1e-8)
                + (yy - center[1]) ** 2 / (2 * sigma_grid[1] ** 2 + 1e-8)
                + (zz - center[2]) ** 2 / (2 * sigma_grid[2] ** 2 + 1e-8)
            )
            lower = tuple(pair[0] for pair in bounds)
            upper = tuple(pair[1] for pair in bounds)
            output[(channel, *[slice(lo, hi) for lo, hi in zip(lower, upper)])] += float(number) * np.exp(-exponent)
        return output

    def __getitem__(self, index: int):
        key = self.keys[index]
        training_group = self._file_train()[key]
        raw_group = self._file_raw()[key]
        sad_group = self._file_sad()[key]
        total_sad = np.asarray(sad_group["sad"], dtype=np.float32)
        target_density = np.asarray(training_group["n_pseudo"], dtype=np.float32)
        cell = np.asarray(training_group.attrs["cell_angstrom"], dtype=np.float32)
        grid_spacing = float(training_group.attrs["grid_spacing_angstrom"])
        numbers = np.asarray(raw_group["numbers"], dtype=np.int32)
        composition = np.asarray([(numbers == element).sum() for element in ELEMENTS], dtype=np.float32)
        if self.multi_channel:
            precomputed = [f"sad_{element}" for element in ELEMENT_NAMES]
            if all(name in sad_group for name in precomputed):
                element_channels = [np.asarray(sad_group[name], dtype=np.float32) for name in precomputed]
            else:
                positions = self._centered_positions(
                    numbers, np.asarray(raw_group["positions"], dtype=np.float32)
                )
                element_channels = list(self._gaussian_channels(positions, numbers, cell, total_sad.shape))
            sad = np.stack([total_sad, *element_channels], axis=0)
        else:
            sad = total_sad[None]
        target = target_density - total_sad if self.residual else target_density
        return (
            torch.from_numpy(sad), torch.from_numpy(target[None]), torch.from_numpy(cell),
            grid_spacing, target_density.shape, key, torch.from_numpy(composition),
        )


def sad_collate(batch, pad_multiple: int = 8):
    """Pad variable-size grids while retaining the physical-voxel mask."""
    sad_list, target_list, cell_list, spacings, shapes, keys, composition_list = zip(*batch)
    padded_shape = tuple(((max(shape[axis] for shape in shapes) + pad_multiple - 1) // pad_multiple) * pad_multiple for axis in range(3))
    batch_size, channels = len(batch), sad_list[0].shape[0]
    sad_batch = torch.zeros(batch_size, channels, *padded_shape)
    target_batch = torch.zeros(batch_size, 1, *padded_shape)
    mask_batch = torch.zeros(batch_size, 1, *padded_shape)
    for index, (sad, target, shape) in enumerate(zip(sad_list, target_list, shapes)):
        dx, dy, dz = shape
        sad_batch[index, :, :dx, :dy, :dz] = sad
        target_batch[index, :, :dx, :dy, :dz] = target
        mask_batch[index, :, :dx, :dy, :dz] = 1
    return (
        sad_batch, target_batch, mask_batch, list(cell_list), list(spacings), list(shapes),
        list(keys), torch.stack(composition_list),
    )

