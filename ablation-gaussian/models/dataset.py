"""QTM9 SAD / Gaussian input dataset for the option-B Gaussian ablation.

Contract (PLAN.md section 3.1):
  ``input_mode`` is explicit:
    - ``sad``     : 1-channel total SAD input, reference = total SAD
    - ``gaussian``: 6-channel [G_H, G_C, G_N, G_O, G_F, bg] input,
                    reference = sum of the five Gaussian species channels
  ``target = n_pseudo - reference`` when ``residual`` else ``n_pseudo``.

``__getitem__`` returns an 8-tuple:
  input_grid[C,dx,dy,dz], target[1,dx,dy,dz], cell, grid_spacing(float),
  shape tuple, key, composition[5], reference[dx,dy,dz]

The collate function pads to the batch max and builds a physical-voxel mask;
its output is a 9-tuple: (input, target, mask, cells, spacings, shapes,
keys, composition, reference).
"""
from __future__ import annotations

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from models.gaussian_rep import (
    ELEMENTS,
    N_CHANNELS,
    centered_positions,
    gaussian_channels,
)


class QM9Dataset(Dataset):
    """Load one of: total SAD grid or element-resolved Gaussian channels.

    Precomputed Gaussian stores (recommended, option-B ablation)::

        /<key>/channels   (6, dx, dy, dz) float32  [H, C, N, O, F, bg]

    are preferred over on-the-fly generation.  The on-the-fly fallback keeps
    the ablation self-contained on hosts without the precomputed file.
    """

    def __init__(
        self,
        training_h5: str,
        raw_h5: str,
        sad_h5: str,
        max_samples: int | None = None,
        keys: list[str] | None = None,
        residual: bool = False,
        input_mode: str = "sad",
        sad_h5_required: bool = True,
        gaussian_h5: str | None = None,
        gaussian_sigma_scale: float = 1.0,
        gaussian_z_weight: bool = True,
        require_gaussian_store: bool = False,
    ) -> None:
        if input_mode not in ("sad", "gaussian"):
            raise ValueError(f"input_mode must be 'sad' or 'gaussian', got {input_mode!r}")
        if input_mode == "gaussian" and require_gaussian_store and not gaussian_h5:
            raise ValueError("gaussian mode with require_gaussian_store needs --gaussian-h5")
        self.training_h5 = str(training_h5)
        self.raw_h5 = str(raw_h5)
        self.sad_h5 = str(sad_h5)
        self.residual = residual
        self.input_mode = input_mode
        self.sad_h5_required = sad_h5_required
        self.gaussian_h5 = str(gaussian_h5) if gaussian_h5 else None
        self.gaussian_sigma_scale = float(gaussian_sigma_scale)
        self.gaussian_z_weight = bool(gaussian_z_weight)
        self.require_gaussian_store = require_gaussian_store
        self._train_file: h5py.File | None = None
        self._raw_file: h5py.File | None = None
        self._sad_file: h5py.File | None = None
        self._gaussian_file: h5py.File | None = None
        if sad_h5_required:
            files = {"training": self.training_h5, "raw": self.raw_h5, "sad": self.sad_h5}
        else:
            files = {"training": self.training_h5, "raw": self.raw_h5}
        open_files = {name: h5py.File(path, "r") for name, path in files.items()}
        try:
            if sad_h5_required:
                common = set(open_files["training"]) & set(open_files["raw"]) & set(open_files["sad"])
            else:
                common = set(open_files["training"]) & set(open_files["raw"])
            ordered = [key for key in keys if key in common] if keys is not None else sorted(common)
        finally:
            for handle in open_files.values():
                handle.close()
        if max_samples is not None and max_samples > 0:
            ordered = ordered[:max_samples]
        if not ordered:
            raise ValueError("No common molecule keys across HDF5 files.")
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

    def _file_gaussian(self) -> h5py.File:
        if self._gaussian_file is None:
            if self.gaussian_h5 is None:
                raise FileNotFoundError("gaussian_h5 not set")
            self._gaussian_file = h5py.File(self.gaussian_h5, "r")
        return self._gaussian_file

    def load_formulas(self) -> dict[str, str]:
        with h5py.File(self.training_h5, "r") as training:
            return {
                key: training[key].attrs.get("formula", "unknown").decode()
                if isinstance(training[key].attrs.get("formula", "unknown"), bytes)
                else str(training[key].attrs.get("formula", "unknown"))
                for key in self.keys
            }

    # ------------------------------------------------------------------
    # Input construction
    # ------------------------------------------------------------------
    def _load_gaussian_channels(
        self, key: str, cell: np.ndarray, shape: tuple[int, int, int], numbers: np.ndarray
    ) -> np.ndarray:
        """Return (6, dx, dy, dz) channels for one molecule (store or on-the-fly)."""
        if self.gaussian_h5 is not None:
            gfile = self._file_gaussian()
            if key in gfile:
                channels = np.asarray(gfile[key]["channels"], dtype=np.float32)
                if channels.shape != (N_CHANNELS, *shape):
                    raise ValueError(
                        f"Gaussian store shape mismatch for {key}: "
                        f"expected {(N_CHANNELS, *shape)}, got {channels.shape}"
                    )
                if not np.isfinite(channels).all():
                    raise ValueError(f"Non-finite Gaussian channels for {key}")
                return channels
        if self.require_gaussian_store:
            raise FileNotFoundError(f"Gaussian store missing key {key} (require_gaussian_store=True)")
        raw_group = self._file_raw()[key]
        positions = centered_positions(numbers, np.asarray(raw_group["positions"], dtype=np.float32))
        five = gaussian_channels(positions, numbers, cell, shape, self.gaussian_sigma_scale, self.gaussian_z_weight)
        background = np.ones((1, *shape), dtype=np.float32)
        return np.concatenate([five, background], axis=0).astype(np.float32)

    def __getitem__(self, index: int):
        key = self.keys[index]
        training_group = self._file_train()[key]
        raw_group = self._file_raw()[key]
        target_density = np.asarray(training_group["n_pseudo"], dtype=np.float32)
        cell = np.asarray(training_group.attrs["cell_angstrom"], dtype=np.float32)
        grid_spacing = float(training_group.attrs["grid_spacing_angstrom"])
        numbers = np.asarray(raw_group["numbers"], dtype=np.int32)
        composition = np.asarray([(numbers == element).sum() for element in ELEMENTS], dtype=np.float32)

        if self.input_mode == "gaussian":
            channels = self._load_gaussian_channels(key, cell, target_density.shape, numbers)
            input_grid = channels                                   # [6, D, H, W]
            reference = channels[:5].sum(axis=0)                    # [D, H, W], bg excluded
        else:
            sad_group = self._file_sad()[key]
            total_sad = np.asarray(sad_group["sad"], dtype=np.float32)
            input_grid = total_sad[None]                            # [1, D, H, W]
            reference = total_sad                                   # [D, H, W]

        target = target_density - reference if self.residual else target_density
        reference = reference.astype(np.float32, copy=False)
        if not np.isfinite(reference).all() or np.any(reference < 0):
            raise ValueError(f"reference density invalid for {key}")
        return (
            torch.from_numpy(input_grid),
            torch.from_numpy(target[None]),
            torch.from_numpy(cell),
            grid_spacing,
            target_density.shape,
            key,
            torch.from_numpy(composition),
            torch.from_numpy(reference),
        )


def qm9_collate(batch, pad_multiple: int = 8):
    """Pad variable-size grids while retaining the physical-voxel mask."""
    (
        input_list, target_list, cell_list, spacings, shapes, keys, composition_list, reference_list,
    ) = zip(*batch)
    padded_shape = tuple(
        ((max(shape[axis] for shape in shapes) + pad_multiple - 1) // pad_multiple) * pad_multiple
        for axis in range(3)
    )
    batch_size, channels = len(batch), input_list[0].shape[0]
    input_batch = torch.zeros(batch_size, channels, *padded_shape)
    target_batch = torch.zeros(batch_size, 1, *padded_shape)
    mask_batch = torch.zeros(batch_size, 1, *padded_shape)
    reference_batch = torch.zeros(batch_size, 1, *padded_shape)
    for index, (sample_input, sample_target, shape, sample_reference) in enumerate(
        zip(input_list, target_list, shapes, reference_list)
    ):
        dx, dy, dz = shape
        input_batch[index, :, :dx, :dy, :dz] = sample_input
        target_batch[index, :, :dx, :dy, :dz] = sample_target
        reference_batch[index, :, :dx, :dy, :dz] = sample_reference
        mask_batch[index, :, :dx, :dy, :dz] = 1
    return (
        input_batch, target_batch, mask_batch, list(cell_list), list(spacings),
        list(shapes), list(keys), torch.stack(composition_list), reference_batch,
    )


# Backward-compatible aliases (canonical names).
SADDataset = QM9Dataset
sad_collate = qm9_collate