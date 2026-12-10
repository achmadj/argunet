#!/usr/bin/env python
"""Root-cause test for the S4 equivariance collapse.

The original protocol rotates the density array with np.rot90 about the
*array* centre.  For an even-sized periodic grid the cell centre lies on a
grid face, so np.rot90 is offset by half a voxel from a rotation about the
cell centre.  This script compares:

  old  : np.rot90(grid, k, axes)
  fixed: exact grid permutation for a rotation about the cell centre

Both are fed to the same checkpoint.  If the collapse disappears under the
fixed protocol, the manuscript claim was a protocol artefact; if it persists,
the architecture is genuinely non-equivariant.

Run on a GPU node (a1 V100 or a100):
    python scripts/rev_equiv_centerfix.py --exp-name attn-resunet-paper-botk5-v2-a100
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from scripts.eval_equivariance_s4 import (  # noqa: E402
    ROTATIONS,
    load_model,
    pair_metrics,
    postprocess_prediction,
    rotate_grid_forward,
)

MOLS = ("dsgdb9nsd_000001", "dsgdb9nsd_000002")
ELEMENTS = (1, 6, 7, 8, 9)


def rotation_matrix(axis: str, angle: int) -> np.ndarray:
    t = np.deg2rad(angle)
    c, s = np.cos(t), np.sin(t)
    c, s = int(round(c)), int(round(s))
    if axis == "X":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.int64)
    if axis == "Y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.int64)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.int64)


def center_rotation_indices(shape, spacing, R):
    """Exact voxel permutation for a rotation about the cell centre."""
    coords = [np.arange(n, dtype=np.float64) * spacing for n in shape]
    X, Y, Z = np.meshgrid(*coords, indexing="ij")
    centre = np.array([n * spacing / 2.0 for n in shape])
    pts = np.stack([X - centre[0], Y - centre[1], Z - centre[2]], axis=-1)
    rot = pts @ R.T + centre
    idx = np.rint(rot / spacing).astype(np.int64)
    if not np.allclose(rot, idx * spacing, atol=1e-4):
        raise RuntimeError("rotation does not map grid points onto grid points")
    idx = [idx[..., k] % shape[k] for k in range(3)]
    flat = np.ravel_multi_index(idx, shape)
    if not np.array_equal(np.sort(flat), np.arange(np.prod(shape))):
        raise RuntimeError("rotation is not a permutation of the grid")
    return idx


def rotate_centered(grid, shape, spacing, R):
    ix, iy, iz = center_rotation_indices(shape, spacing, R)
    return np.ascontiguousarray(grid[ix, iy, iz], dtype=np.float32)


def analyse(model, key, target_h5, raw_h5, sad_h5, device):
    with h5py.File(target_h5, "r") as ft, \
         h5py.File(raw_h5, "r") as fr, \
         h5py.File(sad_h5, "r") as fs:
        n_true = np.asarray(ft[key]["n_pseudo"], dtype=np.float32)
        sad = np.asarray(fs[key]["sad"], dtype=np.float32)
        numbers = np.asarray(fr[key]["numbers"], dtype=np.int32)
        spacing = float(ft[key].attrs["grid_spacing_angstrom"])
        formula = str(ft[key].attrs.get("formula", "unknown"))
        if isinstance(formula, bytes):
            formula = formula.decode()

    shape = sad.shape
    n_sum = float(n_true.sum())
    comp = torch.tensor(
        [[(numbers == z).sum() for z in ELEMENTS]], dtype=torch.float32
    ).to(device)

    sad_t = torch.from_numpy(sad)[None, None].to(device)
    with torch.no_grad():
        res0 = model(sad_t, comp).squeeze().cpu().numpy().astype(np.float32)
    pred0 = postprocess_prediction(sad, res0, n_sum)
    baseline = pair_metrics(pred0, n_true)

    rows = []
    for axis, angle in ROTATIONS:
        R = rotation_matrix(axis, angle)

        # old protocol
        sad_old = rotate_grid_forward(sad, axis, angle)
        with torch.no_grad():
            r = model(torch.from_numpy(sad_old)[None, None].to(device), comp)
        pred_old = postprocess_prediction(sad_old, r.squeeze().cpu().numpy(), n_sum)
        ref_old = rotate_grid_forward(pred0, axis, angle)
        old_m = pair_metrics(pred_old, ref_old)

        # corrected protocol (rotation about the cell centre)
        sad_fix = rotate_centered(sad, shape, spacing, R)
        with torch.no_grad():
            r = model(torch.from_numpy(sad_fix)[None, None].to(device), comp)
        pred_fix = postprocess_prediction(sad_fix, r.squeeze().cpu().numpy(), n_sum)
        ref_fix = rotate_centered(pred0, shape, spacing, R)
        fix_m = pair_metrics(pred_fix, ref_fix)

        rows.append({
            "axis": axis, "angle": angle,
            "old_self": old_m,
            "fixed_self": fix_m,
        })
        print(f"  {axis}{angle:>3} old MAE={old_m['mae_crop']:.6f} "
              f"R2={old_m['r2_crop']:.3f} | fixed MAE={fix_m['mae_crop']:.6f} "
              f"R2={fix_m['r2_crop']:.3f}", flush=True)

    summary = {
        "molecule": key,
        "formula": formula,
        "shape": list(shape),
        "spacing": spacing,
        "baseline": baseline,
        "rotations": rows,
        "old_mean": float(np.mean([r["old_self"]["mae_crop"] for r in rows])),
        "fixed_mean": float(np.mean([r["fixed_self"]["mae_crop"] for r in rows])),
        "old_r2_mean": float(np.mean([r["old_self"]["r2_crop"] for r in rows])),
        "fixed_r2_mean": float(np.mean([r["fixed_self"]["r2_crop"] for r in rows])),
    }
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp-name", default="attn-resunet-paper-botk5-v2-a100")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--target-h5", default="/home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5")
    p.add_argument("--raw-h5", default="/home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5")
    p.add_argument("--sad-h5", default="/home/jaelani/gpaw-qm9/dataset/gpaw_qm9_sad_grids_hgh_133k.h5")
    args = p.parse_args()

    device = torch.device(args.device)
    model = load_model(_project_root / "models" / "experiments" / args.exp_name, device)

    out_dir = _project_root / "models" / "experiments" / args.exp_name / "results" / "equivariance-s4"
    out_dir.mkdir(parents=True, exist_ok=True)

    for key in MOLS:
        print(f"\n=== {key} ===", flush=True)
        summary = analyse(model, key, args.target_h5, args.raw_h5, args.sad_h5, device)
        path = out_dir / f"rev_centerfix_{key}.json"
        with open(path, "w") as fh:
            json.dump(summary, fh, indent=2)
        print(f"  baseline MAE={summary['baseline']['mae_crop']:.6f}")
        print(f"  old mean MAE={summary['old_mean']:.6f} (R2 {summary['old_r2_mean']:.3f})")
        print(f"  fixed mean MAE={summary['fixed_mean']:.6f} (R2 {summary['fixed_r2_mean']:.3f})")
        print(f"  saved: {path}", flush=True)


if __name__ == "__main__":
    main()
