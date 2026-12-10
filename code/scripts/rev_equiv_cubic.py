#!/usr/bin/env python
"""Root-cause test for the S4 equivariance collapse.

Two confounds in the original protocol are removed:

1. the grid is not cubic (28x28x32), so 90-degree rotations swap axes of
   different length;
2. the SAD density is not centred in the array, so rotating about the array
   centre also translates the molecule.

This script embeds each molecule in a 32^3 cubic box with the density
centred on the box centre, then applies np.rot90.  On an even cubic grid
with the centre on a cell face, np.rot90 is an exact permutation and
corresponds to a rotation about the box centre.

  old     : np.rot90 on the original grid (reproduces the published collapse)
  cubic   : np.rot90 on the centred 32^3 grid

Run on a CPU node:
    python scripts/rev_equiv_cubic.py --exp-name attn-resunet-paper-botk5-v2-a100 --device cpu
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

# rotate_grid_forward uses _ROT_MAP with axes (0,1), (1,2), (0,2); on a cubic
# grid all three are exact permutations.

ELEMENTS = (1, 6, 7, 8, 9)


def make_cubic(grid: np.ndarray, size: int = 32) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Embed grid in a size^3 box, centred on the density centroid."""
    shape = grid.shape
    idx = np.indices(shape).reshape(3, -1).astype(np.float64)
    w = grid.reshape(-1).astype(np.float64)
    centroid = (idx * w).sum(axis=1) / w.sum()
    target = (size - 1) / 2.0
    pad_before = np.rint(target - centroid).astype(int)
    out = np.zeros((size, size, size), dtype=np.float32)
    src_start = np.maximum(0, -pad_before)
    src_end = np.minimum(np.array(shape), size - pad_before)
    dst_start = np.maximum(0, pad_before)
    dst_end = dst_start + (src_end - src_start)
    out[dst_start[0]:dst_end[0], dst_start[1]:dst_end[1], dst_start[2]:dst_end[2]] = \
        grid[src_start[0]:src_end[0], src_start[1]:src_end[1], src_start[2]:src_end[2]]
    return out, tuple(int(x) for x in pad_before)


def predict(model, grid, comp, n_sum, device):
    with torch.no_grad():
        r = model(torch.from_numpy(grid)[None, None].to(device), comp)
    return postprocess_prediction(grid, r.squeeze().cpu().numpy().astype(np.float32), n_sum)


def analyse(model, key, target_h5, raw_h5, sad_h5, device):
    with h5py.File(target_h5, "r") as ft, \
         h5py.File(raw_h5, "r") as fr, \
         h5py.File(sad_h5, "r") as fs:
        n_true = np.asarray(ft[key]["n_pseudo"], dtype=np.float32)
        sad = np.asarray(fs[key]["sad"], dtype=np.float32)
        numbers = np.asarray(fr[key]["numbers"], dtype=np.int32)
        formula = str(ft[key].attrs.get("formula", "unknown"))
        if isinstance(formula, bytes):
            formula = formula.decode()

    n_sum = float(n_true.sum())
    comp = torch.tensor(
        [[(numbers == z).sum() for z in ELEMENTS]], dtype=torch.float32
    ).to(device)

    pred_old = predict(model, sad, comp, n_sum, device)
    sad_cub, pads = make_cubic(sad)
    pred_cub = predict(model, sad_cub, comp, n_sum, device)

    rows = []
    for axis, angle in ROTATIONS:
        # old protocol on the original non-cubic, off-centre grid
        sad_o = rotate_grid_forward(sad, axis, angle)
        pred_o = predict(model, sad_o, comp, n_sum, device)
        ref_o = rotate_grid_forward(pred_old, axis, angle)
        old_m = pair_metrics(pred_o, ref_o)

        # corrected protocol on the centred cubic grid
        sad_c = rotate_grid_forward(sad_cub, axis, angle)
        pred_c = predict(model, sad_c, comp, n_sum, device)
        ref_c = rotate_grid_forward(pred_cub, axis, angle)
        cub_m = pair_metrics(pred_c, ref_c)

        rows.append({"axis": axis, "angle": angle, "old_self": old_m, "cubic_self": cub_m})
        print(f"  {axis}{angle:>3} old MAE={old_m['mae_crop']:.6f} R2={old_m['r2_crop']:.3f} "
              f"| cubic MAE={cub_m['mae_crop']:.6f} R2={cub_m['r2_crop']:.3f}", flush=True)

    return {
        "molecule": key,
        "formula": formula,
        "shape_original": list(sad.shape),
        "pads": pads,
        "baseline_original": pair_metrics(pred_old, n_true),
        "rotations": rows,
        "old_mean": float(np.mean([r["old_self"]["mae_crop"] for r in rows])),
        "cubic_mean": float(np.mean([r["cubic_self"]["mae_crop"] for r in rows])),
        "old_r2_mean": float(np.mean([r["old_self"]["r2_crop"] for r in rows])),
        "cubic_r2_mean": float(np.mean([r["cubic_self"]["r2_crop"] for r in rows])),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp-name", default="attn-resunet-paper-botk5-v2-a100")
    p.add_argument("--device", default="cpu")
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
        path = out_dir / f"rev_cubic_{key}.json"
        with open(path, "w") as fh:
            json.dump(summary, fh, indent=2)
        print(f"  baseline vs target MAE={summary['baseline_original']['mae_crop']:.6f}")
        print(f"  old mean MAE={summary['old_mean']:.6f} (R2 {summary['old_r2_mean']:.3f})")
        print(f"  cubic mean MAE={summary['cubic_mean']:.6f} (R2 {summary['cubic_r2_mean']:.3f})")
        print(f"  saved: {path}", flush=True)


if __name__ == "__main__":
    main()
