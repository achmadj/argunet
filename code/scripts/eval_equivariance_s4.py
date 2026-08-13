#!/usr/bin/env python
"""S4 (chiral octahedral) equivariance test for ARG-Unet on CH4.

Rotates the SAD voxel grid by 90/180/270 degrees about x, y, z (9 total),
predicts the density from each rotated SAD, and compares against:
  (a) the rotated original prediction  (self-equivariance)
  (b) the rotated n_pseudo target      (target-equivariance)

Grid rotation is exact (integer permutation + sign flip) because all
rotation matrices are axis-aligned with entries in {-1, 0, +1}.

Usage (on mahoni):
    conda activate 3d-unet-qm9
    python scripts/eval_equivariance_s4.py \
        --exp-name attn-resunet-paper-botk5-v2-a100 \
        --mol-key dsgdb9nsd_000001 \
        --device cuda
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from models.model import AttentionResUNetSADModel

ELEMENTS = (1, 6, 7, 8, 9)

ROTATIONS = [
    ("Z", 90), ("Z", 180), ("Z", 270),
    ("X", 90), ("X", 180), ("X", 270),
    ("Y", 90), ("Y", 180), ("Y", 270),
]


# ── Model loading (mirrors eval_val_attn_resunet.load_model) ─────────────

def load_model(exp_dir: Path, device: torch.device) -> AttentionResUNetSADModel:
    ckpt_path = exp_dir / "checkpoints" / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    config_path = exp_dir / "logs" / "run_config.json"
    cfg = {}
    if config_path.is_file():
        with open(config_path) as fh:
            cfg = json.load(fh)

    use_attention = not bool(cfg.get("no_attention", False))
    model = AttentionResUNetSADModel(
        in_channels=1,
        base_channels=int(cfg.get("base_channels", 64)),
        global_stats_path=None,
        norm_mode=str(cfg.get("norm_mode", "scale_only")),
        output_act=str(cfg.get("output_act", "identity")),
        use_checkpoint=False,
        n_bottleneck_blocks=int(cfg.get("n_bottleneck_blocks", 8)),
        film_dim=int(cfg.get("film_dim", 16)),
        res_block_type=str(cfg.get("res_block_type", "dense")),
        kernel_size=int(cfg.get("kernel_size", 3)),
        bottleneck_ratio=int(cfg.get("bottleneck_ratio", 4)),
        use_attention=use_attention,
    )
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Checkpoint: {ckpt_path}")
    print(f"  Parameters: {n_params:,}")
    print(f"  global_std: {model.global_std.tolist()}")
    return model


# ── Grid rotation helpers ────────────────────────────────────────────────

# Map (axis, angle) to np.rot90 parameters.
# np.rot90(g, k, axes) rotates k*90° CCW in the plane spanned by axes.
# Z rotation: rotate in XY plane (array axes 0,1)
# X rotation: rotate in YZ plane (array axes 1,2)
# Y rotation: rotate in XZ plane (array axes 0,2)
_ROT_MAP = {
    ("Z", 90):  (1, (0, 1)),
    ("Z", 180): (2, (0, 1)),
    ("Z", 270): (3, (0, 1)),
    ("X", 90):  (1, (1, 2)),
    ("X", 180): (2, (1, 2)),
    ("X", 270): (3, (1, 2)),
    ("Y", 90):  (1, (0, 2)),
    ("Y", 180): (2, (0, 2)),
    ("Y", 270): (3, (0, 2)),
}

# Inverse rotation for roundtrip: k_inv = 4 - k
def _inv_k(k: int) -> int:
    return (4 - k) % 4


def rotate_grid_forward(
    grid: np.ndarray, axis: str, angle: int
) -> np.ndarray:
    """Rotate a 3D grid by an exact axis-aligned 90/180/270 degree rotation.

    Uses np.rot90 for bit-exact integer permutation (no interpolation).
    """
    k, axes = _ROT_MAP[(axis, angle)]
    return np.ascontiguousarray(np.rot90(grid, k=k, axes=axes), dtype=np.float32)


def rotate_grid_back(
    grid: np.ndarray, axis: str, angle: int
) -> np.ndarray:
    """Inverse of rotate_grid_forward."""
    k, axes = _ROT_MAP[(axis, angle)]
    return np.ascontiguousarray(np.rot90(grid, k=_inv_k(k), axes=axes), dtype=np.float32)


def get_rotated_shape(
    shape: tuple[int, int, int], axis: str, angle: int
) -> tuple[int, int, int]:
    """Return the output shape after rotation."""
    k, axes = _ROT_MAP[(axis, angle)]
    s = list(shape)
    if k % 2 == 1:
        a0, a1 = axes
        s[a0], s[a1] = s[a1], s[a0]
    return tuple(int(x) for x in s)


# ── Post-processing (mirrors eval_val_attn_resunet.run_density) ──────────

def postprocess_prediction(
    sad: np.ndarray,
    residual_pred: np.ndarray,
    n_true_sum: float,
    residual: bool = True,
    norm_valence: bool = True,
    valence_act: str = "relu",
) -> np.ndarray:
    """Apply residual + ReLU + valence normalization."""
    if residual:
        total = sad + residual_pred
    else:
        total = residual_pred
    if norm_valence:
        act_fn = F.relu if valence_act == "relu" else F.softplus
        total_pos = act_fn(torch.from_numpy(total)).numpy().astype(np.float32)
        sum_pred = float(total_pos.sum())
        total_pos *= n_true_sum / max(sum_pred, 1e-6)
        return total_pos
    return total


# ── Metrics ──────────────────────────────────────────────────────────────

def crop_boundary(arr: np.ndarray, margin: int = 2) -> np.ndarray:
    if margin <= 0 or any(s <= 2 * margin for s in arr.shape):
        return arr
    return arr[margin:-margin, margin:-margin, margin:-margin]


def pair_metrics(lhs: np.ndarray, rhs: np.ndarray, margin: int = 2) -> dict[str, float]:
    diff = lhs - rhs
    lhs_c = crop_boundary(lhs, margin)
    rhs_c = crop_boundary(rhs, margin)
    diff_c = lhs_c - rhs_c
    ss_res = float((diff_c ** 2).sum())
    ss_tot = float(((rhs_c - rhs_c.mean()) ** 2).sum())
    return {
        "mae_full": float(np.abs(diff).mean()),
        "mae_crop": float(np.abs(diff_c).mean()),
        "max_crop": float(np.abs(diff_c).max()),
        "r2_crop": 1.0 - ss_res / (ss_tot + 1e-12),
    }


# ── Plotting ─────────────────────────────────────────────────────────────

def plot_rotation_detail(
    results: list[dict], out_dir: Path, selection: list[tuple[str, int]]
) -> None:
    """Per-rotation 6-panel delta maps."""
    for axis, angle in selection:
        res = next(r for r in results if r["axis"] == axis and r["angle"] == angle)
        pred_rot = res["pred_rot"]
        pred_ref = res["pred_ref_rot"]
        target_rot = res["target_rot"]
        self_delta = pred_rot - pred_ref
        target_delta = pred_rot - target_rot
        mid_z = pred_rot.shape[2] // 2
        vmax = max(float(pred_rot.max()), float(pred_ref.max()), float(target_rot.max()))

        fig, axes = plt.subplots(2, 3, figsize=(16, 10))
        panels = [
            ("Pred from rotated SAD", pred_rot[:, :, mid_z], "viridis", 0.0, vmax),
            ("Rotated original pred", pred_ref[:, :, mid_z], "viridis", 0.0, vmax),
            ("Self delta", self_delta[:, :, mid_z], "RdBu_r", None, None),
            ("Rotated target", target_rot[:, :, mid_z], "viridis", 0.0, vmax),
            ("Target delta", target_delta[:, :, mid_z], "RdBu_r", None, None),
            ("|delta| histogram", None, None, None, None),
        ]

        for idx, (ax, (title, arr, cmap, vmin, vmax_panel)) in enumerate(zip(axes.flat, panels)):
            if idx == 5:
                ax.hist(np.abs(self_delta).ravel(), bins=50, alpha=0.65,
                        label="self", color="steelblue")
                ax.hist(np.abs(target_delta).ravel(), bins=50, alpha=0.45,
                        label="target", color="darkorange")
                ax.axvline(res["self"]["mae_crop"], color="steelblue", linestyle="--")
                ax.axvline(res["target"]["mae_crop"], color="darkorange", linestyle="--")
                ax.set_title(title)
                ax.set_xlabel("Absolute error (e/A^3)")
                ax.set_ylabel("Voxel count")
                ax.legend()
                continue
            if cmap == "RdBu_r":
                vmax_d = max(float(np.abs(arr).max()), 1e-6)
                im = ax.imshow(arr.T, origin="lower", cmap=cmap,
                               vmin=-vmax_d, vmax=vmax_d)
            else:
                im = ax.imshow(arr.T, origin="lower", cmap=cmap,
                               vmin=vmin, vmax=vmax_panel)
            ax.set_title(title)
            ax.set_xlabel("X")
            ax.set_ylabel("Y")
            plt.colorbar(im, ax=ax, fraction=0.046)

        shape_str = "x".join(str(s) for s in res["rot_shape"])
        plt.suptitle(
            f"S4 equivariance: {angle} deg {axis} | shape={shape_str}\n"
            f"Self MAE={res['self']['mae_crop']:.6f}, R2={res['self']['r2_crop']:.4f} | "
            f"Target MAE={res['target']['mae_crop']:.6f}, R2={res['target']['r2_crop']:.4f}",
            fontsize=13,
        )
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        path = out_dir / f"s4_{axis}_{angle}.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Saved: {path}")


def plot_summary_delta(results: list[dict], out_dir: Path) -> None:
    """3x3 grid of self-equivariance delta maps."""
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    for ax, res in zip(axes.flat, results):
        delta = res["pred_rot"] - res["pred_ref_rot"]
        mid_z = delta.shape[2] // 2
        vmax_d = max(float(np.abs(delta[:, :, mid_z]).max()), 1e-6)
        im = ax.imshow(delta[:, :, mid_z].T, origin="lower", cmap="RdBu_r",
                       vmin=-vmax_d, vmax=vmax_d)
        ax.set_title(
            f"{res['angle']} deg {res['axis']} | self MAE={res['self']['mae_crop']:.5f}",
            fontsize=10,
        )
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        plt.colorbar(im, ax=ax, fraction=0.046)
    plt.suptitle("S4 self-equivariance delta maps (CH4)", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    path = out_dir / "s4_self_delta_all.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_bar(results: list[dict], out_dir: Path) -> None:
    """Bar chart comparing self and target MAE across rotations."""
    labels = [f"{r['axis']}{r['angle']}" for r in results]
    self_mae = [r["self"]["mae_crop"] for r in results]
    target_mae = [r["target"]["mae_crop"] for r in results]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, self_mae, width, label="self-equivariance", color="steelblue")
    ax.bar(x + width / 2, target_mae, width, label="target-equivariance", color="darkorange")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("MAE (e/A^3)")
    ax.set_title("S4 equivariance: self vs target MAE (CH4)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = out_dir / "s4_equivariance_bar.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ── Main ─────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="S4 equivariance test for ARG-Unet")
    p.add_argument("--exp-name", type=str, required=True)
    p.add_argument("--mol-key", type=str, default="dsgdb9nsd_000001")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--target-h5", type=str,
                   default="/home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5")
    p.add_argument("--raw-h5", type=str,
                   default="/home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5")
    p.add_argument("--sad-h5", type=str,
                   default="/home/jaelani/gpaw-qm9/dataset/gpaw_qm9_sad_grids_hgh_133k.h5")
    args = p.parse_args()

    device = torch.device(args.device)
    exp_dir = _project_root / "models" / "experiments" / args.exp_name

    # Load model
    print(f"=== S4 Equivariance Test: {args.exp_name} ===")
    model = load_model(exp_dir, device)

    # Load CH4 data
    key = args.mol_key
    with h5py.File(args.target_h5, "r") as ft, \
         h5py.File(args.raw_h5, "r") as fr, \
         h5py.File(args.sad_h5, "r") as fs:
        n_true = np.asarray(ft[key]["n_pseudo"], dtype=np.float32)
        sad = np.asarray(fs[key]["sad"], dtype=np.float32)
        numbers = np.asarray(fr[key]["numbers"], dtype=np.int32)
        cell = np.asarray(ft[key].attrs["cell_angstrom"], dtype=np.float32)
        grid_spacing = float(ft[key].attrs["grid_spacing_angstrom"])
        formula = str(ft[key].attrs.get("formula", "unknown"))
        if isinstance(formula, bytes):
            formula = formula.decode()

    shape = n_true.shape
    n_true_sum = float(n_true.sum())
    composition = torch.tensor(
        [[(numbers == z).sum() for z in ELEMENTS]], dtype=torch.float32
    ).to(device)

    print(f"  Molecule: {key} ({formula})")
    print(f"  Shape: {shape}, Grid spacing: {grid_spacing:.3f} A")
    print(f"  Cell: {cell[0,0]:.3f} x {cell[1,1]:.3f} x {cell[2,2]:.3f} A")
    print(f"  n_pseudo sum: {n_true_sum:.4f}")
    print(f"  Composition: {composition.cpu().numpy().astype(int).tolist()}")

    # Baseline prediction from original SAD
    sad_t = torch.from_numpy(sad)[None, None].to(device)
    with torch.no_grad():
        residual_orig = model(sad_t, composition).squeeze().cpu().numpy().astype(np.float32)
    pred_orig = postprocess_prediction(sad, residual_orig, n_true_sum)

    # Baseline metrics
    baseline_m = pair_metrics(pred_orig, n_true)
    print(f"\n  Baseline: MAE={baseline_m['mae_crop']:.6f}  R2={baseline_m['r2_crop']:.6f}")

    # Run 9 rotations
    out_dir = exp_dir / "results" / "equivariance-s4"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    print(f"\n{'Axis':>4} {'Angle':>6} {'RotShape':>14} "
          f"{'Self MAE':>10} {'Self R2':>10} {'Self Max':>10} "
          f"{'Tgt MAE':>11} {'Tgt R2':>10} {'Tgt Max':>11}")
    print("=" * 110)

    for axis, angle in ROTATIONS:
        rot_shape = get_rotated_shape(shape, axis, angle)

        # Rotate grids (exact integer permutation via np.rot90)
        sad_rot = rotate_grid_forward(sad, axis, angle)
        target_rot = rotate_grid_forward(n_true, axis, angle)
        pred_ref_rot = rotate_grid_forward(pred_orig, axis, angle)

        # Predict from rotated SAD
        sad_rot_t = torch.from_numpy(sad_rot)[None, None].to(device)
        with torch.no_grad():
            residual_rot = model(sad_rot_t, composition).squeeze().cpu().numpy().astype(np.float32)
        pred_rot = postprocess_prediction(sad_rot, residual_rot, n_true_sum)

        # Metrics
        self_m = pair_metrics(pred_rot, pred_ref_rot)
        target_m = pair_metrics(pred_rot, target_rot)

        results.append({
            "axis": axis,
            "angle": angle,
            "rot_shape": rot_shape,
            "pred_rot": pred_rot,
            "pred_ref_rot": pred_ref_rot,
            "target_rot": target_rot,
            "self": self_m,
            "target": target_m,
        })

        shape_str = "x".join(str(s) for s in rot_shape)
        print(f"{axis:>4} {angle:>6} {shape_str:>14} "
              f"{self_m['mae_crop']:>10.6f} {self_m['r2_crop']:>10.6f} {self_m['max_crop']:>10.6f} "
              f"{target_m['mae_crop']:>11.6f} {target_m['r2_crop']:>10.6f} {target_m['max_crop']:>11.6f}")

    print("=" * 110)

    # Summary
    self_maes = [r["self"]["mae_crop"] for r in results]
    self_r2s = [r["self"]["r2_crop"] for r in results]
    tgt_maes = [r["target"]["mae_crop"] for r in results]
    tgt_r2s = [r["target"]["r2_crop"] for r in results]

    print(f"\nSummary over {len(results)} rotations:")
    print(f"  Self   MAE: mean={np.mean(self_maes):.6f}  std={np.std(self_maes):.6f}  "
          f"min={np.min(self_maes):.6f}  max={np.max(self_maes):.6f}")
    print(f"  Self   R2:  mean={np.mean(self_r2s):.6f}  min={np.min(self_r2s):.6f}")
    print(f"  Target MAE: mean={np.mean(tgt_maes):.6f}  std={np.std(tgt_maes):.6f}  "
          f"min={np.min(tgt_maes):.6f}  max={np.max(tgt_maes):.6f}")
    print(f"  Target R2:  mean={np.mean(tgt_r2s):.6f}  min={np.min(tgt_r2s):.6f}")

    # Plots
    print("\nGenerating plots...")
    plot_rotation_detail(results, out_dir, [("Z", 90), ("Z", 180), ("X", 90), ("Y", 90)])
    plot_summary_delta(results, out_dir)
    plot_bar(results, out_dir)

    # Save metrics JSON
    metrics = {
        "molecule": key,
        "formula": formula,
        "shape": list(shape),
        "baseline": baseline_m,
        "rotations": [
            {
                "axis": r["axis"],
                "angle": r["angle"],
                "rot_shape": list(r["rot_shape"]),
                "self": r["self"],
                "target": r["target"],
            }
            for r in results
        ],
        "summary": {
            "self_mae_mean": float(np.mean(self_maes)),
            "self_mae_std": float(np.std(self_maes)),
            "self_r2_mean": float(np.mean(self_r2s)),
            "target_mae_mean": float(np.mean(tgt_maes)),
            "target_mae_std": float(np.std(tgt_maes)),
            "target_r2_mean": float(np.mean(tgt_r2s)),
        },
    }
    metrics_path = out_dir / "s4_equivariance_metrics.json"
    with open(metrics_path, "w") as fh:
        json.dump(metrics, fh, indent=2)
    print(f"  Saved: {metrics_path}")

    print(f"\nAll results saved under: {out_dir}")


if __name__ == "__main__":
    main()
