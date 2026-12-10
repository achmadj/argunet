#!/usr/bin/env python
"""Density evaluation for Attention Res-U-Net (option-B Gaussian ablation copy).

Supports both input modes:
  --input-mode sad       1-channel total SAD (canonical behavior)
  --input-mode gaussian  6-channel Gaussian representation (6ch --gaussian-h5)
                         reference rho_G = sum of the five species channels
                         reconstruction n_pred = rho_G + residual_pred with
                         the same valence normalization as training.

Density source (mutually exclusive):
  --on-the-fly              model forward on CPU/GPU (default)
  --from-h5 PATH            load n_pred grids from a previous prediction H5

Usage:
  # Paper test, Gaussian ablation, on-the-fly
  python ablation-gaussian/scripts/eval_val_attn_resunet.py \\
      --mode test --exp-name attn-resunet-paper-botk5-gaussian-v1-a100 \\
      --device cuda --input-mode gaussian --gaussian-h5 ...
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from models.model import AttentionResUNetSADModel
from models.splits import (
    common_h5_keys,
    legacy_eval_val_keys,
    load_molecule_keys,
    membership_from_datasplits,
    read_split_keys,
)

ELEMENTS = (1, 6, 7, 8, 9)
DEFAULT_PAPER_TEST_KEYS = _project_root / ".tmp" / "paper_qm9_test_keys.json"
DEFAULT_PAPER_VAL_KEYS = _project_root / ".tmp" / "paper_qm9_val_keys.json"
DEFAULT_DATASPLITS = _project_root / ".tmp" / "datasplits.json"
GAUSSIAN_CONFIG = {
    "sigma_A": [0.5, 0.9, 0.85, 0.8, 0.75],
    "z_weight": True,
    "background": True,
    "centering": "Atoms.center(vacuum=4.0*Bohr)",
}


def _load_n_pred_from_h5(fpred: h5py.File, key: str) -> np.ndarray:
    """Load predicted density for one molecule from a prediction H5."""
    if key not in fpred:
        raise KeyError(f"Missing key in pred H5: {key}")
    obj = fpred[key]
    if isinstance(obj, h5py.Dataset):
        return np.asarray(obj, dtype=np.float32)
    if "n_pred" in obj:
        return np.asarray(obj["n_pred"], dtype=np.float32)
    raise KeyError(f"No n_pred dataset under key={key}")


def _r2_score(pred: np.ndarray, true: np.ndarray) -> float:
    ss_res = float(((pred - true) ** 2).sum())
    ss_tot = float(((true - true.mean()) ** 2).sum())
    return 1.0 - ss_res / (ss_tot + 1e-12)


def _ece_score(pred: np.ndarray, true: np.ndarray) -> float:
    return abs(float(pred.sum()) - float(true.sum())) / float(true.sum()) * 100.0


def get_val_keys(
    all_keys: list[str],
    training_h5: str,
    train_frac: float = 0.80,
    val_frac: float = 0.20,
    seed: int = 42,
) -> list[str]:
    """Pre-manifest fallback: formula-stratified val keys (historical eval path)."""
    with h5py.File(training_h5, "r") as ft:
        hgh_keys = set(ft.keys())
        formulas: dict[str, str] = {}
        for key in all_keys:
            if key in hgh_keys:
                formulas[key] = str(np.asarray(ft[key].attrs["formula"]))
    val_keys = legacy_eval_val_keys(all_keys, formulas, train_frac, val_frac, seed)
    n_train_est = len(formulas) - len(val_keys)
    print(f"  Split (legacy fallback): train≈{n_train_est} val={len(val_keys)}", flush=True)
    return val_keys


def resolve_eval_keys(
    mode: str,
    exp_dir: Path,
    args: argparse.Namespace,
) -> tuple[list[str], str, str]:
    """Return (keys, split_label, sad_h5_path) for density evaluation."""
    if mode == "custom":
        if not args.custom_keys_json:
            raise ValueError("--custom-keys-json required for custom mode")
        keys = load_molecule_keys(args.custom_keys_json)
        if not keys:
            raise ValueError(f"Empty custom key list: {args.custom_keys_json}")
        sad_h5 = args.custom_sad_h5 or args.sad_h5
        if args.density_source == "on-the-fly" and args.input_mode == "sad" and not Path(sad_h5).is_file():
            raise FileNotFoundError(
                f"SAD H5 required for custom on-the-fly: pass --custom-sad-h5 or --sad-h5 ({sad_h5})"
            )
        return keys, "gen-test", sad_h5

    if mode not in {"val", "test"}:
        raise ValueError(f"Unsupported mode: {mode}")

    role = "val" if mode == "val" else "test"
    split_label = role
    sad_h5 = args.sad_h5 or ""

    # 1) Experiment manifest (written by train.py)
    manifest_keys = read_split_keys(exp_dir, role)
    if manifest_keys is not None:
        if not manifest_keys:
            raise ValueError(
                f"Experiment {exp_dir.name} has empty split_{role}_keys.json. "
                f"Re-train with paper/external splits or pass --split-keys-json."
            )
        print(f"  Keys from experiment manifest: split_{role}_keys.json ({len(manifest_keys)})", flush=True)
        return manifest_keys, split_label, sad_h5

    # 2) Explicit single list
    if args.split_keys_json:
        keys = load_molecule_keys(args.split_keys_json)
        if not keys:
            raise ValueError(f"Empty --split-keys-json: {args.split_keys_json}")
        print(f"  Keys from --split-keys-json ({len(keys)})", flush=True)
        return keys, split_label, sad_h5

    # 3) datasplits.json
    datasplits_path = args.datasplits_json
    if datasplits_path:
        available = common_h5_keys(args.training_h5, args.raw_h5, args.sad_h5)
        membership = membership_from_datasplits(datasplits_path, available)
        keys = membership.val_keys if role == "val" else membership.test_keys
        print(f"  Keys from datasplits ({role}={len(keys)})", flush=True)
        return keys, split_label, sad_h5

    # 4) Default paper key artifacts
    default_paper = DEFAULT_PAPER_VAL_KEYS if role == "val" else DEFAULT_PAPER_TEST_KEYS
    if default_paper.is_file():
        if role == "test":
            keys = load_molecule_keys(default_paper)
            assert keys is not None
            print(f"  Keys from default paper list {default_paper.name} ({len(keys)})", flush=True)
            return keys, split_label, sad_h5

    if role == "test" and DEFAULT_DATASPLITS.is_file():
        available = common_h5_keys(args.training_h5, args.raw_h5, args.sad_h5)
        membership = membership_from_datasplits(DEFAULT_DATASPLITS, available)
        print(f"  Keys from default datasplits test ({len(membership.test_keys)})", flush=True)
        return membership.test_keys, split_label, sad_h5

    # 5) Legacy val-only stratified fallback
    if role != "val":
        raise FileNotFoundError(
            "No test key source found. Provide logs/split_test_keys.json, "
            "--split-keys-json, --datasplits-json, or run scripts/prepare_paper_splits.py."
        )
    if not Path(args.keys_json).is_file():
        raise FileNotFoundError(args.keys_json)
    all_keys = load_molecule_keys(args.keys_json)
    if not all_keys:
        raise ValueError(f"Empty keys JSON: {args.keys_json}")
    print(f"  Total pool keys: {len(all_keys)} (legacy stratified val)", flush=True)
    val_keys = get_val_keys(
        all_keys, args.training_h5, args.train_split, args.val_split, args.seed,
    )
    return val_keys, split_label, sad_h5


def load_model(
    exp_dir: Path,
    device: torch.device,
    in_channels: int = 1,
    base_channels: int = 64,
    n_bottleneck_blocks: int = 8,
    film_dim: int = 16,
    norm_mode: str = "scale_only",
    output_act: str = "identity",
    res_block_type: str = "dense",
    kernel_size: int = 3,
    bottleneck_ratio: int = 4,
    use_attention: bool = True,
    global_stats_path: str | None = None,
) -> AttentionResUNetSADModel:
    ckpt_path = exp_dir / "checkpoints" / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    config_path = exp_dir / "logs" / "run_config.json"
    if config_path.is_file():
        with open(config_path) as handle:
            config = json.load(handle)
        base_channels = int(config.get("base_channels", base_channels))
        n_bottleneck_blocks = int(config.get("n_bottleneck_blocks", n_bottleneck_blocks))
        film_dim = int(config.get("film_dim", film_dim))
        norm_mode = str(config.get("norm_mode", norm_mode))
        output_act = str(config.get("output_act", output_act))
        res_block_type = str(config.get("res_block_type", res_block_type))
        kernel_size = int(config.get("kernel_size", kernel_size))
        bottleneck_ratio = int(config.get("bottleneck_ratio", bottleneck_ratio))
        use_attention = not bool(config.get("no_attention", False))

    model = AttentionResUNetSADModel(
        in_channels=in_channels,
        base_channels=base_channels,
        global_stats_path=global_stats_path,
        norm_mode=norm_mode,
        output_act=output_act,
        use_checkpoint=False,
        n_bottleneck_blocks=n_bottleneck_blocks,
        film_dim=film_dim,
        res_block_type=res_block_type,
        kernel_size=kernel_size,
        bottleneck_ratio=bottleneck_ratio,
        use_attention=use_attention,
    )
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Checkpoint: {ckpt_path}", flush=True)
    print(f"  Parameters: {n_params:,}", flush=True)
    print(f"  global_std: {model.global_std.tolist()}", flush=True)
    return model


def composition_from_numbers(numbers: np.ndarray) -> torch.Tensor:
    counts = [(numbers == z).sum() for z in ELEMENTS]
    return torch.tensor([counts], dtype=torch.float32)


def run_density(
    model: AttentionResUNetSADModel | None,
    device: torch.device,
    keys: list[str],
    sad_h5: str,
    training_h5: str,
    raw_h5: str,
    out_path: Path,
    split_label: str,
    exp_name: str,
    residual: bool = True,
    norm_valence: bool = True,
    density_source: str = "on-the-fly",
    from_h5: str | None = None,
    save_pred_h5: str | None = None,
    valence_act: str = "softplus",
    normalize_electrons: float | None = None,
    normalize_electrons_from_attrs: bool = False,
    input_mode: str = "sad",
    gaussian_h5: str | None = None,
    in_channels: int = 1,
) -> dict:
    print(f"  Evaluating density on {len(keys)} mols ...", flush=True)
    print(f"  density_source: {density_source}", flush=True)
    print(f"  input_mode: {input_mode}", flush=True)
    if from_h5:
        print(f"  from_h5: {from_h5}", flush=True)
    if save_pred_h5:
        print(f"  save_pred_h5: {save_pred_h5}", flush=True)

    on_the_fly = density_source == "on-the-fly"
    fsad = h5py.File(sad_h5, "r") if (on_the_fly and input_mode == "sad") else None
    fgauss = h5py.File(gaussian_h5, "r") if (on_the_fly and input_mode == "gaussian") else None
    ftrain = h5py.File(training_h5, "r")
    fraw = h5py.File(raw_h5, "r") if on_the_fly else None
    fpred_in = h5py.File(from_h5, "r") if density_source == "from-h5" else None
    fpred_out = None
    if save_pred_h5:
        if not on_the_fly:
            raise ValueError("--save-pred-h5 only valid with --on-the-fly")
        Path(save_pred_h5).parent.mkdir(parents=True, exist_ok=True)
        fpred_out = h5py.File(save_pred_h5, "w")
        fpred_out.attrs["experiment"] = exp_name
        fpred_out.attrs["split"] = split_label
        fpred_out.attrs["residual"] = residual
        fpred_out.attrs["norm_valence"] = norm_valence
        fpred_out.attrs["input_mode"] = input_mode
        if normalize_electrons is not None:
            fpred_out.attrs["normalize_electrons"] = normalize_electrons
        fpred_out.attrs["normalize_electrons_from_attrs"] = normalize_electrons_from_attrs

    per_mol = []
    t0 = time.time()

    for i, key in enumerate(keys):
        n_true = np.asarray(ftrain[key]["n_pseudo"], dtype=np.float32)
        formula = str(np.asarray(ftrain[key].attrs["formula"]))

        if density_source == "from-h5":
            assert fpred_in is not None
            n_pred = _load_n_pred_from_h5(fpred_in, key)
        else:
            assert model is not None and fraw is not None
            numbers = np.asarray(fraw[key]["numbers"], dtype=np.int32)
            composition = composition_from_numbers(numbers).to(device)

            if input_mode == "sad":
                assert fsad is not None
                sad = np.asarray(fsad[key]["sad"], dtype=np.float32)
                input_grid = torch.from_numpy(sad[None, None])          # [1,1,D,H,W]
                reference = sad                                         # [D,H,W]
            else:
                assert fgauss is not None
                channels = np.asarray(fgauss[key]["channels"], dtype=np.float32)
                if channels.shape != (6, *n_true.shape):
                    raise ValueError(f"Gaussian store shape mismatch for {key}: {channels.shape}")
                input_grid = torch.from_numpy(channels[None])           # [1,6,D,H,W]
                reference = channels[:5].sum(axis=0).astype(np.float32)  # [D,H,W], no bg

            input_grid = input_grid.to(device)
            with torch.no_grad():
                residual_pred = model(input_grid, composition).squeeze().cpu().numpy().astype(np.float32)
            if residual_pred.shape != n_true.shape:
                raise ValueError(f"model output shape {residual_pred.shape} != target {n_true.shape} for {key}")

            if norm_valence and residual:
                total_pred = reference + residual_pred
                act_fn = F.relu if valence_act == "relu" else F.softplus
                total_pred_pos = act_fn(torch.from_numpy(total_pred)).numpy().astype(np.float32)
                if normalize_electrons is None and not normalize_electrons_from_attrs:
                    sum_target = float(n_true.sum())
                else:
                    cell = np.asarray(ftrain[key].attrs["cell_angstrom"], dtype=np.float64)
                    voxel_volume = abs(float(np.linalg.det(cell))) / float(np.prod(n_true.shape))
                    if voxel_volume <= 0.0:
                        raise ValueError(f"Invalid cell volume for {key}: {cell}")
                    if normalize_electrons_from_attrs:
                        n_electrons = float(ftrain[key].attrs["n_electrons_valence"])
                    else:
                        n_electrons = float(normalize_electrons)
                    sum_target = n_electrons / voxel_volume
                sum_pred = float(total_pred_pos.sum())
                n_pred = total_pred_pos * (sum_target / max(sum_pred, 1e-6))
            elif residual:
                n_pred = reference + residual_pred
            else:
                n_pred = residual_pred

            if fpred_out is not None:
                grp = fpred_out.create_group(key)
                grp.create_dataset("n_pred", data=n_pred, dtype="float32", compression="lzf")
                grp.attrs["formula"] = formula

        diff = np.abs(n_pred - n_true)
        mae = float(diff.mean())
        mse = float(((n_pred - n_true) ** 2).mean())
        rmse = float(np.sqrt(mse))
        sum_diff = float(diff.sum())
        sum_true = float(np.abs(n_true).sum())
        eps_mae = (sum_diff / sum_true) * 100.0 if sum_true > 0 else 0.0
        r2 = _r2_score(n_pred, n_true)
        ece = _ece_score(n_pred, n_true)

        per_mol.append({
            "key": key,
            "formula": formula,
            "mae": mae,
            "mse": mse,
            "rmse": rmse,
            "eps_mae_pct": eps_mae,
            "r2": r2,
            "ece_pct": ece,
        })

        if (i + 1) % 100 == 0 or (i + 1) == len(keys):
            elapsed = time.time() - t0
            rate = (i + 1) / max(elapsed, 1e-9)
            eta = (len(keys) - i - 1) / rate
            print(
                f"    [{i+1:>5}/{len(keys)}] mae={mae:.6f}  eps={eps_mae:.3f}%  "
                f"ece={ece:.3f}%  ({elapsed:.0f}s, ETA {eta:.0f}s)",
                flush=True,
            )

    if fsad is not None:
        fsad.close()
    if fgauss is not None:
        fgauss.close()
    ftrain.close()
    if fraw is not None:
        fraw.close()
    if fpred_in is not None:
        fpred_in.close()
    if fpred_out is not None:
        fpred_out.close()
        print(f"  Saved pred grids: {save_pred_h5}", flush=True)
    dt = time.time() - t0

    eps_arr = np.array([m["eps_mae_pct"] for m in per_mol])
    mae_arr = np.array([m["mae"] for m in per_mol])
    ece_arr = np.array([m["ece_pct"] for m in per_mol])
    r2_arr = np.array([m["r2"] for m in per_mol])

    print(f"\n  {'─' * 60}", flush=True)
    print(f"  ε-MAE  mean: {eps_arr.mean():.4f}%   median: {np.median(eps_arr):.4f}%", flush=True)
    print(
        f"  ε-MAE  P5:   {np.percentile(eps_arr, 5):.4f}%   "
        f"P95: {np.percentile(eps_arr, 95):.4f}%",
        flush=True,
    )
    print(f"  MAE    mean: {mae_arr.mean():.6f} e/Å³", flush=True)
    print(f"  ECE    mean: {ece_arr.mean():.4f}%   median: {np.median(ece_arr):.4f}%", flush=True)
    print(f"  R²     mean: {r2_arr.mean():.6f}", flush=True)
    print(f"  Time:  {dt:.0f}s  ({dt / max(len(keys), 1):.3f}s/mol)", flush=True)
    print(f"  {'─' * 60}", flush=True)

    result = {
        "experiment": exp_name,
        "phase": "density",
        "split": split_label,
        "n_mols": len(keys),
        "elapsed_seconds": dt,
        "density_source": density_source,
        "from_h5": from_h5,
        "save_pred_h5": save_pred_h5,
        "residual": residual,
        "norm_valence": norm_valence,
        "valence_act": valence_act,
        "in_channels": in_channels,
        "input_mode": input_mode,
        "reference_mode": "gaussian_species_sum" if input_mode == "gaussian" else "total_sad",
        "gaussian_config": GAUSSIAN_CONFIG if input_mode == "gaussian" else None,
        "eps_mae_mean_pct": float(eps_arr.mean()),
        "eps_mae_std_pct": float(eps_arr.std(ddof=1)) if len(eps_arr) > 1 else 0.0,
        "eps_mae_median_pct": float(np.median(eps_arr)),
        "eps_mae_percentiles": {
            "P5": float(np.percentile(eps_arr, 5)),
            "P25": float(np.percentile(eps_arr, 25)),
            "P50": float(np.percentile(eps_arr, 50)),
            "P75": float(np.percentile(eps_arr, 75)),
            "P95": float(np.percentile(eps_arr, 95)),
            "P99": float(np.percentile(eps_arr, 99)),
        },
        "global_mean_mae": float(mae_arr.mean()),
        "mae_std": float(mae_arr.std(ddof=1)) if len(mae_arr) > 1 else 0.0,
        "mae_median": float(np.median(mae_arr)),
        "ece_mean_pct": float(ece_arr.mean()),
        "ece_median_pct": float(np.median(ece_arr)),
        "r2_mean": float(r2_arr.mean()),
        "per_molecule": per_mol,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as handle:
        json.dump(result, handle, indent=2)
    print(f"  Saved: {out_path}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Attention Res-U-Net density evaluation (option-B ablation)")
    parser.add_argument("--mode", choices=["val", "test", "custom"], default="val")
    parser.add_argument("--exp-name", default=None, required=True)
    parser.add_argument(
        "--training-h5",
        default="/home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5",
    )
    parser.add_argument(
        "--raw-h5",
        default="/home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5",
    )
    parser.add_argument("--sad-h5", default=None,
                        help="SAD H5 (sad mode only; ignored for gaussian mode)")
    parser.add_argument(
        "--keys-json",
        default=None,
        help="Legacy pool JSON for pre-manifest val stratified fallback",
    )
    parser.add_argument("--split-keys-json", default=None, help="Explicit key list for --mode val|test")
    parser.add_argument("--datasplits-json", default=None, help="Paper datasplits.json for val/test membership")
    parser.add_argument("--custom-keys-json", default=None)
    parser.add_argument(
        "--custom-sad-h5",
        default=None,
        help="Optional SAD H5 for custom mode; defaults to --sad-h5 when omitted",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-threads", type=int, default=16)
    parser.add_argument("--train-split", type=float, default=0.80)
    parser.add_argument("--val-split", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-channels", type=int, default=64)
    parser.add_argument("--n-bottleneck-blocks", type=int, default=8)
    parser.add_argument("--film-dim", type=int, default=16)
    parser.add_argument("--no-residual", action="store_true")
    parser.add_argument("--no-norm-valence", action="store_true")
    parser.add_argument(
        "--normalize-electrons",
        type=float,
        default=None,
        metavar="N",
        help=(
            "Normalize positive predicted density to N electrons using the cell/grid volume "
            "instead of the target density integral (target-free inference)."
        ),
    )
    parser.add_argument(
        "--normalize-electrons-from-attrs",
        action="store_true",
        help=(
            "Normalize each molecule to its HGH valence-electron count stored in "
            "the target H5 attrs; target density values are not used for this normalization."
        ),
    )
    parser.add_argument("--out-suffix", default="")
    parser.add_argument("--max-mols", type=int, default=0, help="Optional cap for smoke tests")
    dens = parser.add_mutually_exclusive_group()
    dens.add_argument(
        "--on-the-fly",
        dest="density_source",
        action="store_const",
        const="on-the-fly",
        help="Predict density via model forward (default)",
    )
    dens.add_argument(
        "--from-h5",
        dest="from_h5",
        default=None,
        metavar="PATH",
        help="Load n_pred from prediction H5 instead of model forward",
    )
    parser.add_argument(
        "--save-pred-h5",
        default=None,
        metavar="PATH",
        help="When --on-the-fly, also write n_pred grids to this H5",
    )
    parser.set_defaults(density_source="on-the-fly")
    parser.add_argument("--input-mode", choices=("sad", "gaussian"), default="sad")
    parser.add_argument("--gaussian-h5", default=None,
                        help="Precomputed Gaussian representation store (gaussian mode)")
    args = parser.parse_args()

    if args.normalize_electrons is not None and args.normalize_electrons_from_attrs:
        parser.error("--normalize-electrons and --normalize-electrons-from-attrs are mutually exclusive")

    if args.from_h5:
        args.density_source = "from-h5"
    if args.density_source == "from-h5" and args.save_pred_h5:
        parser.error("--save-pred-h5 cannot be combined with --from-h5")
    if args.input_mode == "gaussian" and args.density_source == "on-the-fly" and not args.gaussian_h5:
        parser.error("--input-mode gaussian (on-the-fly) requires --gaussian-h5")

    torch.set_num_threads(max(args.num_threads, 1))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    exp_dir = _project_root / "models" / "experiments" / args.exp_name
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")

    print(f"Experiment: {args.exp_name}", flush=True)
    print(f"Device: {device}  threads={torch.get_num_threads()}", flush=True)
    print(f"Training H5: {args.training_h5}", flush=True)
    print(f"Raw H5: {args.raw_h5}", flush=True)
    print(f"Mode: {args.mode}", flush=True)
    print(f"density_source: {args.density_source}", flush=True)
    print(flush=True)

    if not Path(args.training_h5).exists():
        raise FileNotFoundError(args.training_h5)
    if args.density_source == "on-the-fly" and not Path(args.raw_h5).exists():
        raise FileNotFoundError(args.raw_h5)
    if args.density_source == "from-h5":
        if not args.from_h5 or not Path(args.from_h5).exists():
            raise FileNotFoundError(args.from_h5 or "--from-h5 PATH required")

    model = None
    valence_act = "softplus"
    in_channels = 1
    global_stats_path: str | None = None
    if args.density_source == "on-the-fly":
        # run_config.json records input_mode/input_channels; keep a hard CLI
        # override possible but verify consistency when present.
        cfg_input_mode = None
        config_path = exp_dir / "logs" / "run_config.json"
        if config_path.is_file():
            with open(config_path) as handle:
                cfg = json.load(handle)
            cfg_input_mode = str(cfg.get("input_mode", "sad"))
            valence_act = str(cfg.get("valence_act", "softplus"))
        if cfg_input_mode is not None and cfg_input_mode != args.input_mode:
            raise ValueError(
                f"--input-mode {args.input_mode} does not match run_config input_mode={cfg_input_mode}"
            )
        in_channels = 6 if args.input_mode == "gaussian" else 1
        stats_p = exp_dir / "global_stats.pt"
        global_stats_path = str(stats_p) if stats_p.exists() else None
        model = load_model(
            exp_dir,
            device,
            in_channels=in_channels,
            base_channels=args.base_channels,
            n_bottleneck_blocks=args.n_bottleneck_blocks,
            film_dim=args.film_dim,
            global_stats_path=global_stats_path,
        )
    residual = not args.no_residual
    norm_valence = not args.no_norm_valence
    print(f"residual: {residual}", flush=True)
    print(f"norm_valence: {norm_valence}", flush=True)
    print(f"valence_act: {valence_act}", flush=True)
    print(f"input_mode: {args.input_mode} (in_channels={in_channels})", flush=True)
    print(f"normalize_electrons: {args.normalize_electrons}", flush=True)
    print(f"normalize_electrons_from_attrs: {args.normalize_electrons_from_attrs}", flush=True)
    print(flush=True)

    try:
        keys, split_label, _sad_h5 = resolve_eval_keys(args.mode, exp_dir, args)
    except ValueError as exc:
        parser.error(str(exc))

    if args.density_source == "on-the-fly" and args.input_mode == "sad" and not Path(args.sad_h5).is_file():
        raise FileNotFoundError(args.sad_h5)
    if args.density_source == "on-the-fly" and args.input_mode == "gaussian" and not Path(args.gaussian_h5).is_file():
        raise FileNotFoundError(args.gaussian_h5)
    if args.max_mols > 0:
        keys = keys[: args.max_mols]
    print(f"Eval keys ({split_label}): {len(keys)}", flush=True)

    if split_label == "val":
        out_dir = exp_dir / "results" / "val-full"
        out_name = f"val_density_metrics{args.out_suffix}.json"
    elif split_label == "test":
        out_dir = exp_dir / "results" / "test-full"
        out_name = f"test_density_metrics{args.out_suffix}.json"
    else:
        out_dir = exp_dir / "results" / "gen-test"
        out_name = f"gen_test_density_metrics{args.out_suffix}.json"

    run_density(
        model, device, keys, args.sad_h5 or "", args.training_h5, args.raw_h5,
        out_dir / out_name, split_label, args.exp_name,
        residual=residual, norm_valence=norm_valence,
        density_source=args.density_source, from_h5=args.from_h5,
        save_pred_h5=args.save_pred_h5, valence_act=valence_act,
        normalize_electrons=args.normalize_electrons,
        normalize_electrons_from_attrs=args.normalize_electrons_from_attrs,
        input_mode=args.input_mode, gaussian_h5=args.gaussian_h5,
        in_channels=in_channels,
    )

    print(flush=True)
    print("═" * 60, flush=True)
    print("  EVAL DONE", flush=True)
    print("═" * 60, flush=True)


if __name__ == "__main__":
    main()