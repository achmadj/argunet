#!/usr/bin/env python
"""Attention Res-U-Net HGH density injection evaluation: energy, HOMO, LUMO, gap.

Adapted from jctc-escnn-qm9/scripts/eval_inject_hgh.py for AttentionResUNetSADModel
(composition FiLM + residual SAD + valence normalization).

Resume: per-molecule progress is appended to <out>.jsonl as each mol completes;
on restart, already-finished keys are skipped (crash-safe incremental resume).

Density source (mutually exclusive):
  --on-the-fly              model forward on CPU/GPU (default)
  --from-h5 PATH            load n_pred grids from a previous prediction H5

For each molecule:
  1. Obtain n_pred (on-the-fly model forward OR load from H5).
  2. Load reference E, HOMO, LUMO, gap from HGH H5 attributes (no cold SCF needed).
  3. Inject n_pred into a fresh GPAW(setups="hgh") calculator.
  4. Run fixed-density eigensolver.
  5. Extract predicted E, HOMO, LUMO, gap and compute |Delta| errors.

Usage:
  # Validation split, on-the-fly, shard 0 of 4
  python scripts/eval_inject_attn_resunet.py --mode val --on-the-fly \\
      --shard-idx 0 --shard-total 4

  # Validation inject from cached prediction H5
  python scripts/eval_inject_attn_resunet.py --mode val --from-h5 path/to/val_pred_grids.h5 \\
      --shard-idx 0 --shard-total 4

  # Paper / held-out test
  python scripts/eval_inject_attn_resunet.py --mode test --on-the-fly \\
      --shard-idx 0 --shard-total 4

  # Custom / gen-test
  python scripts/eval_inject_attn_resunet.py --mode custom \\
      --custom-keys-json .tmp/gen_test_5k_keys_100k.json \\
      --custom-sad-h5 .tmp/gen_test_5k_sad_100k.h5 \\
      --shard-idx 0 --shard-total 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from ase import Atoms
from ase.units import Bohr, Hartree

# Prevent multi-process initialization conflicts when running under SLURM
for _k in list(os.environ.keys()):
    if _k.startswith(("PMIX_", "PMI_", "SLURM_MPI_", "SLURM_PMIX")):
        os.environ.pop(_k, None)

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
DEFAULT_DATASPLITS = _project_root / ".tmp" / "datasplits.json"

# ============================================================================
# Config & paths (mahameru / jaelani defaults)
# ============================================================================

RAW_H5 = "/home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5"
TRAINING_H5 = "/home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5"
SAD_H5 = "/home/jaelani/gpaw-qm9/dataset/gpaw_qm9_sad_grids_hgh_133k.h5"
KEYS_JSON = "/home/jaelani/jctc-escnn-qm9/.tmp/sad_100k_balanced_indices.json"
VACUUM_BOHR = 4.0
GRID_SPACING = 0.2
EIGENSOLVER_MAX_ITERS = 50
EIGENSOLVER_TOL = 1e-8


# ============================================================================
# Helpers
# ============================================================================

def _axis_slice(src_n: int, dst_n: int) -> slice:
    if src_n == dst_n:
        return slice(0, dst_n)
    if src_n == dst_n + 1:
        return slice(1, 1 + dst_n)
    start = (src_n - dst_n) // 2
    return slice(start, start + dst_n)


def _ece_score(pred: np.ndarray, true: np.ndarray) -> float:
    return abs(float(pred.sum()) - float(true.sum())) / float(true.sum()) * 100.0


def _load_n_pred_from_h5(fpred: h5py.File, key: str) -> np.ndarray:
    """Load predicted density for one molecule from a prediction H5.

    Accepts either:
      key/n_pred  (preferred, from eval_val_attn_resunet --save-pred-h5)
      key         as a bare dataset
    """
    if key not in fpred:
        raise KeyError(f"Missing key in pred H5: {key}")
    obj = fpred[key]
    if isinstance(obj, h5py.Dataset):
        return np.asarray(obj, dtype=np.float32)
    if "n_pred" in obj:
        return np.asarray(obj["n_pred"], dtype=np.float32)
    raise KeyError(f"No n_pred dataset under key={key}")


def load_run_config(exp_dir: Path) -> dict:
    rpath = exp_dir / "logs" / "run_config.json"
    if rpath.exists():
        with open(rpath) as f:
            return json.load(f)
    return {}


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
) -> tuple[list[str], str, str | None]:
    """Return (keys, split_label, sad_h5) mirroring density eval membership rules."""
    if mode == "custom":
        if not args.custom_keys_json:
            raise ValueError("--custom-keys-json required for custom mode")
        keys = load_molecule_keys(args.custom_keys_json)
        if not keys:
            raise ValueError(f"Empty custom key list: {args.custom_keys_json}")
        sad_h5 = args.custom_sad_h5 or args.sad_h5
        if args.density_source == "on-the-fly" and not Path(sad_h5).is_file():
            raise FileNotFoundError(
                f"SAD H5 required for custom on-the-fly: pass --custom-sad-h5 or --sad-h5 ({sad_h5})"
            )
        return keys, "gen-test", sad_h5

    if mode not in {"val", "test"}:
        raise ValueError(f"Unsupported mode: {mode}")

    role = "val" if mode == "val" else "test"
    split_label = role
    sad_h5: str | None = args.sad_h5

    manifest_keys = read_split_keys(exp_dir, role)
    if manifest_keys is not None:
        if not manifest_keys:
            raise ValueError(
                f"Experiment {exp_dir.name} has empty split_{role}_keys.json. "
                "Re-train with paper/external splits or pass --split-keys-json."
            )
        print(f"  Keys from experiment manifest: split_{role}_keys.json ({len(manifest_keys)})", flush=True)
        return manifest_keys, split_label, sad_h5

    if args.split_keys_json:
        keys = load_molecule_keys(args.split_keys_json)
        if not keys:
            raise ValueError(f"Empty --split-keys-json: {args.split_keys_json}")
        print(f"  Keys from --split-keys-json ({len(keys)})", flush=True)
        return keys, split_label, sad_h5

    if args.datasplits_json:
        available = common_h5_keys(args.training_h5, args.raw_h5, args.sad_h5)
        membership = membership_from_datasplits(args.datasplits_json, available)
        keys = membership.val_keys if role == "val" else membership.test_keys
        print(f"  Keys from datasplits ({role}={len(keys)})", flush=True)
        return keys, split_label, sad_h5

    if role == "test" and DEFAULT_PAPER_TEST_KEYS.is_file():
        keys = load_molecule_keys(DEFAULT_PAPER_TEST_KEYS)
        assert keys is not None
        print(f"  Keys from default paper list {DEFAULT_PAPER_TEST_KEYS.name} ({len(keys)})", flush=True)
        return keys, split_label, sad_h5

    if role == "test" and DEFAULT_DATASPLITS.is_file():
        available = common_h5_keys(args.training_h5, args.raw_h5, args.sad_h5)
        membership = membership_from_datasplits(DEFAULT_DATASPLITS, available)
        print(f"  Keys from default datasplits test ({len(membership.test_keys)})", flush=True)
        return membership.test_keys, split_label, sad_h5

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


def shard_keys(keys: list[str], idx: int, total: int) -> list[str]:
    return keys[idx::total]


def composition_from_numbers(numbers: np.ndarray) -> torch.Tensor:
    counts = [(numbers == z).sum() for z in ELEMENTS]
    return torch.tensor([counts], dtype=torch.float32)


# ============================================================================
# Model
# ============================================================================

def load_model(
    exp_dir: Path,
    config: dict,
    device: torch.device,
) -> AttentionResUNetSADModel:
    ckpt_path = exp_dir / "checkpoints" / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    in_channels = 1  # single-channel SAD for this experiment
    base_channels = int(config.get("base_channels", 64))
    n_bottleneck_blocks = int(config.get("n_bottleneck_blocks", 8))
    film_dim = int(config.get("film_dim", 16))
    norm_mode = str(config.get("norm_mode", "scale_only"))
    output_act = str(config.get("output_act", "identity"))
    res_block_type = str(config.get("res_block_type", "dense"))
    kernel_size = int(config.get("kernel_size", 3))
    bottleneck_ratio = int(config.get("bottleneck_ratio", 4))
    use_attention = not bool(config.get("no_attention", False))

    # Stats are restored from checkpoint buffers (same as density eval path).
    model = AttentionResUNetSADModel(
        in_channels=in_channels,
        base_channels=base_channels,
        global_stats_path=None,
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


def predict_density(
    model: AttentionResUNetSADModel,
    device: torch.device,
    sad: np.ndarray,
    n_true: np.ndarray,
    numbers: np.ndarray,
    norm_valence: bool,
    residual: bool,
) -> np.ndarray:
    """Forward pass with composition FiLM + residual/valence post-process."""
    composition = composition_from_numbers(numbers).to(device)
    sad_t = torch.from_numpy(sad)[None, None].to(device)
    with torch.no_grad():
        residual_pred = model(sad_t, composition).squeeze().cpu().numpy().astype(np.float32)

    if norm_valence and residual:
        total_pred = sad + residual_pred
        total_pred_pos = F.softplus(torch.from_numpy(total_pred)).numpy().astype(np.float32)
        sum_target = float(n_true.sum())
        sum_pred = float(total_pred_pos.sum())
        n_pred = total_pred_pos * (sum_target / max(sum_pred, 1e-6))
    elif residual:
        n_pred = sad + residual_pred
    else:
        n_pred = residual_pred
    return n_pred


# ============================================================================
# HGH injection
# ============================================================================

def get_homo_lumo_from_calc(calc, n_occupied: int) -> tuple[float, float]:
    eps = calc.get_eigenvalues(spin=0)
    if n_occupied > 0 and n_occupied < len(eps):
        return float(eps[n_occupied - 1]), float(eps[n_occupied])
    fermi = calc.get_fermi_level()
    occ = eps[eps <= fermi + 1e-6]
    unocc = eps[eps > fermi - 1e-6]
    if len(occ) == 0 or len(unocc) == 0:
        n = calc.get_number_of_bands()
        return float(eps[n // 2 - 1]), float(eps[n // 2])
    return float(occ[-1]), float(unocc[0])


def inject_hgh(
    atoms: Atoms,
    n_pred: np.ndarray,
    n_occupied: int,
    gpaw_h: float = GRID_SPACING,
    eigensolver_max_iters: int = EIGENSOLVER_MAX_ITERS,
    eigensolver_tol: float = EIGENSOLVER_TOL,
) -> dict:
    try:
        from gpaw.old.calculator import GPAW
    except ImportError:
        from gpaw import GPAW

    calc = GPAW(
        h=gpaw_h,
        mode="fd",
        xc="PBE",
        setups="hgh",
        spinpol=False,
        occupations={"name": "fermi-dirac", "width": 0.01},
        txt=None,
    )
    atoms.calc = calc
    calc.initialize(atoms)
    if hasattr(calc, "set_positions"):
        calc.set_positions(atoms)
    else:
        calc.initialize_positions(atoms)

    nx, ny, nz = calc.density.nt_sG.shape[1:]
    full = n_pred.astype(np.float64)
    sx = _axis_slice(full.shape[0], nx)
    sy = _axis_slice(full.shape[1], ny)
    sz = _axis_slice(full.shape[2], nz)
    calc.density.nt_sG[0] = full[sx, sy, sz] * (Bohr ** 3)

    calc.density.interpolate_pseudo_density()
    calc.density.calculate_pseudo_charge()
    calc.hamiltonian.update(calc.density)

    prev = None
    n_iters = 0
    converged = False
    for it in range(eigensolver_max_iters):
        calc.wfs.eigensolver.iterate(calc.hamiltonian, calc.wfs)
        eig = calc.get_eigenvalues(spin=0)
        n_iters = it + 1
        if prev is not None and np.max(np.abs(eig - prev)) < eigensolver_tol:
            converged = True
            break
        prev = eig.copy()

    e_entropy = calc.wfs.calculate_occupation_numbers()
    calc.hamiltonian.get_energy(e_entropy, calc.wfs)
    e_total = float(calc.hamiltonian.e_total_free) * Hartree

    homo_pred, lumo_pred = get_homo_lumo_from_calc(calc, n_occupied)
    gap_pred = lumo_pred - homo_pred
    fermi_pred = float(calc.get_fermi_level())

    atoms.calc = None
    del calc

    return {
        "e_pred_eV": e_total,
        "homo_pred_eV": homo_pred,
        "lumo_pred_eV": lumo_pred,
        "gap_pred_eV": gap_pred,
        "fermi_pred_eV": fermi_pred,
        "n_iters": n_iters,
        "converged": converged,
    }


# ============================================================================
# Main eval loop
# ============================================================================

def run_injection(
    model: AttentionResUNetSADModel | None,
    device: torch.device,
    keys: list[str],
    sad_h5: str | None,
    training_h5: str,
    raw_h5: str,
    out_path: Path,
    split_label: str,
    exp_name: str,
    shard_idx: int,
    shard_total: int,
    norm_valence: bool,
    residual: bool,
    density_source: str = "on-the-fly",
    from_h5: str | None = None,
    eigensolver_max_iters: int = EIGENSOLVER_MAX_ITERS,
    eigensolver_tol: float = EIGENSOLVER_TOL,
    key_map: dict[str, str] | None = None,
) -> dict:
    """Run fixed-density single-shot KS injection for a list of keys.

    ``key_map`` (optional) remaps each injection key to the {molecule, dataset}
    used for geometry + reference data: ``key_map[key] = "mol@frame"``, where
    the dataset group ``mol@frame/n_pred`` holds the density. The record keeps
    the injection key. When ``key_map`` is None, keys resolve as before.
    """
    print(f"  Evaluating injection on {len(keys)} mols ...", flush=True)
    print(f"  density_source: {density_source}", flush=True)
    if from_h5:
        print(f"  from_h5: {from_h5}", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fsad = h5py.File(sad_h5, "r") if density_source == "on-the-fly" else None
    ftrain = h5py.File(training_h5, "r")
    fraw = h5py.File(raw_h5, "r")
    fpred_in = h5py.File(from_h5, "r") if density_source == "from-h5" else None

    per_mol = []
    t0 = time.time()

    # --- incremental resume via per-molecule jsonl history -----------------
    history_path = Path(str(out_path) + ".jsonl")
    done_keys: set[str] = set()
    if history_path.exists():
        with open(history_path) as fh_prev:
            for line in fh_prev:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                k = rec.get("key")
                if k:
                    done_keys.add(k)
                    per_mol.append(rec)
        print(
            f"  RESUME: {len(done_keys)} finished mols found in {history_path.name}",
            flush=True,
        )
    fh_hist = None  # opened lazily on first new mol
    # -----------------------------------------------------------------------

    for i, key in enumerate(keys):
        if key in done_keys:
            continue
        record: dict = {"key": key}
        # key_map remaps synthetic per-frame keys to the parent molecule for
        # geometry + reference data; the record keeps the injection key.
        data_key = key_map.get(key, key) if key_map else key
        base_key = data_key.split("@")[0] if "@" in data_key else data_key
        try:
            n_true = np.asarray(ftrain[base_key]["n_pseudo"], dtype=np.float32)

            ref_e = float(ftrain[base_key].attrs["total_energy_hartree"]) * Hartree
            ref_homo = float(ftrain[base_key].attrs["homo_eV"])
            ref_lumo = float(ftrain[base_key].attrs["lumo_eV"])
            ref_gap = float(ftrain[base_key].attrs["gap_eV"])
            n_occupied = int(ftrain[base_key].attrs["n_occupied"])
            formula = str(np.asarray(ftrain[base_key].attrs["formula"]))
            n_atoms = int(ftrain[base_key].attrs.get("num_atoms", 0))
            cell = np.asarray(ftrain[base_key].attrs["cell_angstrom"], dtype=np.float64)

            record["formula"] = formula
            record["n_atoms"] = n_atoms
            record["mol"] = base_key

            positions = np.asarray(fraw[base_key]["positions"], dtype=np.float64)
            numbers = np.asarray(fraw[base_key]["numbers"], dtype=np.int32)

            if density_source == "from-h5":
                assert fpred_in is not None
                n_pred = _load_n_pred_from_h5(fpred_in, data_key)
            else:
                assert model is not None and fsad is not None
                sad = np.asarray(fsad[key]["sad"], dtype=np.float32)
                n_pred = predict_density(
                    model, device, sad, n_true, numbers, norm_valence, residual
                )

            mae = float(np.abs(n_pred - n_true).mean())
            eps_mae = float(np.abs(n_pred - n_true).sum() / np.abs(n_true).sum()) * 100.0
            ece = float(_ece_score(n_pred, n_true))

            atoms = Atoms(numbers=numbers, positions=positions)
            atoms.center(vacuum=VACUUM_BOHR * Bohr)
            atoms.cell = cell

            t_inj0 = time.time()
            inj_result = inject_hgh(
                atoms,
                n_pred,
                n_occupied,
                eigensolver_max_iters=eigensolver_max_iters,
                eigensolver_tol=eigensolver_tol,
            )
            t_inj = time.time() - t_inj0

            e_pred = inj_result["e_pred_eV"]
            homo_pred = inj_result["homo_pred_eV"]
            lumo_pred = inj_result["lumo_pred_eV"]
            gap_pred = inj_result["gap_pred_eV"]

            record.update({
                "ref_e_eV": ref_e,
                "ref_homo_eV": ref_homo,
                "ref_lumo_eV": ref_lumo,
                "ref_gap_eV": ref_gap,
                "e_pred_eV": e_pred,
                "homo_pred_eV": homo_pred,
                "lumo_pred_eV": lumo_pred,
                "gap_pred_eV": gap_pred,
                "delta_e_meV": (e_pred - ref_e) * 1000.0,
                "delta_homo_meV": (homo_pred - ref_homo) * 1000.0,
                "delta_lumo_meV": (lumo_pred - ref_lumo) * 1000.0,
                "delta_gap_meV": (gap_pred - ref_gap) * 1000.0,
                "abs_error_e_meV": abs(e_pred - ref_e) * 1000.0,
                "abs_error_homo_meV": abs(homo_pred - ref_homo) * 1000.0,
                "abs_error_lumo_meV": abs(lumo_pred - ref_lumo) * 1000.0,
                "abs_error_gap_meV": abs(gap_pred - ref_gap) * 1000.0,
                "density_mae": mae,
                "density_eps_mae_pct": eps_mae,
                "density_ece_pct": ece,
                "injection_time_s": t_inj,
                "n_iters": inj_result["n_iters"],
                "converged": inj_result["converged"],
                "status": "ok",
            })
        except Exception as exc:
            record["status"] = "error"
            record["error"] = f"{type(exc).__name__}: {exc}"
            record["traceback"] = traceback.format_exc()
            print(f"  ERROR {key}: {exc}", flush=True)

        per_mol.append(record)

        if fh_hist is None:
            fh_hist = open(history_path, "a")
        fh_hist.write(json.dumps(record) + "\n")
        fh_hist.flush()

        if (i + 1) % 25 == 0 or (i + 1) == len(keys):
            elapsed = time.time() - t0
            rate = (i + 1) / max(elapsed, 1e-9)
            eta = (len(keys) - i - 1) / rate
            ok_so_far = sum(1 for r in per_mol if r.get("status") == "ok")
            print(
                f"    [{i+1:>5}/{len(keys)}] ok={ok_so_far}  "
                f"({elapsed:.0f}s, ETA {eta:.0f}s)",
                flush=True,
            )

    if fsad is not None:
        fsad.close()
    if fh_hist is not None:
        fh_hist.close()
    ftrain.close()
    fraw.close()
    if fpred_in is not None:
        fpred_in.close()
    dt = time.time() - t0

    ok_mols = [r for r in per_mol if r.get("status") == "ok"]
    err_mols = [r for r in per_mol if r.get("status") != "ok"]

    def _pct(arr, q):
        return float(np.percentile(arr, q)) if len(arr) > 0 else float("nan")

    def _stats(arr):
        if len(arr) == 0:
            return {
                "mean": float("nan"), "median": float("nan"), "std": float("nan"),
                "p5": float("nan"), "p25": float("nan"), "p50": float("nan"),
                "p75": float("nan"), "p95": float("nan"), "p99": float("nan"),
            }
        return {
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "std": float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
            "p5": _pct(arr, 5), "p25": _pct(arr, 25),
            "p50": _pct(arr, 50), "p75": _pct(arr, 75),
            "p95": _pct(arr, 95), "p99": _pct(arr, 99),
        }

    e_errs = np.array([r["abs_error_e_meV"] for r in ok_mols])
    homo_errs = np.array([r["abs_error_homo_meV"] for r in ok_mols])
    lumo_errs = np.array([r["abs_error_lumo_meV"] for r in ok_mols])
    gap_errs = np.array([r["abs_error_gap_meV"] for r in ok_mols])

    result = {
        "experiment": exp_name,
        "phase": "hgh_injection",
        "model": "AttentionResUNetSADModel",
        "split": split_label,
        "shard_idx": shard_idx,
        "shard_total": shard_total,
        "n_mols": len(keys),
        "n_ok": len(ok_mols),
        "n_error": len(err_mols),
        "elapsed_seconds": dt,
        "density_source": density_source,
        "from_h5": from_h5,
        "residual": residual,
        "norm_valence": norm_valence,
        "abs_error_e_meV": _stats(e_errs),
        "abs_error_homo_meV": _stats(homo_errs),
        "abs_error_lumo_meV": _stats(lumo_errs),
        "abs_error_gap_meV": _stats(gap_errs),
        "per_molecule": per_mol,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n  {'─'*60}", flush=True)
    print(f"  Shard {shard_idx}/{shard_total}: {len(ok_mols)}/{len(keys)} OK", flush=True)
    if len(e_errs) > 0:
        print(f"  |ΔE|    mean: {e_errs.mean():.1f} meV  median: {np.median(e_errs):.1f} meV", flush=True)
        print(f"  |ΔHOMO|  mean: {homo_errs.mean():.1f} meV  median: {np.median(homo_errs):.1f} meV", flush=True)
        print(f"  |ΔLUMO|  mean: {lumo_errs.mean():.1f} meV  median: {np.median(lumo_errs):.1f} meV", flush=True)
        print(f"  |ΔGap|   mean: {gap_errs.mean():.1f} meV  median: {np.median(gap_errs):.1f} meV", flush=True)
    print(f"  Time: {dt:.0f}s  ({dt/max(len(keys),1):.1f}s/mol)", flush=True)
    print(f"  Saved: {out_path}", flush=True)
    print(f"  {'─'*60}", flush=True)
    return result


# ============================================================================
# CLI
# ============================================================================

def main() -> None:
    p = argparse.ArgumentParser(
        description="Attention Res-U-Net HGH density injection (E, HOMO, LUMO, gap)"
    )
    p.add_argument("--mode", choices=["val", "test", "custom"], default="val")
    p.add_argument("--exp-name", default="attn-resunet-100k-single-sad-a100")
    p.add_argument("--training-h5", default=TRAINING_H5)
    p.add_argument("--raw-h5", default=RAW_H5)
    p.add_argument("--sad-h5", default=SAD_H5)
    p.add_argument("--keys-json", default=KEYS_JSON,
                   help="Legacy pool JSON for pre-manifest val stratified fallback")
    p.add_argument("--split-keys-json", default=None, help="Explicit key list for --mode val|test")
    p.add_argument("--datasplits-json", default=None, help="Paper datasplits.json for val/test")
    p.add_argument("--custom-keys-json", default=None)
    p.add_argument(
        "--custom-sad-h5",
        default=None,
        help="Optional SAD H5 for custom mode; defaults to --sad-h5 when omitted",
    )
    p.add_argument("--device", default="cpu", help="cpu or cuda")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--num-threads", type=int, default=8)
    p.add_argument("--train-split", type=float, default=0.80)
    p.add_argument("--val-split", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--shard-total", type=int, default=1)
    p.add_argument("--out-suffix", default="")
    p.add_argument("--max-mols", type=int, default=0, help="Optional cap for smoke tests")
    p.add_argument("--key-map-json", default=None,
                   help="Optional JSON mapping each injection key to a {mol@frame} "
                        "density entry, e.g. {\"mol@r01\": \"mol@r01\"}. Keys resolve "
                        "geometry/reference from the part before '@'.")
    p.add_argument("--no-residual", action="store_true")
    p.add_argument("--no-norm-valence", action="store_true")
    p.add_argument(
        "--eigensolver-max-iters",
        type=int,
        default=EIGENSOLVER_MAX_ITERS,
        help="Maximum fixed-density KS eigensolver iterations",
    )
    p.add_argument(
        "--eigensolver-tol",
        type=float,
        default=EIGENSOLVER_TOL,
        help="Maximum eigenvalue change (eV) for convergence",
    )
    dens = p.add_mutually_exclusive_group()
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
    p.set_defaults(density_source="on-the-fly")
    args = p.parse_args()
    if args.from_h5:
        args.density_source = "from-h5"

    torch.set_num_threads(max(args.num_threads, 1))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    exp_dir = _project_root / "models" / "experiments" / args.exp_name
    config = load_run_config(exp_dir)

    if args.device.startswith("cuda") and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}" if args.device == "cuda" else args.device)
    else:
        device = torch.device("cpu")

    print(f"Experiment: {args.exp_name}", flush=True)
    print(f"Device: {device}  threads={torch.get_num_threads()}", flush=True)
    print(f"Training H5: {args.training_h5}", flush=True)
    print(f"Raw H5: {args.raw_h5}", flush=True)
    print(f"Mode: {args.mode}", flush=True)
    print(f"Shard: {args.shard_idx}/{args.shard_total}", flush=True)
    print(f"density_source: {args.density_source}", flush=True)
    print(flush=True)

    for path in (args.training_h5, args.raw_h5):
        if not Path(path).exists():
            raise FileNotFoundError(path)

    if args.density_source == "from-h5":
        if not args.from_h5 or not Path(args.from_h5).exists():
            raise FileNotFoundError(args.from_h5 or "--from-h5 PATH required")
        model = None
    else:
        model = load_model(exp_dir, config, device)

    residual = (not args.no_residual) and bool(config.get("residual", True))
    norm_valence = (not args.no_norm_valence) and bool(config.get("norm_valence", True))
    print(f"residual: {residual}", flush=True)
    print(f"norm_valence: {norm_valence}", flush=True)
    print(flush=True)

    try:
        keys, split_label, sad_h5 = resolve_eval_keys(args.mode, exp_dir, args)
    except ValueError as exc:
        p.error(str(exc))

    if args.density_source == "on-the-fly":
        if not sad_h5 or not Path(sad_h5).is_file():
            raise FileNotFoundError(sad_h5 or "SAD H5 path required for on-the-fly inject")
    if args.max_mols > 0:
        keys = keys[: args.max_mols]
    print(f"Eval keys ({split_label}): {len(keys)}", flush=True)
    my_keys = shard_keys(keys, args.shard_idx, args.shard_total)
    print(f"This shard: {len(my_keys)} mols", flush=True)
    print(flush=True)
    key_map = None
    if args.key_map_json:
        with open(args.key_map_json) as fh:
            key_map = json.load(fh)
        print(f"key_map: {len(key_map)} entries", flush=True)

    if split_label == "val":
        out_dir = exp_dir / "results" / "val-inject"
        out_name = f"val_inject_shard_{args.shard_idx}_of_{args.shard_total}{args.out_suffix}.json"
    elif split_label == "test":
        out_dir = exp_dir / "results" / "test-inject"
        out_name = f"test_inject_shard_{args.shard_idx}_of_{args.shard_total}{args.out_suffix}.json"
    else:
        out_dir = exp_dir / "results" / "gen-inject"
        out_name = f"gen_inject_shard_{args.shard_idx}_of_{args.shard_total}{args.out_suffix}.json"

    run_injection(
        model, device, my_keys, sad_h5, args.training_h5, args.raw_h5,
        out_dir / out_name, split_label, args.exp_name, args.shard_idx, args.shard_total,
        norm_valence=norm_valence, residual=residual,
        density_source=args.density_source, from_h5=args.from_h5,
        eigensolver_max_iters=args.eigensolver_max_iters,
        eigensolver_tol=args.eigensolver_tol,
        key_map=key_map,
    )

    print(flush=True)
    print("═" * 60, flush=True)
    print("  INJECTION EVAL DONE", flush=True)
    print("═" * 60, flush=True)


if __name__ == "__main__":
    main()
