#!/usr/bin/env python
"""Generate GPAW HGH/PBE/FD raw, target-density, and SAD HDF5 files.

Input is a geometry manifest produced by either
``build_small_molecule_transfer_manifest.py`` or
``build_tier1_diatomic_pes_manifest.py``.  This keeps geometry construction
and expensive reference calculations separate, supports SLURM sharding, and
uses GPAW's valence-electron count rather than atomic numbers (essential for
HGH C/N/O/F setups).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import h5py
import numpy as np
from ase import Atoms
from ase.units import Bohr, Hartree

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.gen_h2_gpaw_dataset import _initialize_positions, _match_shape


def _integral(density: np.ndarray, cell: np.ndarray) -> float:
    return float(density.sum()) * abs(float(np.linalg.det(cell))) / float(density.size)


def _shard(entries: list[dict], idx: int, total: int) -> list[dict]:
    if total < 1 or idx < 0 or idx >= total:
        raise ValueError(f"invalid shard {idx}/{total}")
    return entries[idx::total]


def _write_attrs(group: h5py.Group, attrs: dict) -> None:
    for key, value in attrs.items():
        group.attrs[key] = value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--shard-total", type=int, default=1)
    parser.add_argument("--h", type=float, default=0.2)
    parser.add_argument("--vacuum-bohr", type=float, default=4.0)
    parser.add_argument("--txt-dir", type=Path, default=None)
    parser.add_argument("--append", action="store_true", help="append missing groups to existing HDF5 files")
    parser.add_argument("--only-key", action="append", default=None, help="process only this manifest key; repeatable")
    parser.add_argument("--maxiter", type=int, default=333)
    parser.add_argument("--occupation-width", type=float, default=0.01)
    parser.add_argument("--mixer-beta", type=float, default=None)
    parser.add_argument("--fixed-occupations", action="store_true",
                        help="use fixed integer occupations (closed-shell insulator) instead of Fermi-Dirac")
    args = parser.parse_args()

    from gpaw import GPAW
    from gpaw.mixer import Mixer

    payload = json.loads(args.manifest.read_text())
    all_entries = payload["entries"]
    entries = _shard(all_entries, args.shard_idx, args.shard_total)
    if args.only_key:
        wanted = set(args.only_key)
        entries = [entry for entry in entries if entry["key"] in wanted]
        missing = wanted - {entry["key"] for entry in entries}
        if missing:
            raise ValueError(f"requested keys are not in this shard: {sorted(missing)}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    txt_dir = args.txt_dir or args.out_dir / "scf_logs"
    txt_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.out_dir / "raw.h5"
    target_path = args.out_dir / "target.h5"
    sad_path = args.out_dir / "sad.h5"
    keys_path = args.out_dir / "keys.json"
    errors = []
    success = []

    print(f"manifest={args.manifest} shard={args.shard_idx}/{args.shard_total} entries={len(entries)}", flush=True)
    h5_mode = "a" if args.append else "w"
    with h5py.File(raw_path, h5_mode) as raw_h5, h5py.File(target_path, h5_mode) as target_h5, h5py.File(sad_path, h5_mode) as sad_h5:
        for number, entry in enumerate(entries, start=1):
            key = entry["key"]
            if args.append and key in raw_h5 and key in target_h5 and key in sad_h5:
                success.append(key)
                print(f"[{number:03d}/{len(entries):03d}] SKIP existing {key}", flush=True)
                continue
            try:
                numbers = np.asarray(entry["numbers"], dtype=np.int32)
                positions = np.asarray(entry["positions_angstrom"], dtype=np.float64)
                atoms = Atoms(numbers=numbers, positions=positions)
                atoms.center(vacuum=args.vacuum_bohr * Bohr)
                cell = np.asarray(atoms.cell, dtype=np.float64)
                txt_path = txt_dir / f"{key}.txt"
                mixer = Mixer(beta=args.mixer_beta, nmaxold=5, weight=50.0) if args.mixer_beta is not None else None
                if args.fixed_occupations:
                    occupations = {"name": "fixed"}
                else:
                    occupations = {"name": "fermi-dirac", "width": args.occupation_width}
                calc = GPAW(
                    h=args.h, mode="fd", xc="PBE", setups="hgh", spinpol=False,
                    occupations=occupations,
                    maxiter=args.maxiter, mixer=mixer, txt=str(txt_path),
                )
                atoms.calc = calc
                energy_ev = float(atoms.get_potential_energy())
                target = np.asarray(calc.get_pseudo_density(), dtype=np.float32)
                evals = np.asarray(calc.get_eigenvalues(spin=0), dtype=np.float64)
                n_electrons = int(round(float(calc.wfs.nvalence)))
                if n_electrons <= 0 or n_electrons % 2:
                    raise RuntimeError(f"unexpected closed-shell HGH valence electron count={n_electrons}")
                n_occupied = n_electrons // 2
                homo = float(evals[n_occupied - 1])
                lumo = float(evals[n_occupied])
                gap = lumo - homo
                target_integral = _integral(target, cell)

                calc_sad = GPAW(h=args.h, mode="fd", xc="PBE", setups="hgh", spinpol=False, txt=None)
                atoms_sad = atoms.copy()
                _initialize_positions(calc_sad, atoms_sad)
                # GPAW 26 initializes the atomic density during
                # initialize_positions(); GPAW 25 leaves nt_sG empty for FD
                # mode.  Calling the public wavefunction initializer is the
                # compatible fallback and still performs no SCF iterations.
                if calc_sad.density.nt_sG is None:
                    calc_sad.wfs.initialize(calc_sad.density, calc_sad.hamiltonian, calc_sad.wfs.spos_ac)
                sad_native = np.asarray(calc_sad.density.nt_sG[0].copy() / (Bohr ** 3), dtype=np.float32)
                sad_shape_before = sad_native.shape
                sad = _match_shape(sad_native, target.shape)
                if sad.shape != target.shape:
                    raise RuntimeError(f"SAD shape {sad.shape} != target shape {target.shape}")
                sad_integral = _integral(sad, cell)

                raw_grp = raw_h5.create_group(key)
                raw_grp.create_dataset("numbers", data=numbers)
                raw_grp.create_dataset("positions", data=positions)
                _write_attrs(raw_grp, {"formula": entry["formula"], "tier": entry["tier"], "molecule": entry["molecule"], "mode": entry["mode"], "scan_coordinate": entry["coordinate"], "scan_coordinate_unit": entry["coordinate_unit"], "experiment_group": entry.get("experiment_group", entry["tier"])})

                target_grp = target_h5.create_group(key)
                target_grp.create_dataset("n_pseudo", data=target.astype(np.float16), dtype="float16")
                target_grp.create_dataset("v_ext", data=np.zeros_like(target, dtype=np.float16), dtype="float16")
                target_grp.create_group("D_asp")
                _write_attrs(target_grp, {
                    "cell_angstrom": cell, "density_kind": "pseudo", "density_pad": True,
                    "eigenvalues_eV": evals, "formula": entry["formula"], "gap_eV": gap,
                    "grid_spacing_angstrom": args.h, "homo_eV": homo, "lumo_eV": lumo,
                    "mode": "fd", "n_electrons_total": n_electrons, "n_electrons_valence": n_electrons,
                    "n_occupied": n_occupied, "n_pseudo_integral": target_integral,
                    "num_atoms": len(numbers), "padding_bohr": args.vacuum_bohr,
                    "setups": "hgh", "total_energy_hartree": energy_ev / Hartree,
                    "total_energy_eV": energy_ev, "xc": "PBE", "tier": entry["tier"],
                    "molecule": entry["molecule"], "scan_mode": entry["mode"],
                    "scan_coordinate": entry["coordinate"], "scan_coordinate_unit": entry["coordinate_unit"],
                    "experiment_group": entry.get("experiment_group", entry["tier"]),
                })

                sad_grp = sad_h5.create_group(key)
                sad_grp.create_dataset("sad", data=sad, dtype="float32")
                _write_attrs(sad_grp, {"formula": entry["formula"], "grid_spacing_angstrom": args.h, "sad_integral_electrons": sad_integral, "native_shape": sad_shape_before})
                success.append(key)
                print(f"[{number:03d}/{len(entries):03d}] OK {key} E={energy_ev / Hartree:.10f} Ha Ne={n_electrons} shape={target.shape} N={target_integral:.7f}/{sad_integral:.7f}", flush=True)
                atoms.calc = None
                del calc, calc_sad
            except Exception as exc:
                record = {"key": key, "status": "error", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
                errors.append(record)
                print(f"[{number:03d}/{len(entries):03d}] ERROR {key}: {record['error']}", flush=True)

    if args.append and raw_path.exists():
        with h5py.File(raw_path, "r") as raw_h5:
            key_list = sorted(raw_h5.keys())
    else:
        key_list = success
    keys_path.write_text(json.dumps({"molecules": [{"key": key} for key in key_list]}, indent=2) + "\n")
    (args.out_dir / "generation_report.json").write_text(json.dumps({"manifest": str(args.manifest), "shard_idx": args.shard_idx, "shard_total": args.shard_total, "n_requested": len(entries), "n_success": len(success), "n_errors": len(errors), "errors": errors}, indent=2) + "\n")
    print(f"success={len(success)} errors={len(errors)} out={args.out_dir}", flush=True)
    if errors:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
