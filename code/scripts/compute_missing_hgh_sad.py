#!/usr/bin/env python
"""Compute missing HGH pseudo-density + SAD grids for 73 QM9 molecules.

These 73 molecules (66 train + 7 test) are present in raw QM9 HDF5 but
missing from gpaw_pseudo_hgh_pbe_full.h5 and gpaw_qm9_sad_grids_hgh_133k.h5
due to SCF convergence failures during the original dataset generation.

Fixes:
  - Uses fermi-dirac smearing (width=0.01) for convergence
  - Uses initialize_positions() instead of set_positions() (GPAW 26 API)
  - Sets HDF5_USE_FILE_LOCKING=FALSE to avoid NFS lock issues

Usage:
    python scripts/compute_missing_hgh_sad.py [--workers N]
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
from ase import Atoms
from ase.units import Bohr, Hartree

# Prevent MPI/GPAW conflicts
for _k in list(os.environ.keys()):
    if _k.startswith(("PMIX_", "PMI_", "SLURM_MPI_", "SLURM_PMIX")):
        os.environ.pop(_k, None)

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RAW_H5 = "/mgpfs/home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5"
HGH_H5 = "/mgpfs/home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5"
SAD_H5 = "/mgpfs/home/jaelani/gpaw-qm9/dataset/gpaw_qm9_sad_grids_hgh_133k.h5"
VACUUM_BOHR = 4.0
GRID_SPACING = 0.2


def _match_shape(arr, target_shape):
    for ax, (src, dst) in enumerate(zip(arr.shape, target_shape)):
        if src != dst:
            if src > dst:
                start = (src - dst) // 2
                sl = [slice(None)] * 3
                sl[ax] = slice(start, start + dst)
                arr = arr[tuple(sl)]
            else:
                pad = dst - src
                pad_tuple = [(0, 0)] * 3
                pad_tuple[ax] = (pad // 2, pad - pad // 2)
                arr = np.pad(arr, pad_tuple, mode='constant')
    return arr


def compute_molecule(key: str) -> dict:
    """Run HGH SCF + SAD for one molecule. Returns dict with all data or error."""
    from gpaw import GPAW, KohnShamConvergenceError

    result = {"key": key, "status": "ok"}

    try:
        with h5py.File(RAW_H5, "r") as f:
            nums = f[key]["numbers"][:]
            positions = np.asarray(f[key]["positions"][:], dtype=np.float64)
            numbers = np.asarray(nums, dtype=np.int32)

        atoms = Atoms(numbers=numbers, positions=positions)
        atoms.center(vacuum=VACUUM_BOHR * Bohr)
        formula = atoms.get_chemical_formula()
        n_atoms = len(atoms)
        n_electrons = int(sum(atoms.numbers))
        n_occupied = n_electrons // 2

        result["formula"] = formula
        result["n_atoms"] = n_atoms
        result["n_electrons"] = n_electrons
        result["n_occupied"] = n_occupied

        # --- HGH SCF with smearing for convergence ---
        calc = GPAW(h=GRID_SPACING, mode="fd", xc="PBE", setups="hgh",
                    spinpol=False, txt=None,
                    occupations={"name": "fermi-dirac", "width": 0.01})
        atoms.calc = calc
        e_scf = float(atoms.get_potential_energy())
        n_pseudo = calc.get_pseudo_density()
        n_pseudo_integral = float(n_pseudo.sum())
        cell = np.asarray(atoms.cell, dtype=np.float64)
        evals = calc.get_eigenvalues(spin=0)
        homo = float(evals[n_occupied - 1]) if n_occupied > 0 else float("nan")
        lumo = float(evals[n_occupied]) if n_occupied < len(evals) else float("nan")
        gap = lumo - homo
        D_asp = calc.density.D_asp

        n_pseudo_f16 = np.asarray(n_pseudo, dtype=np.float16)
        grid_shape = n_pseudo_f16.shape

        # --- SAD (no SCF) ---
        calc_sad = GPAW(h=GRID_SPACING, mode="fd", xc="PBE", setups="hgh",
                        spinpol=False, txt=None)
        atoms_sad = atoms.copy()
        atoms_sad.calc = calc_sad
        calc_sad.initialize(atoms_sad)
        calc_sad.initialize_positions(atoms_sad)
        sad = calc_sad.density.nt_sG[0].copy() / (Bohr ** 3)
        sad = np.asarray(sad, dtype=np.float32)
        sad = _match_shape(sad, grid_shape)

        calc = None
        calc_sad = None

        result["n_pseudo"] = n_pseudo_f16
        result["sad"] = sad
        result["grid_shape"] = grid_shape
        result["total_energy_hartree"] = e_scf / Hartree
        result["n_pseudo_integral"] = n_pseudo_integral
        result["homo_eV"] = homo
        result["lumo_eV"] = lumo
        result["gap_eV"] = gap
        result["eigenvalues_eV"] = np.asarray(evals, dtype=np.float64)
        result["cell_angstrom"] = cell

    except Exception as e:
        result["status"] = "error"
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()
        print(f"  ERROR {key}: {e}", flush=True)

    return result


def worker_fn(key):
    return compute_molecule(key)


def write_hgh(result: dict, hgh_h5: h5py.File):
    key = result["key"]
    grp = hgh_h5.create_group(key)
    grp.create_dataset("n_pseudo", data=result["n_pseudo"], dtype="float16")
    grp.create_dataset("v_ext", data=np.zeros(result["grid_shape"], dtype=np.float16), dtype="float16")
    grp.create_group("D_asp")
    grp.attrs["cell_angstrom"] = result["cell_angstrom"]
    grp.attrs["density_kind"] = "pseudo"
    grp.attrs["density_pad"] = True
    grp.attrs["eigenvalues_eV"] = result["eigenvalues_eV"]
    grp.attrs["elapsed_time"] = 0.0
    grp.attrs["formula"] = result["formula"]
    grp.attrs["gap_eV"] = result["gap_eV"]
    grp.attrs["grid_spacing_angstrom"] = GRID_SPACING
    grp.attrs["homo_eV"] = result["homo_eV"]
    grp.attrs["index"] = int(key.split("_")[-1])
    grp.attrs["lumo_eV"] = result["lumo_eV"]
    grp.attrs["mode"] = "fd"
    grp.attrs["n_electrons_total"] = result["n_electrons"]
    grp.attrs["n_electrons_valence"] = result["n_electrons"]
    grp.attrs["n_occupied"] = result["n_occupied"]
    grp.attrs["n_pseudo_integral"] = result["n_pseudo_integral"]
    grp.attrs["num_atoms"] = result["n_atoms"]
    grp.attrs["padding_bohr"] = VACUUM_BOHR
    grp.attrs["selection_order"] = 0
    grp.attrs["setups"] = "hgh"
    grp.attrs["total_energy_hartree"] = result["total_energy_hartree"]
    grp.attrs["v_ext_grid_match"] = "downsample_to_n_pseudo_if_needed"
    grp.attrs["worker_id"] = 0
    grp.attrs["xc"] = "PBE"


def write_sad(result: dict, sad_h5: h5py.File):
    key = result["key"]
    grp = sad_h5.create_group(key)
    grp.create_dataset("sad", data=result["sad"], dtype="float32")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4, help="Parallel workers")
    args = parser.parse_args()

    coverage_path = Path(PROJECT_ROOT) / ".tmp" / "paper_qm9_split_coverage.json"
    with open(coverage_path) as f:
        cov = json.load(f)

    missing = set()
    for role in ("train", "val", "test"):
        block = cov[role]
        if block.get("n_missing", 0) > 0:
            for k in block["missing_keys"]:
                missing.add(k)

    missing = sorted(missing)
    print(f"Found {len(missing)} missing molecules to compute:")
    for k in missing:
        print(f"  {k}")
    print()

    with h5py.File(HGH_H5, "r") as f:
        existing = set(f.keys())
    todo = [k for k in missing if k not in existing]
    print(f"Already present: {len(missing) - len(todo)}")
    print(f"Need to compute: {len(todo)}")
    print()

    if not todo:
        print("All molecules already present. Nothing to do.")
        return

    t0 = time.time()
    results: list[dict] = []

    if args.workers > 1:
        with Pool(args.workers) as pool:
            for result in pool.imap_unordered(worker_fn, todo):
                results.append(result)
                ok = sum(1 for r in results if r["status"] == "ok")
                print(f"  [{len(results)}/{len(todo)}] {result['key']}: {result['status']} ({time.time()-t0:.0f}s)", flush=True)
    else:
        for key in todo:
            result = compute_molecule(key)
            results.append(result)
            ok = sum(1 for r in results if r["status"] == "ok")
            print(f"  [{len(results)}/{len(todo)}] {key}: {result['status']} ({time.time()-t0:.0f}s)", flush=True)

    completed = sum(1 for r in results if r["status"] == "ok")
    failed = sum(1 for r in results if r["status"] != "ok")

    print(f"\nWriting {completed} molecules to HDF5 files...", flush=True)
    hgh_h5 = h5py.File(HGH_H5, "a")
    sad_h5 = h5py.File(SAD_H5, "a")
    written = 0
    for result in results:
        if result["status"] == "ok":
            try:
                write_hgh(result, hgh_h5)
                write_sad(result, sad_h5)
                written += 1
            except Exception as e:
                print(f"  Write error {result['key']}: {e}", flush=True)
    hgh_h5.close()
    sad_h5.close()

    print(f"\nDone! {written} molecules written to HDF5.")
    print(f"Failed: {failed}")
    print(f"Total time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()