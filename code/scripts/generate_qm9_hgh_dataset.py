#!/usr/bin/env python3
"""Generate the QM9 GPAW HGH-PBE reference datasets used in the manuscript.

This script reconstructs the protocol that produced the two large HDF5 inputs
of the ARG-Unet pipeline:

  * gpaw_pseudo_hgh_pbe_full.h5      (41 GB)  -- SCF pseudo-density grids (f16)
  * gpaw_qm9_sad_grids_hgh_133k.h5   (46 GB)  -- SAD (initial-guess) grids (f32)
  * raw/qm9_full.h5                  (917 MB) -- QM9 raw geometry/attributes

The protocol below is verbatim from the dataset-generation code used for the
paper (the same code path as code/scripts/compute_missing_hgh_sad.py, which
repaired the 73 molecules that failed during the original 133k generation):

  - reference:  GPAW, mode="fd", h=0.2 A, xc="PBE", setups="hgh",
                spinpol=False, occupations fermidirac width=0.01
  - centering:  atoms.center(vacuum=4.0*Bohr) via ASE (2.12 A per side)
  - pseudo:     calc.get_pseudo_density()  (float16, no PAW augmentation)
  - SAD input:  GPAW default atomic-density initial guess, same setup,
                evaluated BEFORE any SCF iterations:
                    calc.initialize(atoms); calc.initialize_positions(atoms)
                    n_sad = calc.density.nt_sG[0] / Bohr**3   (float32)
  - SAD grids are cropped/padded to the pseudo-density grid shape of the
    same molecule, preserving exact voxel alignment.
  - keys:       dsgdb9nsd_XXXXXX (QM9 official index, 1-based)

The full 133,885-molecule run is shardable: run one SLURM job per chunk
(e.g. 8 jobs x ~16,700 molecules) and merge outputs.  The actual large HDF5
files are NOT shipped in the SI package (see README.md); they are available
on request.  This file is provided so the exact protocol is reproducible
without depending on the archive blob.

Requires: gpaw (>= 25.7.0) with the HGH setup database, ase, h5py, numpy.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import h5py
import numpy as np
from ase import Atoms
from ase.units import Bohr, Hartree
from gpaw import GPAW

VACUUM_BOHR = 4.0
GRID_SPACING = 0.2
KEY_FORMAT = "dsgdb9nsd_{:06d}"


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
                arr = np.pad(arr, pad_tuple, mode="constant")
    return arr


def compute_molecule(raw_h5, key):
    """Run the HGH SCF (pseudo density) + SAD for one molecule.

    Returns a dict with 'n_pseudo' (float16), 'sad' (float32, matched to the
    pseudo grid shape), 'grid_shape', 'total_energy_hartree', 'homo_eV',
    'lumo_eV', 'gap_eV', 'cell_angstrom' -- or 'status': 'error'.
    """
    from gpaw import GPAW

    result = {"key": key, "status": "ok"}
    try:
        with h5py.File(raw_h5, "r") as f:
            nums = f[key]["numbers"][:]
            positions = np.asarray(f[key]["positions"][:], dtype=np.float64)
            numbers = np.asarray(nums, dtype=np.int32)

        atoms = Atoms(numbers=numbers, positions=positions)
        atoms.center(vacuum=VACUUM_BOHR * Bohr)
        n_atoms = len(atoms)
        n_electrons = int(sum(atoms.numbers))
        n_occupied = n_electrons // 2

        result["formula"] = atoms.get_chemical_formula()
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
        cell = np.asarray(atoms.cell, dtype=np.float64)
        evals = calc.get_eigenvalues(spin=0)
        homo = float(evals[n_occupied - 1]) if n_occupied > 0 else float("nan")
        lumo = float(evals[n_occupied]) if n_occupied < len(evals) else float("nan")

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

        result["n_pseudo"] = n_pseudo_f16
        result["sad"] = sad
        result["grid_shape"] = grid_shape
        result["total_energy_hartree"] = e_scf / Hartree
        result["homo_eV"] = homo
        result["lumo_eV"] = lumo
        result["gap_eV"] = lumo - homo
        result["cell_angstrom"] = cell

    except Exception as exc:  # noqa: BLE001 - keep a shard alive on mol failure
        result["status"] = "error"
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(f"  ERROR {key}: {exc}", flush=True)

    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-h5", required=True)
    ap.add_argument("--n-pseudo-out", required=True)
    ap.add_argument("--sad-out", required=True)
    ap.add_argument("--begin", type=int, default=0)
    ap.add_argument("--end", type=int, default=133885)
    ap.add_argument("--step", type=int, default=1, help="dump every N-th mol "
                    "(1 = all; useful for quick smoke runs)")
    args = ap.parse_args()

    with h5py.File(args.raw_h5, "r") as f:
        keys = sorted(f.keys())
    keys = keys[args.begin:args.end:max(args.step, 1)]
    print(f"[{time.strftime('%H:%M:%S')}] {len(keys)} molecules "
          f"(indices {args.begin}:{args.end}:{args.step})")

    p_out = Path(args.n_pseudo_out)
    s_out = Path(args.sad_out)
    p_out.parent.mkdir(parents=True, exist_ok=True)
    s_out.parent.mkdir(parents=True, exist_ok=True)

    n_ok = n_err = 0
    t0 = time.time()
    with h5py.File(p_out, "w") as fp, h5py.File(s_out, "w") as fs:
        for i, key in enumerate(keys):
            r = compute_molecule(args.raw_h5, key)
            if r["status"] != "ok":
                n_err += 1
                continue
            fp[key] = r["n_pseudo"]
            fs[key] = r["sad"]
            n_ok += 1
            if n_ok % 100 == 0:
                rate = n_ok / (time.time() - t0)
                print(f"  {n_ok} ok / {n_err} err ({rate:.2f} mol/s, "
                      f"{time.time() - t0:.0f}s)", flush=True)
    print(f"[{time.strftime('%H:%M:%S')}] DONE: {n_ok} ok, {n_err} errors "
          f"in {time.time() - t0:.0f}s")
    print(f"  pseudo -> {p_out}  (also attrs/energy in compute_missing_hgh_sad.py)")
    print(f"  sad    -> {s_out}")


if __name__ == "__main__":
    main()
