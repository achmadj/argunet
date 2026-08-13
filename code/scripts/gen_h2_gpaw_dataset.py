#!/usr/bin/env python
"""Generate a one-point H2 GPAW/HGH/PBE finite-difference dataset.

The files intentionally follow the project HDF5 conventions:
  * raw HDF5: atomic numbers and uncentered input positions;
  * target HDF5: SCF pseudo-density in e/Angstrom^3 plus GPAW metadata;
  * SAD HDF5: superposition-of-atomic-densities grid in e/Angstrom^3.

The geometry is H--H = 1.4 bohr.  The cell padding and grid spacing mirror
``scripts/compute_missing_hgh_sad.py``: 4 bohr vacuum and h=0.2 Angstrom.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import h5py
import numpy as np
from ase import Atoms
from ase.units import Bohr, Hartree

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


def _initialize_positions(calc, atoms):
    """Support the GPAW API used on both cluster installations."""
    calc.initialize(atoms)
    if hasattr(calc, "initialize_positions"):
        calc.initialize_positions(atoms)
    else:
        calc.set_positions(atoms)


def _match_shape(arr: np.ndarray, target_shape: tuple[int, int, int]) -> np.ndarray:
    """Match GPAW's SAD grid to the SCF pseudo-density grid.

    GPAW can choose a one-point different FFT grid when the calculator is
    initialized without SCF wavefunctions.  This is the same centered crop /
    zero-padding convention used by the project missing-HGH generator.
    """
    for axis, (src, dst) in enumerate(zip(arr.shape, target_shape)):
        if src == dst:
            continue
        if src > dst:
            start = (src - dst) // 2
            slices = [slice(None)] * 3
            slices[axis] = slice(start, start + dst)
            arr = arr[tuple(slices)]
        else:
            pad = dst - src
            pad_spec = [(0, 0)] * 3
            pad_spec[axis] = (pad // 2, pad - pad // 2)
            arr = np.pad(arr, pad_spec, mode="constant")
    return arr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--key", default="h2_r1p4_bohr")
    parser.add_argument("--h", type=float, default=0.2)
    parser.add_argument("--vacuum-bohr", type=float, default=4.0)
    parser.add_argument("--txt", type=Path, default=None)
    args = parser.parse_args()

    from gpaw import GPAW

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "h2_raw.h5"
    target_path = out_dir / "h2_target.h5"
    sad_path = out_dir / "h2_sad.h5"
    keys_path = out_dir / "h2_keys.json"

    bond_bohr = 1.4
    bond_angstrom = bond_bohr * Bohr
    input_positions = np.array(
        [[0.0, 0.0, 0.0], [bond_angstrom, 0.0, 0.0]], dtype=np.float64
    )
    numbers = np.array([1, 1], dtype=np.int32)
    atoms = Atoms(numbers=numbers, positions=input_positions)
    atoms.center(vacuum=args.vacuum_bohr * Bohr)
    cell = np.asarray(atoms.cell, dtype=np.float64)

    print(f"key={args.key}", flush=True)
    print(f"bond={bond_bohr:.12f} bohr = {bond_angstrom:.12f} Angstrom", flush=True)
    print(f"cell={cell.tolist()}", flush=True)
    print(f"grid_spacing={args.h} Angstrom vacuum={args.vacuum_bohr} bohr", flush=True)

    # SCF reference.  H2 is a closed-shell 2-electron system, so spinpol=False
    # is the same convention as the existing HGH QM9 dataset generator.
    calc = GPAW(
        h=args.h,
        mode="fd",
        xc="PBE",
        setups="hgh",
        spinpol=False,
        occupations={"name": "fermi-dirac", "width": 0.01},
        txt=str(args.txt) if args.txt else None,
    )
    atoms.calc = calc
    energy_ev = float(atoms.get_potential_energy())
    target = np.asarray(calc.get_pseudo_density(), dtype=np.float32)
    evals = np.asarray(calc.get_eigenvalues(spin=0), dtype=np.float64)
    n_electrons = int(numbers.sum())
    n_occupied = n_electrons // 2
    homo = float(evals[n_occupied - 1])
    lumo = float(evals[n_occupied])
    gap = lumo - homo
    target_integral = float(target.sum()) * abs(float(np.linalg.det(cell))) / target.size

    # SAD uses the same cell/grid, but does not perform SCF iterations.
    calc_sad = GPAW(h=args.h, mode="fd", xc="PBE", setups="hgh", spinpol=False, txt=None)
    atoms_sad = atoms.copy()
    _initialize_positions(calc_sad, atoms_sad)
    sad = np.asarray(calc_sad.density.nt_sG[0].copy() / (Bohr**3), dtype=np.float32)
    sad_shape_before = sad.shape
    sad = _match_shape(sad, target.shape)
    if sad.shape != target.shape:
        raise RuntimeError(f"SAD shape {sad.shape} != target shape {target.shape}")
    sad_integral = float(sad.sum()) * abs(float(np.linalg.det(cell))) / sad.size

    # Store the raw geometry separately; evaluation scripts center it using the
    # same 4-bohr padding before constructing a GPAW calculator.
    with h5py.File(raw_path, "w") as raw:
        grp = raw.create_group(args.key)
        grp.create_dataset("numbers", data=numbers)
        grp.create_dataset("positions", data=input_positions)
        grp.attrs["formula"] = "H2"
        grp.attrs["bond_length_bohr"] = bond_bohr
        grp.attrs["bond_length_angstrom"] = bond_angstrom

    with h5py.File(target_path, "w") as target_h5:
        grp = target_h5.create_group(args.key)
        # float16 is the project training-H5 precision; inference converts it
        # back to float32 for metrics.
        grp.create_dataset("n_pseudo", data=target.astype(np.float16), dtype="float16")
        grp.create_dataset("v_ext", data=np.zeros_like(target, dtype=np.float16), dtype="float16")
        grp.create_group("D_asp")
        attrs = {
            "cell_angstrom": cell,
            "density_kind": "pseudo",
            "density_pad": True,
            "eigenvalues_eV": evals,
            "formula": "H2",
            "gap_eV": gap,
            "grid_spacing_angstrom": args.h,
            "homo_eV": homo,
            "lumo_eV": lumo,
            "mode": "fd",
            "n_electrons_total": n_electrons,
            "n_electrons_valence": n_electrons,
            "n_occupied": n_occupied,
            "n_pseudo_integral": target_integral,
            "num_atoms": 2,
            "padding_bohr": args.vacuum_bohr,
            "setups": "hgh",
            "total_energy_hartree": energy_ev / Hartree,
            "total_energy_eV": energy_ev,
            "xc": "PBE",
            "bond_length_bohr": bond_bohr,
        }
        for name, value in attrs.items():
            grp.attrs[name] = value

    with h5py.File(sad_path, "w") as sad_h5:
        grp = sad_h5.create_group(args.key)
        grp.create_dataset("sad", data=sad, dtype="float32")
        grp.attrs["formula"] = "H2"
        grp.attrs["grid_spacing_angstrom"] = args.h
        grp.attrs["sad_integral_electrons"] = sad_integral

    with keys_path.open("w") as handle:
        json.dump({"molecules": [{"key": args.key}]}, handle, indent=2)

    print(f"grid_shape={target.shape}", flush=True)
    print(f"sad_shape_before_match={sad_shape_before}", flush=True)
    print(f"E_H2={energy_ev:.12f} eV = {energy_ev / Hartree:.12f} Ha", flush=True)
    print(f"target_integral={target_integral:.12f} e", flush=True)
    print(f"sad_integral={sad_integral:.12f} e", flush=True)
    print(f"homo={homo:.12f} eV lumo={lumo:.12f} eV gap={gap:.12f} eV", flush=True)
    print(f"target={target_path}", flush=True)
    print(f"sad={sad_path}", flush=True)


if __name__ == "__main__":
    main()
