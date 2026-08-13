#!/usr/bin/env python
"""Generate a multi-geometry H2 GPAW/HGH/PBE FD PES dataset.

The output is compatible with the custom density and injection evaluators:
  h2_pes_raw.h5     -- numbers and uncentered positions
  h2_pes_target.h5  -- SCF pseudo-density and reference metadata
  h2_pes_sad.h5     -- SAD density on the matching grid
  h2_pes_keys.json  -- ordered geometry list

All distances are in bohr.  The calculator convention mirrors the project
QM9 generation code: finite differences h=0.2 Angstrom and 4 bohr vacuum.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
from ase import Atoms
from ase.units import Bohr, Hartree

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from scripts.gen_h2_gpaw_dataset import _initialize_positions, _match_shape

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")


def _key_for_r(r_bohr: float) -> str:
    return f"h2_r{r_bohr:.1f}".replace(".", "p") + "_bohr"


def _grid_integral(density: np.ndarray, cell: np.ndarray) -> float:
    voxel_volume = abs(float(np.linalg.det(cell))) / float(density.size)
    return float(density.sum()) * voxel_volume


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--r-start-bohr", type=float, default=0.5)
    p.add_argument("--r-stop-bohr", type=float, default=2.5)
    p.add_argument("--r-step-bohr", type=float, default=0.1)
    p.add_argument("--h", type=float, default=0.2)
    p.add_argument("--vacuum-bohr", type=float, default=4.0)
    p.add_argument("--txt-dir", type=Path, default=None)
    args = p.parse_args()

    from gpaw import GPAW

    if args.r_step_bohr <= 0:
        raise ValueError("--r-step-bohr must be positive")
    n_points = int(round((args.r_stop_bohr - args.r_start_bohr) / args.r_step_bohr)) + 1
    if n_points < 1:
        raise ValueError("Invalid R range")
    distances = [round(args.r_start_bohr + i * args.r_step_bohr, 10) for i in range(n_points)]
    if abs(distances[-1] - args.r_stop_bohr) > 1e-8:
        raise ValueError("R range is not an integer number of requested steps")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_dir = args.txt_dir or (out_dir / "scf_logs")
    txt_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "h2_pes_raw.h5"
    target_path = out_dir / "h2_pes_target.h5"
    sad_path = out_dir / "h2_pes_sad.h5"
    keys_path = out_dir / "h2_pes_keys.json"

    keys = [_key_for_r(r) for r in distances]
    print(
        f"Generating {len(keys)} H2 geometries: "
        f"R={distances[0]:.1f}..{distances[-1]:.1f} bohr step={args.r_step_bohr:.1f}",
        flush=True,
    )
    print(f"h={args.h} Angstrom, vacuum={args.vacuum_bohr} bohr", flush=True)

    # Explicit write mode is limited to these three named output files.  The
    # caller chooses a dedicated PES directory, so no project data is touched.
    with h5py.File(raw_path, "w") as raw_h5, h5py.File(target_path, "w") as target_h5, h5py.File(
        sad_path, "w"
    ) as sad_h5:
        for i, (r_bohr, key) in enumerate(zip(distances, keys), start=1):
            r_angstrom = r_bohr * Bohr
            positions = np.array([[0.0, 0.0, 0.0], [r_angstrom, 0.0, 0.0]], dtype=np.float64)
            numbers = np.array([1, 1], dtype=np.int32)
            atoms = Atoms(numbers=numbers, positions=positions)
            atoms.center(vacuum=args.vacuum_bohr * Bohr)
            cell = np.asarray(atoms.cell, dtype=np.float64)

            txt_path = txt_dir / f"{key}.txt"
            calc = GPAW(
                h=args.h,
                mode="fd",
                xc="PBE",
                setups="hgh",
                spinpol=False,
                occupations={"name": "fermi-dirac", "width": 0.01},
                txt=str(txt_path),
            )
            atoms.calc = calc
            energy_ev = float(atoms.get_potential_energy())
            target = np.asarray(calc.get_pseudo_density(), dtype=np.float32)
            evals = np.asarray(calc.get_eigenvalues(spin=0), dtype=np.float64)
            n_electrons = 2
            n_occupied = 1
            homo = float(evals[n_occupied - 1])
            lumo = float(evals[n_occupied])
            gap = lumo - homo
            target_integral = _grid_integral(target, cell)

            calc_sad = GPAW(h=args.h, mode="fd", xc="PBE", setups="hgh", spinpol=False, txt=None)
            atoms_sad = atoms.copy()
            _initialize_positions(calc_sad, atoms_sad)
            sad_native = np.asarray(calc_sad.density.nt_sG[0].copy() / (Bohr**3), dtype=np.float32)
            sad_shape_before = sad_native.shape
            sad = _match_shape(sad_native, target.shape)
            if sad.shape != target.shape:
                raise RuntimeError(f"{key}: SAD shape {sad.shape} != target shape {target.shape}")
            sad_integral = _grid_integral(sad, cell)

            raw_grp = raw_h5.create_group(key)
            raw_grp.create_dataset("numbers", data=numbers)
            raw_grp.create_dataset("positions", data=positions)
            raw_grp.attrs["formula"] = "H2"
            raw_grp.attrs["bond_length_bohr"] = r_bohr
            raw_grp.attrs["bond_length_angstrom"] = r_angstrom

            target_grp = target_h5.create_group(key)
            target_grp.create_dataset("n_pseudo", data=target.astype(np.float16), dtype="float16")
            target_grp.create_dataset("v_ext", data=np.zeros_like(target, dtype=np.float16), dtype="float16")
            target_grp.create_group("D_asp")
            target_attrs = {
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
                "bond_length_bohr": r_bohr,
                "xc": "PBE",
            }
            for name, value in target_attrs.items():
                target_grp.attrs[name] = value

            sad_grp = sad_h5.create_group(key)
            sad_grp.create_dataset("sad", data=sad, dtype="float32")
            sad_grp.attrs["formula"] = "H2"
            sad_grp.attrs["grid_spacing_angstrom"] = args.h
            sad_grp.attrs["sad_integral_electrons"] = sad_integral
            sad_grp.attrs["native_shape"] = sad_shape_before

            atoms.calc = None
            del calc, calc_sad
            print(
                f"[{i:02d}/{len(keys)}] {key} R={r_bohr:.1f} "
                f"E={energy_ev / Hartree:.10f} Ha shape={target.shape} "
                f"Ntarget={target_integral:.8f} NSAD={sad_integral:.8f}",
                flush=True,
            )

    with keys_path.open("w") as handle:
        json.dump({"molecules": [{"key": key} for key in keys]}, handle, indent=2)

    print(f"raw={raw_path}", flush=True)
    print(f"target={target_path}", flush=True)
    print(f"sad={sad_path}", flush=True)
    print(f"keys={keys_path}", flush=True)


if __name__ == "__main__":
    main()
