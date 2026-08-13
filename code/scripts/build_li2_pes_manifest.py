#!/usr/bin/env python
"""Create the Li2 PES manifest (bond-stretch scan, GPAW HGH/PBE/FD).

The output mirrors the tier1 diatomic PES manifest schema consumed by
scripts/generate_small_molecule_gpaw_dataset.py, but scans a single clean
closed-shell homonuclear diatomic (Li2) to replace N2 in the manuscript PES
figure.  Li2 equilibrium R ~ 5.05 bohr; the scan brackets the well.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from ase import Atoms
from ase.units import Bohr

SCAN = {
    "r_start_bohr": 3.5,
    "r_stop_bohr": 7.5,
    "r_step_bohr": 0.1,
}
MIN_SCAN_DISTANCE_ANGSTROM = 0.60
TIER = "li2_target_pes"
EXPERIMENT_GROUP = "target_pes_li2"
MOLECULE = "Li2"


def validate_diatomic(atoms: Atoms, molecule: str) -> tuple[list[str], float]:
    issues: list[str] = []
    positions = atoms.get_positions()
    if positions.shape != (2, 3) or not all(math.isfinite(float(x)) for x in positions.ravel()):
        issues.append("nonfinite_or_invalid_positions")
    if atoms.get_chemical_formula(mode="hill") != molecule:
        issues.append("formula_mismatch")
    distance = float(atoms.get_distance(0, 1))
    if not math.isfinite(distance) or distance <= MIN_SCAN_DISTANCE_ANGSTROM:
        issues.append(f"interatomic_distance_le_{MIN_SCAN_DISTANCE_ANGSTROM:.2f}_angstrom")
    return issues, distance


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    start = SCAN["r_start_bohr"]
    stop = SCAN["r_stop_bohr"]
    step = SCAN["r_step_bohr"]
    n = int(round((stop - start) / step)) + 1
    distances = [round(start + i * step, 10) for i in range(n)]
    entries = []
    for r_bohr in distances:
        r_angstrom = r_bohr * Bohr
        positions = [[0.0, 0.0, 0.0], [r_angstrom, 0.0, 0.0]]
        atoms = Atoms(symbols=["Li", "Li"], positions=positions)
        issues, distance = validate_diatomic(atoms, MOLECULE)
        key = f"{TIER}_li2_r{r_bohr:.1f}".replace(".", "p") + "_bohr"
        entries.append({
            "key": key,
            "tier": TIER,
            "molecule": MOLECULE,
            "variant": MOLECULE,
            "formula": atoms.get_chemical_formula(mode="hill"),
            "mode": "bond_stretch",
            "coordinate": r_bohr,
            "coordinate_unit": "bohr",
            "base_source": "explicit_diatomic_scan",
            "experiment_group": EXPERIMENT_GROUP,
            "numbers": atoms.numbers.astype(int).tolist(),
            "positions_angstrom": [[float(x) for x in row] for row in positions],
            "minimum_interatomic_distance_angstrom": distance,
            "valid": not issues,
            "validation_issues": issues,
        })
    payload = {
        "schema": "li2_pes_manifest_v1",
        "convention": {
            "xc": "PBE",
            "setups": "hgh",
            "mode": "fd",
            "grid_spacing_angstrom": 0.2,
            "vacuum_bohr": 4.0,
            "minimum_scan_distance_angstrom": MIN_SCAN_DISTANCE_ANGSTROM,
            "note": "Closed-shell homonuclear scan; replaces N2 in the manuscript PES figure.",
        },
        "n_entries": len(entries),
        "entries": entries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    invalid = [e for e in entries if not e["valid"]]
    if invalid:
        raise RuntimeError("Invalid Li2 geometry entries: " + json.dumps(invalid[:3], indent=2))
    print(f"wrote={args.out} entries={len(entries)} invalid={len(invalid)} R={start}..{stop} bohr step={step}")


if __name__ == "__main__":
    main()
