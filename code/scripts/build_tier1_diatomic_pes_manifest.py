#!/usr/bin/env python
"""Create the Tier-1 diatomic PES manifest.

H2 already has a completed standalone PES directory.  This manifest covers
the remaining N2 target PES and the HF/CO/F2 transferability PES curves.  The
labels are kept explicit so target-PES and transferability results cannot be
accidentally pooled.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from ase import Atoms
from ase.units import Bohr


SCANS = {
    "N2": (1.3, 3.5, "tier1_target_pes", "target_pes_n2"),
    "HF": (1.2, 3.2, "tier1_transferability_pes", "transfer_pes_tier1"),
    "CO": (1.4, 3.5, "tier1_transferability_pes", "transfer_pes_tier1"),
    "F2": (2.0, 4.5, "tier1_transferability_pes", "transfer_pes_tier1"),
}
STEP = 0.1
MIN_SCAN_DISTANCE_ANGSTROM = 0.60


def validate_diatomic(molecule: str, atoms: Atoms) -> tuple[list[str], float]:
    """Validate a diatomic PES point without rejecting the repulsive wall.

    A compressed PES point is intentionally not an equilibrium geometry.  The
    validity gate therefore rejects coincident/near-coincident nuclei, bad
    coordinates, and formula mismatches, while allowing the short HF point at
    1.2 bohr (0.635 Å) as a legitimate repulsive-wall evaluation.
    """
    issues: list[str] = []
    positions = atoms.get_positions()
    if positions.shape != (2, 3) or not all(math.isfinite(float(x)) for x in positions.ravel()):
        issues.append("nonfinite_or_invalid_positions")
    expected_formula = {"N2": "N2", "HF": "HF", "CO": "CO", "F2": "F2"}[molecule]
    if atoms.get_chemical_formula(mode="hill") != expected_formula:
        issues.append("formula_mismatch")
    distance = float(atoms.get_distance(0, 1))
    if not math.isfinite(distance) or distance <= MIN_SCAN_DISTANCE_ANGSTROM:
        issues.append(f"interatomic_distance_le_{MIN_SCAN_DISTANCE_ANGSTROM:.2f}_angstrom")
    return issues, distance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    entries = []
    for molecule, (start, stop, tier, group) in SCANS.items():
        n = int(round((stop - start) / STEP)) + 1
        for idx in range(n):
            r_bohr = round(start + idx * STEP, 10)
            symbols = {"N2": ["N", "N"], "HF": ["H", "F"], "CO": ["C", "O"], "F2": ["F", "F"]}[molecule]
            positions = [[0.0, 0.0, 0.0], [r_bohr * Bohr, 0.0, 0.0]]
            atoms = Atoms(symbols=symbols, positions=positions)
            issues, distance = validate_diatomic(molecule, atoms)
            key = f"{tier}_{molecule.lower()}_r{r_bohr:.1f}".replace(".", "p") + "_bohr"
            entries.append({
                "key": key,
                "tier": tier,
                "molecule": molecule,
                "variant": molecule,
                "formula": atoms.get_chemical_formula(mode="hill"),
                "mode": "bond_stretch",
                "coordinate": r_bohr,
                "coordinate_unit": "bohr",
                "base_source": "explicit_diatomic_scan",
                "experiment_group": group,
                "numbers": atoms.numbers.astype(int).tolist(),
                "positions_angstrom": positions,
                "minimum_interatomic_distance_angstrom": distance,
                "valid": not issues,
                "validation_issues": issues,
            })
    payload = {
        "schema": "tier1_diatomic_pes_manifest_v1",
        "convention": {
            "xc": "PBE",
            "setups": "hgh",
            "mode": "fd",
            "grid_spacing_angstrom": 0.2,
            "vacuum_bohr": 4.0,
            "minimum_scan_distance_angstrom": MIN_SCAN_DISTANCE_ANGSTROM,
            "note": "Compressed points are valid repulsive-wall PES evaluations, not equilibrium geometries.",
        },
        "separation": {
            "target_pes": ["H2", "N2"],
            "transferability_pes": ["HF", "CO", "F2"],
            "h2_completed_directory": ".tmp/h2_pes_r0p5_2p5_step0p1",
        },
        "n_entries": len(entries),
        "entries": entries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    invalid = [entry for entry in entries if not entry["valid"]]
    if invalid:
        raise RuntimeError("Invalid diatomic geometry entries: " + json.dumps(invalid[:3], indent=2))
    print(f"wrote={args.out} entries={len(entries)} invalid={len(invalid)}")
    for molecule in SCANS:
        print(molecule, sum(e["molecule"] == molecule for e in entries))


if __name__ == "__main__":
    main()
