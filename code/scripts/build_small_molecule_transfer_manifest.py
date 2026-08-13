#!/usr/bin/env python
"""Build validated small-molecule geometries for transferability experiments.

The manifest is intentionally separate from the H2/N2 target PES experiments.
Every entry contains one controlled internal-coordinate perturbation around a
chemically sensible seed geometry.  It is later consumed by
``generate_small_molecule_gpaw_dataset.py``.

Coordinates are stored in Angstrom.  The GPAW generator applies the project
convention (HGH/PBE/finite-difference, h=0.2 Angstrom, 4 bohr vacuum).
"""
from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.collections import g2


COVALENT_RADII = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57}
ELEMENTS = set(COVALENT_RADII)
BOHR_TO_ANG = 0.529177210903


def _atoms_from_g2(name: str) -> Atoms:
    return g2[name].copy()


def _ch3f() -> Atoms:
    # Tetrahedral C geometry, C-F along +z.  This is a deterministic
    # chemically valid seed; the GPAW reference is computed on this geometry.
    c = np.array([0.0, 0.0, 0.0])
    f = np.array([0.0, 0.0, 1.39])
    r = 1.09
    hs = [
        [0.94280904, 0.0, -1.0 / 3.0],
        [-0.47140452, 0.81649658, -1.0 / 3.0],
        [-0.47140452, -0.81649658, -1.0 / 3.0],
    ]
    return Atoms("CFH3", positions=[c, f] + (r * np.asarray(hs)).tolist())


def _ethylene_oxide() -> Atoms:
    # Three-membered C-C-O ring.  Exocyclic H atoms are placed on opposite
    # sides of the ring plane with tetrahedral-like directions.  This avoids
    # relying on an unverified hand-copied XYZ file while preserving the
    # correct connectivity and ring topology.
    d_oc = 1.43
    d_cc = 1.47
    cos_alpha = (2.0 * d_oc**2 - d_cc**2) / (2.0 * d_oc**2)
    alpha = math.acos(cos_alpha)
    o = np.array([0.0, 0.0, 0.0])
    c1 = np.array([d_oc, 0.0, 0.0])
    c2 = d_oc * np.array([math.cos(alpha), math.sin(alpha), 0.0])
    positions = [o, c1, c2]
    for c, other in [(c1, c2), (c2, c1)]:
        uo = (o - c) / np.linalg.norm(o - c)
        uc = (other - c) / np.linalg.norm(other - c)
        bis = -(uo + uc)
        bis /= np.linalg.norm(bis)
        # The exact tetrahedral angles are not required for a transfer seed;
        # these directions keep both C-H distances and H-H separations sane.
        positions.append(c + 1.09 * (0.58 * bis + 0.815 * np.array([0.0, 0.0, 1.0])))
        positions.append(c + 1.09 * (0.58 * bis - 0.815 * np.array([0.0, 0.0, 1.0])))
    return Atoms("O C2 H4".replace(" ", ""), positions=positions)


def _diazene(cis: bool) -> Atoms:
    # HN=NH.  N=N=1.25 A, N-H=1.03 A, H-N-N=112 degrees.  cis and trans
    # differ only by the side of the N=N plane on which the second H lies.
    d_nn = 1.25
    d_nh = 1.03
    theta = math.radians(112.0)
    n0 = np.array([-d_nn / 2.0, 0.0, 0.0])
    n1 = np.array([d_nn / 2.0, 0.0, 0.0])
    c, s = math.cos(theta), math.sin(theta)
    v0 = np.array([c, s, 0.0])
    v1 = np.array([-c, s if cis else -s, 0.0])
    return Atoms("N2H2", positions=[n0, n1, n0 + d_nh * v0, n1 + d_nh * v1])


def _component_after_cut(atoms: Atoms, start: int, cut_a: int, cut_b: int) -> set[int]:
    symbols = atoms.get_chemical_symbols()
    n = len(atoms)
    adjacency = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i):
            d = np.linalg.norm(atoms.positions[i] - atoms.positions[j])
            cutoff = 1.35 * (COVALENT_RADII[symbols[i]] + COVALENT_RADII[symbols[j]])
            if d <= cutoff:
                adjacency[i].append(j)
                adjacency[j].append(i)
    seen = {start}
    queue = deque([start])
    while queue:
        i = queue.popleft()
        for j in adjacency[i]:
            if {i, j} == {cut_a, cut_b} or j in seen:
                continue
            seen.add(j)
            queue.append(j)
    return seen


def _stretch(atoms: Atoms, i: int, j: int, new_length: float) -> Atoms:
    out = atoms.copy()
    p_i, p_j = out.positions[i].copy(), out.positions[j].copy()
    u = (p_j - p_i) / np.linalg.norm(p_j - p_i)
    current = np.linalg.norm(p_j - p_i)
    delta = new_length - current
    moving = _component_after_cut(out, j, i, j)
    if len(moving) == len(out):
        # A ring has an alternate path between i and j, so a graph cut cannot
        # identify a unique fragment.  Distort the selected atom together
        # with its directly attached hydrogens; this preserves local C-H/O-H
        # bonds while deliberately changing the ring coordinate.
        moving = {j}
        for h in range(len(out)):
            if out.symbols[h] == "H" and h != i:
                d_h = np.linalg.norm(out.positions[h] - out.positions[j])
                if d_h < 1.35:
                    moving.add(h)
    out.positions[list(moving)] += delta * u
    return out


def _bend(atoms: Atoms, i: int, j: int, k: int, angle_deg: float) -> Atoms:
    out = atoms.copy()
    p_i, p_j, p_k = out.positions[i], out.positions[j], out.positions[k]
    u = p_i - p_j
    u /= np.linalg.norm(u)
    v = p_k - p_j
    length = np.linalg.norm(v)
    perpendicular = v - np.dot(v, u) * u
    if np.linalg.norm(perpendicular) < 1e-10:
        trial = np.array([0.0, 0.0, 1.0])
        if abs(np.dot(trial, u)) > 0.9:
            trial = np.array([0.0, 1.0, 0.0])
        perpendicular = trial - np.dot(trial, u) * u
    perpendicular /= np.linalg.norm(perpendicular)
    angle = math.radians(float(angle_deg))
    desired = math.cos(angle) * u + math.sin(angle) * perpendicular

    # Rotate the whole fragment on the k side of the j-k bond.  Moving only k
    # would collapse attached atoms for linear species such as C2H2/HCN/CO2.
    old = v / length
    axis = np.cross(old, desired)
    axis_norm = np.linalg.norm(axis)
    dot = float(np.clip(np.dot(old, desired), -1.0, 1.0))
    if axis_norm < 1e-12:
        if dot > 0.0:
            rotation = np.eye(3)
        else:
            trial = np.array([1.0, 0.0, 0.0])
            if abs(float(np.dot(trial, old))) > 0.9:
                trial = np.array([0.0, 1.0, 0.0])
            axis = trial - np.dot(trial, old) * old
            axis /= np.linalg.norm(axis)
            rotation = 2.0 * np.outer(axis, axis) - np.eye(3)
    else:
        axis /= axis_norm
        phi = math.atan2(axis_norm, dot)
        K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
        rotation = np.eye(3) * math.cos(phi) + (1.0 - math.cos(phi)) * np.outer(axis, axis) + math.sin(phi) * K
    moving = _component_after_cut(out, k, j, k)
    if len(moving) == len(out):
        moving = {k}
        for h in range(len(out)):
            if out.symbols[h] == "H" and h != j:
                d_h = np.linalg.norm(out.positions[h] - out.positions[k])
                if d_h < 1.35:
                    moving.add(h)
    for atom_index in moving:
        out.positions[atom_index] = p_j + rotation @ (out.positions[atom_index] - p_j)
    return out


def _torsion(atoms: Atoms, i: int, j: int, k: int, l: int, angle_deg: float) -> Atoms:
    out = atoms.copy()
    moving = _component_after_cut(out, l, j, k)
    mask = np.zeros(len(out), dtype=bool)
    mask[list(moving)] = True
    out.set_dihedral(i, j, k, l, math.radians(float(angle_deg)), mask=mask)
    return out


def _umbrella(atoms: Atoms, center: int, outer: tuple[int, int, int], sign: float) -> Atoms:
    out = atoms.copy()
    plane = out.positions[list(outer)].mean(axis=0)
    out.positions[center] = plane + float(sign) * (out.positions[center] - plane)
    return out


def _bond_mode(name: str, atoms: Atoms, i: int, j: int) -> list[tuple[str, Atoms, float]]:
    d = float(np.linalg.norm(atoms.positions[i] - atoms.positions[j]))
    factors = [0.85, 0.925, 1.0, 1.075, 1.15]
    return [("bond_stretch", _stretch(atoms, i, j, d * f), d * f) for f in factors]


def _angle_mode(atoms: Atoms, i: int, j: int, k: int, *, linear: bool = False) -> list[tuple[str, Atoms, float]]:
    if linear:
        values = [140.0, 150.0, 160.0, 170.0, 180.0]
    else:
        u = atoms.positions[i] - atoms.positions[j]
        v = atoms.positions[k] - atoms.positions[j]
        ref = math.degrees(math.acos(np.clip(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v), -1.0, 1.0)))
        values = [max(40.0, ref - 20.0), max(40.0, ref - 10.0), ref, min(179.5, ref + 10.0), min(179.5, ref + 20.0)]
    return [("angle_bend", _bend(atoms, i, j, k, x), x) for x in values]


def _torsion_mode(atoms: Atoms, i: int, j: int, k: int, l: int, values: list[float] | None = None) -> list[tuple[str, Atoms, float]]:
    values = values or [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0]
    return [("torsion", _torsion(atoms, i, j, k, l, x), x) for x in values]


def _symmetric_linear_bend(atoms: Atoms, left: int, center_left: int, center_right: int, right: int) -> list[tuple[str, Atoms, float]]:
    """Bend both terminal atoms of a linear X-Y-Y-X molecule together."""
    values = [160.0, 165.0, 170.0, 175.0, 180.0]
    out: list[tuple[str, Atoms, float]] = []
    for value in values:
        trial = atoms.copy()
        # H-C-C-H: the two end atoms bend in opposite directions relative to
        # their adjacent central atom, avoiding a false terminal-atom clash.
        trial = _bend(trial, center_right, center_left, left, value)
        trial = _bend(trial, center_left, center_right, right, value)
        out.append(("angle_bend", trial, value))
    return out


def _seed_specs() -> list[tuple[str, str, Atoms, list[tuple[str, Atoms, float]]]]:
    specs: list[tuple[str, str, Atoms, list[tuple[str, Atoms, float]]]] = []

    def add_t2(name: str, modes: list[tuple[str, Atoms, float]], base: Atoms | None = None) -> None:
        b = base or _atoms_from_g2(name)
        specs.append(("tier2_transferability", name, b, modes))

    b = _atoms_from_g2("H2O")
    add_t2("H2O", _bond_mode("H2O_OH1", b, 0, 1) + _bond_mode("H2O_OH2", b, 0, 2) + _angle_mode(b, 1, 0, 2))
    b = _atoms_from_g2("CO2")
    add_t2("CO2", _bond_mode("CO2_CO1", b, 0, 1) + _bond_mode("CO2_CO2", b, 0, 2) + _angle_mode(b, 1, 0, 2, linear=True))
    b = _atoms_from_g2("HCN")
    add_t2("HCN", _bond_mode("HCN_CN", b, 0, 1) + _bond_mode("HCN_CH", b, 0, 2) + _angle_mode(b, 2, 0, 1, linear=True))
    b = _atoms_from_g2("NH3")
    umbrella = [("umbrella_inversion", _umbrella(b, 0, (1, 2, 3), s), s) for s in [-1.0, -0.5, 0.0, 0.5, 1.0]]
    add_t2("NH3", _bond_mode("NH3_NH", b, 0, 1) + _angle_mode(b, 1, 0, 2) + umbrella)
    b = _atoms_from_g2("CH4")
    add_t2("CH4", _bond_mode("CH4_CH", b, 0, 1) + _angle_mode(b, 1, 0, 2))
    b = _atoms_from_g2("H2CO")
    add_t2("H2CO", _bond_mode("H2CO_CO", b, 1, 0) + _bond_mode("H2CO_CH", b, 1, 2) + _angle_mode(b, 0, 1, 2))
    b = _atoms_from_g2("H2O2")
    add_t2("H2O2", _bond_mode("H2O2_OO", b, 0, 1) + _bond_mode("H2O2_OH", b, 0, 2) + _torsion_mode(b, 2, 0, 1, 3))
    b = _atoms_from_g2("C2H2")
    add_t2("C2H2", _bond_mode("C2H2_CC", b, 0, 1) + _bond_mode("C2H2_CH", b, 0, 2) + _symmetric_linear_bend(b, 2, 1, 0, 3))
    b = _atoms_from_g2("C2H4")
    add_t2("C2H4", _bond_mode("C2H4_CC", b, 0, 1) + _bond_mode("C2H4_CH", b, 0, 2) + _torsion_mode(b, 2, 0, 1, 4, [0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0]))
    b = _atoms_from_g2("C2H6")
    add_t2("C2H6", _bond_mode("C2H6_CC", b, 0, 1) + _bond_mode("C2H6_CH", b, 0, 2) + _torsion_mode(b, 2, 0, 1, 5, [0.0, 60.0, 120.0, 180.0, 240.0, 300.0]))
    b = _atoms_from_g2("CH3OH")
    add_t2("CH3OH", _bond_mode("CH3OH_CO", b, 0, 1) + _bond_mode("CH3OH_OH", b, 1, 2) + _torsion_mode(b, 3, 0, 1, 2, [0.0, 60.0, 120.0, 180.0, 240.0, 300.0]))
    b = _ch3f()
    add_t2("CH3F", _bond_mode("CH3F_CF", b, 0, 1) + _bond_mode("CH3F_CH", b, 0, 2) + _angle_mode(b, 1, 0, 2), base=b)
    b = _diazene(False)
    add_t2("N2H2_trans", _bond_mode("N2H2_NN", b, 0, 1) + _bond_mode("N2H2_NH", b, 0, 2) + _angle_mode(b, 1, 0, 2), base=b)
    b = _diazene(True)
    add_t2("N2H2_cis", _bond_mode("N2H2_NN", b, 0, 1) + _bond_mode("N2H2_NH", b, 0, 2) + _angle_mode(b, 1, 0, 2), base=b)

    # Tier 3: both connectivity isomers are kept as separate variants.
    tier3: list[tuple[str, str, Atoms, list[tuple[str, Atoms, float]]]] = []
    b = _atoms_from_g2("CH3CH2OH")
    tier3.append(("ethanol", "C2H6O", b, _bond_mode("ethanol_CC", b, 0, 1) + _bond_mode("ethanol_CO", b, 1, 2) + _torsion_mode(b, 3, 0, 1, 2, [0.0, 60.0, 120.0, 180.0, 240.0, 300.0])))
    b = _atoms_from_g2("CH3OCH3")
    tier3.append(("dimethyl_ether", "C2H6O", b, _bond_mode("dme_CO", b, 0, 1) + _angle_mode(b, 0, 1, 2) + _torsion_mode(b, 3, 0, 1, 2, [0.0, 60.0, 120.0, 180.0, 240.0, 300.0])))
    b = _atoms_from_g2("CH3CHO")
    tier3.append(("acetaldehyde", "C2H4O", b, _bond_mode("acetaldehyde_CO", b, 0, 1) + _bond_mode("acetaldehyde_CC", b, 1, 3) + _angle_mode(b, 0, 1, 3)))
    b = _ethylene_oxide()
    tier3.append(("ethylene_oxide", "C2H4O", b, _bond_mode("ethylene_oxide_CO", b, 0, 1) + _bond_mode("ethylene_oxide_CC", b, 1, 2) + _angle_mode(b, 0, 1, 2)))
    b = _atoms_from_g2("H2O2")
    tier3.append(("H2O2_trans", "H2O2", b, _bond_mode("H2O2_trans_OO", b, 0, 1) + _bond_mode("H2O2_trans_OH", b, 0, 2) + _torsion_mode(b, 2, 0, 1, 3)))
    b = _atoms_from_g2("H2O2").copy()
    # Explicitly set the second OH dihedral to the cis branch.
    b.set_dihedral(2, 0, 1, 3, 0.0, mask=[False, False, False, True])
    tier3.append(("H2O2_cis", "H2O2", b, _bond_mode("H2O2_cis_OO", b, 0, 1) + _bond_mode("H2O2_cis_OH", b, 0, 2) + _torsion_mode(b, 2, 0, 1, 3)))
    for variant, b in [("N2H2_trans", _diazene(False)), ("N2H2_cis", _diazene(True))]:
        tier3.append((variant, "N2H2", b, _bond_mode(variant + "_NN", b, 0, 1) + _bond_mode(variant + "_NH", b, 0, 2) + _angle_mode(b, 1, 0, 2)))
    for variant, formula, base, modes in tier3:
        specs.append(("tier3_isomer_pairs", variant, base, modes))
    return specs


def _formula(atoms: Atoms) -> str:
    return atoms.get_chemical_formula(mode="hill")


def _connected(atoms: Atoms) -> bool:
    symbols = atoms.get_chemical_symbols()
    seen = {0}
    queue = deque([0])
    while queue:
        i = queue.popleft()
        for j in range(len(atoms)):
            if j in seen or i == j:
                continue
            d = np.linalg.norm(atoms.positions[i] - atoms.positions[j])
            cutoff = 1.45 * (COVALENT_RADII[symbols[i]] + COVALENT_RADII[symbols[j]])
            if d <= cutoff:
                seen.add(j)
                queue.append(j)
    return len(seen) == len(atoms)


def validate(atoms: Atoms, expected_formula: str) -> list[str]:
    issues: list[str] = []
    symbols = atoms.get_chemical_symbols()
    if not set(symbols) <= ELEMENTS:
        issues.append(f"unsupported_elements={sorted(set(symbols) - ELEMENTS)}")
    if _formula(atoms) != expected_formula:
        issues.append(f"formula={_formula(atoms)} expected={expected_formula}")
    if not np.isfinite(atoms.positions).all():
        issues.append("nonfinite_coordinates")
    if len(atoms) > 1:
        distances = [np.linalg.norm(atoms.positions[i] - atoms.positions[j]) for i in range(len(atoms)) for j in range(i)]
        if min(distances) < 0.65:
            issues.append(f"atom_collision_min_A={min(distances):.4f}")
    if not _connected(atoms):
        issues.append("disconnected_covalent_graph")
    if np.ptp(atoms.positions, axis=0).max() > 15.0:
        issues.append("unreasonably_large_extent")
    return issues


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    entries: list[dict] = []
    # Deduplicate only within one molecule/experiment family.  The same
    # geometry is intentionally allowed to appear in Tier 2 and Tier 3 when
    # it serves a different scientific label (e.g. H2O2 trans).
    seen_fingerprints: set[tuple[str, str, tuple[float, ...]]] = set()
    counters: dict[str, int] = {}
    for tier, name, base, modes in _seed_specs():
        expected = _formula(base)
        # Include a baseline seed in every family.  It makes it possible to
        # report the seed geometry separately from the coordinate scans.
        all_modes = [("static_seed", base.copy(), 0.0)] + modes
        for mode, atoms, coordinate in all_modes:
            issues = validate(atoms, expected)
            # A distance-matrix fingerprint catches accidental exact duplicates
            # without depending on translation or rotation.
            dmat = np.linalg.norm(atoms.positions[:, None, :] - atoms.positions[None, :, :], axis=-1)
            fp = tuple(np.round(dmat[np.triu_indices(len(atoms), 1)], 5))
            scoped_fp = (tier, name, fp)
            if scoped_fp in seen_fingerprints and mode != "static_seed":
                # Symmetric atoms can produce an identical point; retaining it
                # would overweight one geometry and waste GPAW time.
                continue
            seen_fingerprints.add(scoped_fp)
            stem = name.lower().replace("-", "_")
            idx = counters.get(stem, 0)
            counters[stem] = idx + 1
            key = f"{tier}_{stem}_{mode}_{idx:03d}"
            entries.append({
                "key": key,
                "tier": tier,
                "molecule": name,
                "variant": name,
                "formula": expected,
                "mode": mode,
                "coordinate": float(coordinate),
                "coordinate_unit": "angstrom_or_degree_or_scale",
                "base_source": "ASE-G2" if name not in {"CH3F", "N2H2_cis", "N2H2_trans", "ethylene_oxide"} else "constructed_chemical_seed",
                "numbers": atoms.numbers.astype(int).tolist(),
                "positions_angstrom": atoms.positions.astype(float).tolist(),
                "valid": not issues,
                "validation_issues": issues,
            })
    invalid = [e for e in entries if not e["valid"]]
    if invalid:
        raise RuntimeError("Invalid geometry entries: " + json.dumps(invalid[:3], indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "small_molecule_transfer_manifest_v1",
        "convention": {"xc": "PBE", "setups": "hgh", "mode": "fd", "grid_spacing_angstrom": 0.2, "vacuum_bohr": 4.0},
        "separation": {
            "tier1_target_pes": ["H2", "N2"],
            "tier1_transferability_pes_separate_manifest": ["HF", "CO", "F2"],
            "tier2_transferability": ["H2O", "CO2", "HCN", "NH3", "CH4", "H2CO", "H2O2", "C2H2", "C2H4", "C2H6", "CH3OH", "CH3F", "N2H2_cis", "N2H2_trans"],
            "tier3_isomer_pairs": [["ethanol", "dimethyl_ether"], ["acetaldehyde", "ethylene_oxide"], ["H2O2_cis", "H2O2_trans"], ["N2H2_cis", "N2H2_trans"]],
        },
        "n_entries": len(entries),
        "n_molecules": len({e["molecule"] for e in entries}),
        "entries": entries,
    }
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote={args.out}")
    print(f"entries={len(entries)} molecules={payload['n_molecules']} invalid={len(invalid)}")
    for tier in ("tier1_transferability", "tier2_transferability", "tier3_isomer_pairs"):
        block = [e for e in entries if e["tier"] == tier]
        print(f"{tier}: entries={len(block)} molecules={len({e['molecule'] for e in block})}")


if __name__ == "__main__":
    main()
