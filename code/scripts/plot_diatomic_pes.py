#!/usr/bin/env python
"""Plot true and fixed-density-injection PES curves for Tier-1 diatomics."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Latin Modern Sans", "DejaVu Sans"],
    "mathtext.fontset": "cm",
    "font.size": 11,
    "axes.linewidth": 0.9,
})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--target-h5", type=Path, required=True)
    p.add_argument("--result-json", type=Path, action="append", required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    manifest = {e["key"]: e for e in json.loads(args.manifest.read_text())["entries"]}
    records = {}
    for path in args.result_json:
        data = json.loads(path.read_text())
        for rec in data.get("per_molecule", []):
            records[rec["key"]] = rec
    curves = defaultdict(list)
    with h5py.File(args.target_h5, "r") as target:
        for key, rec in records.items():
            entry = manifest.get(key, {})
            molecule = entry.get("molecule", rec.get("formula", key))
            group = target[key]
            coordinate = float(entry.get("coordinate", group.attrs.get("bond_length_bohr", np.nan)))
            energy_true = float(group.attrs["total_energy_hartree"])
            energy_pred = float(rec["e_pred_eV"]) / 27.211386245988
            curves[molecule].append((coordinate, energy_true, energy_pred, bool(rec.get("converged", False))))
    molecules = sorted(curves)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharey=False)
    axes = axes.ravel()
    rows = []
    for ax, molecule in zip(axes, molecules):
        points = sorted(curves[molecule])
        x = np.array([a[0] for a in points])
        true = np.array([a[1] for a in points])
        pred = np.array([a[2] for a in points])
        conv = np.array([a[3] for a in points], dtype=bool)
        # Relative energies make different molecules comparable while keeping
        # the true-vs-predicted curve shape readable.
        true_rel = true - true.min()
        pred_rel = pred - true.min()
        ax.plot(x, true_rel, "o-", ms=3, lw=1.5, label="GPAW SCF true")
        ax.plot(x, pred_rel, "s--", ms=3, lw=1.2, label="density-injected")
        if (~conv).any():
            ax.scatter(x[~conv], pred_rel[~conv], marker="x", s=45, color="crimson", label="not converged (50)")
        ax.set_xlabel("Bond length (bohr)")
        ax.set_ylabel("E (Hartree)")
        ax.grid(alpha=0.25)
        for xx, et, ep, cc in points:
            rows.append({"molecule": molecule, "bond_length_bohr": xx, "true_hartree": et, "pred_hartree": ep, "converged": cc})
    for ax in axes[len(molecules):]:
        ax.remove()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=180)
    fig.savefig(args.out.with_suffix(".pdf"))
    args.out.with_suffix(".csv").write_text("molecule,bond_length_bohr,true_hartree,pred_hartree,converged\n" + "\n".join(f"{r['molecule']},{r['bond_length_bohr']:.8f},{r['true_hartree']:.12f},{r['pred_hartree']:.12f},{int(r['converged'])}" for r in rows) + "\n")
    print(f"wrote={args.out} points={len(rows)} molecules={molecules}")


if __name__ == "__main__":
    main()
