#!/usr/bin/env python
"""Plot true GPAW and injected-density H2 PES curves."""
from __future__ import annotations

import argparse
import csv
import json
import re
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


def bond_length(key: str) -> float:
    match = re.search(r"r(\d+p\d+)_bohr", key)
    if match is None:
        raise ValueError(f"Cannot parse bond length from {key}")
    return float(match.group(1).replace("p", "."))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--target-h5", required=True, type=Path)
    p.add_argument("--injection-json", required=True, type=Path)
    p.add_argument("--out-prefix", required=True, type=Path)
    args = p.parse_args()

    hartree_ev = 27.211386245988
    injection = json.loads(args.injection_json.read_text())
    rows = injection["per_molecule"]

    records = []
    with h5py.File(args.target_h5, "r") as target:
        for row in rows:
            key = row["key"]
            e_true_ha = float(target[key].attrs["total_energy_hartree"])
            e_inject_ha = float(row["e_pred_eV"]) / hartree_ev
            records.append(
                {
                    "key": key,
                    "r_bohr": bond_length(key),
                    "e_true_ha": e_true_ha,
                    "e_inject_ha": e_inject_ha,
                    "delta_meV": float(row["delta_e_meV"]),
                    "abs_error_meV": float(row["abs_error_e_meV"]),
                    "converged": bool(row["converged"]),
                    "n_iters": int(row["n_iters"]),
                    "density_eps_mae_pct": float(row["density_eps_mae_pct"]),
                }
            )
    records.sort(key=lambda row: row["r_bohr"])

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_prefix.with_suffix(".csv")
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    r = np.array([row["r_bohr"] for row in records])
    e_true = np.array([row["e_true_ha"] for row in records])
    e_inject = np.array([row["e_inject_ha"] for row in records])
    delta = np.array([row["delta_meV"] for row in records])
    converged = np.array([row["converged"] for row in records], dtype=bool)

    fig, (ax_energy, ax_error) = plt.subplots(
        2, 1, figsize=(8.2, 7.0), sharex=True, gridspec_kw={"height_ratios": [3, 1.35]}
    )
    ax_energy.plot(r, e_true, "o-", color="#123b68", lw=2.0, ms=5, label="GPAW SCF true")
    ax_energy.plot(r, e_inject, "s--", color="#c44e52", lw=1.8, ms=4.5, label="GPAW injected prediction")
    if np.any(~converged):
        ax_energy.scatter(
            r[~converged],
            e_inject[~converged],
            facecolors="none",
            edgecolors="#c44e52",
            s=100,
            linewidths=1.8,
            label="injection not converged (50 it.)",
            zorder=5,
        )
    ax_energy.set_ylabel("E (Hartree)")
    ax_energy.grid(alpha=0.25)
    ax_energy.legend(frameon=False, fontsize=9)

    ax_error.axhline(0.0, color="black", lw=0.8)
    ax_error.plot(r, delta, "o-", color="#8172b2", lw=1.8, ms=4.5)
    ax_error.scatter(r[~converged], delta[~converged], color="#c44e52", marker="x", s=55, zorder=5)
    ax_error.set_xlabel("H–H bond length (bohr)")
    ax_error.set_ylabel("ΔE (meV)")
    ax_error.grid(alpha=0.25)
    ax_error.set_xticks(np.arange(0.5, 2.51, 0.2))

    fig.text(
        0.12,
        0.01,
        "HGH/PBE finite difference; h=0.2 Å; vacuum=4 bohr; fixed-density eigensolver max=50",
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    png_path = args.out_prefix.with_suffix(".png")
    pdf_path = args.out_prefix.with_suffix(".pdf")
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"png={png_path}")
    print(f"pdf={pdf_path}")
    print(f"csv={csv_path}")
    print(f"n={len(records)} nonconverged={int((~converged).sum())}")


if __name__ == "__main__":
    main()
