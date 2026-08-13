#!/usr/bin/env python
"""Check plots of reference PES curves (GPAW SCF E vs bond length).

Useful to manually judge whether a diatomic PES is a clean single minimum
before deciding which to keep in the manuscript figure.  Styling: Computer
Modern Sans font, no plt.title, y-axis "E (Hartree)".

Usage:
    python scripts/plot_pes_check.py \\
      --systems "H2:path/target.h5" "Cl2:path/target.h5" "O2:path/target.h5" \\
      --out /tmp/pes_check --combined combined.png
"""
from __future__ import annotations

import argparse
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
COLORS = {"H2": "#123b68", "Cl2": "#c0392b", "O2": "#1e8449", "N2": "#6c3483",
          "Li2": "#7f8c8d", "F2": "#8e44ad"}


def load(target_h5: Path) -> tuple[str, np.ndarray, np.ndarray]:
    rows = []
    formula = ""
    with h5py.File(target_h5, "r") as target:
        for key in target.keys():
            grp = target[key]
            r = float(grp.attrs.get("bond_length_bohr", grp.attrs.get("scan_coordinate", np.nan)))
            e = float(grp.attrs["total_energy_hartree"])
            formula = str(grp.attrs.get("formula", formula))
            rows.append((r, e))
    rows.sort()
    r = np.array([x[0] for x in rows])
    e = np.array([x[1] for x in rows])
    return formula, r, e


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--systems", required=True, nargs="+", metavar="FORMULA:PATH")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--combined", type=str, default="pes_check_combined.png")
    args = p.parse_args()

    data = []
    for spec in args.systems:
        formula, path = spec.split(":", 1)
        formula, r, e = load(Path(path))
        data.append((formula, r, e))

    args.out.mkdir(parents=True, exist_ok=True)

    for formula, r, e in data:
        color = COLORS.get(formula, "#000000")
        fig, ax = plt.subplots(figsize=(4.8, 3.4))
        ax.plot(r, e, "o-", ms=4, lw=1.5, color=color)
        imin = int(np.argmin(e))
        ax.plot(r[imin], e[imin], "D", ms=7, color="crimson",
                label=f"min R={r[imin]:.1f} bohr")
        ax.set_xlabel("Bond length (bohr)")
        ax.set_ylabel("E (Hartree)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=9)
        fig.tight_layout()
        out = args.out / f"pes_{formula}.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote={out} ({formula}) n={len(r)} min_R={r[imin]:.1f} bohr")

    # Combined (each system normalized to its own min for shape comparison).
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for formula, r, e in data:
        color = COLORS.get(formula, "#000000")
        ax.plot(r, e - e.min(), "o-", ms=4, lw=1.4, color=color, label=formula)
    ax.set_xlabel("Bond length (bohr)")
    ax.set_ylabel("E - E$_{\\mathrm{min}}$ (Hartree)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    combined = args.out / args.combined
    fig.savefig(combined, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote={combined}")
    print("PES_CHECK_DONE")


if __name__ == "__main__":
    main()
