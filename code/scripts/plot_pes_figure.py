#!/usr/bin/env python
"""Manuscript PES figure: true vs density-injected KS energy.

1x2 panels for H2 and Cl2.  Styling follows the manuscript figure revision:
  * Computer Modern Sans font (LaTeX match), mathtext Computer Modern
  * No plt.title / suptitle
  * y-axis label "E (Hartree)"

Inputs per system:
  target H5  -> group per mol with attrs bond_length_bohr, total_energy_hartree
  inject JSON-> per_molecule: {key, e_pred_eV, converged, ...}
"""
from __future__ import annotations

import argparse
import json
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

HARTREE_EV = 27.211386245988
C_TRUE = "#123b68"
C_INJ = "#c44e52"
C_NC = "#c44e52"


def load_system(target_h5: Path, inject_json: Path) -> tuple[list[dict], str]:
    inj = json.loads(inject_json.read_text())
    recs = {r["key"]: r for r in inj.get("per_molecule", [])}
    rows = []
    formula = ""
    with h5py.File(target_h5, "r") as target:
        for key, rec in recs.items():
            if key not in target:
                continue
            grp = target[key]
            r_bohr = float(grp.attrs.get("bond_length_bohr", grp.attrs.get("scan_coordinate", np.nan)))
            e_true = float(grp.attrs["total_energy_hartree"])
            e_inj = float(rec["e_pred_eV"]) / HARTREE_EV
            formula = str(grp.attrs.get("formula", formula))
            rows.append({
                "key": key, "r": r_bohr,
                "e_true": e_true, "e_inj": e_inj,
                "converged": bool(rec.get("converged", False)),
            })
    rows.sort(key=lambda r: r["r"])
    return rows, formula


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--h2-target-h5", type=Path, required=True)
    p.add_argument("--h2-inject-json", type=Path, required=True)
    p.add_argument("--cl2-target-h5", type=Path, required=True)
    p.add_argument("--cl2-inject-json", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--out-pdf", type=Path, default=None)
    args = p.parse_args()

    panels = [
        load_system(args.h2_target_h5, args.h2_inject_json),
        load_system(args.cl2_target_h5, args.cl2_inject_json),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6), sharey=False)
    for ax, (rows, formula) in zip(axes, panels):
        x = np.array([r["r"] for r in rows])
        true = np.array([r["e_true"] for r in rows])
        inj = np.array([r["e_inj"] for r in rows])
        conv = np.array([r["converged"] for r in rows])
        ax.plot(x, true, "o-", ms=4, lw=1.5, color=C_TRUE, label="GPAW SCF reference")
        ax.plot(x, inj, "s--", ms=3.5, lw=1.2, color=C_INJ, label="density-injected")
        if (~conv).any():
            ax.scatter(x[~conv], inj[~conv], marker="x", s=45, color=C_NC, zorder=5)
        # Small corner tags identify the panels (not a plt.title).
        ax.text(0.03, 0.96, formula, transform=ax.transAxes, ha="left", va="top",
                fontsize=11, fontweight="bold")
        ax.set_xlabel("Bond length (bohr)")
        ax.set_ylabel("E (Hartree)")
        ax.grid(alpha=0.25)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300, bbox_inches="tight")
    pdf = args.out_pdf or args.out.with_suffix(".pdf")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote={args.out} pdf={pdf}")


if __name__ == "__main__":
    main()
