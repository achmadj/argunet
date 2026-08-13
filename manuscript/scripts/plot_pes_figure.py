#!/usr/bin/env python
"""Plot the manuscript PES figure: H2 (left) + Cl2 (right), true vs prediction.

- H2 panel: y-axis label "E (Hartree)"; Cl2 panel: NO y-label.
- Each panel sized to the golden ratio (width : height = phi).
- Legend ("reference" / "prediction" / "not converged") placed inside each panel.
- Panels tagged (a) / (b); NO plot titles.

Reads target energies from the PES target H5 (attrs true_energy_hartree,
bond_length_bohr) and the prediction (density-injected) energies from the
from-h5 injection JSON (per_mol records carrying energy_pred_hartree).
"""
import argparse
import json
import re
import numpy as np
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 8.5,
    "axes.linewidth": 0.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
})

# Unified palette shared by all appmains-r7 figures.
COL_REF = "#1f77b4"   # reference (true) curve  -- matches train/loss blue
COL_PRED = "#d62728"  # prediction (density-injected) -- matches val/loss red
COL_NC = "gray"       # non-converged points

PHI = (1.0 + 5.0 ** 0.5) / 2.0  # golden ratio


def _parse_R_from_key(key):
    # e.g. h2_r1p4_bohr or cl2_target_pes_cl2_r3p8_bohr -> 1.4 / 3.8
    m = re.search(r"_r(\d+)p(\d+)_bohr", key)
    if m:
        return float(f"{m.group(1)}.{m.group(2)}")
    return None


def load_true(target_h5, prefix):
    rows = []
    with h5py.File(target_h5, "r") as f:
        for k in f.keys():
            if prefix and not k.startswith(prefix):
                continue
            a = f[k].attrs
            E = a.get("total_energy_hartree", a.get("true_energy_hartree"))
            if E is None:
                continue
            R = a.get("bond_length_bohr")
            if R is None:
                R = _parse_R_from_key(k)
            if R is None:
                continue
            rows.append((float(R), float(E)))
    rows.sort()
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])


def load_inject(inject_json):
    EV_PER_HA = 27.211386245988
    with open(inject_json) as f:
        d = json.load(f)
    per = d.get("per_molecule") or d.get("per_mol") or d.get("records") or []
    rows = []
    for r in per:
        R = r.get("bond_length_bohr")
        if R is None:
            R = _parse_R_from_key(r.get("key", ""))
        if R is None:
            continue
        E = r.get("energy_pred_hartree")
        if E is None and r.get("e_pred_eV") is not None:
            E = float(r["e_pred_eV"]) / EV_PER_HA
        conv = bool(r.get("converged", True))
        rows.append((float(R), E, conv))
    rows.sort(key=lambda x: x[0])
    R = np.array([r[0] for r in rows])
    E = np.array([r[1] if r[1] is not None else np.nan for r in rows])
    C = np.array([r[2] for r in rows], dtype=bool)
    return R, E, C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h2-target-h5", required=True)
    ap.add_argument("--h2-inject-json", required=True)
    ap.add_argument("--cl2-target-h5", required=True)
    ap.add_argument("--cl2-inject-json", required=True)
    ap.add_argument("--h2-prefix", default="h2_target_pes_")
    ap.add_argument("--cl2-prefix", default="cl2_target_pes_")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    h2R, h2T = load_true(args.h2_target_h5, args.h2_prefix)
    h2Ri, h2I, h2C = load_inject(args.h2_inject_json)
    cl2R, cl2T = load_true(args.cl2_target_h5, args.cl2_prefix)
    cl2Ri, cl2I, cl2C = load_inject(args.cl2_inject_json)

    # Panel size at the golden ratio: height = width / phi.
    panel_w = 3.3
    panel_h = panel_w / PHI
    fig, axes = plt.subplots(1, 2, figsize=(2 * panel_w + 0.5, panel_h + 0.9))

    def panel(ax, tag, Rt, Tt, Ri, Ei, Ci, ylabel):
        ax.plot(Rt, Tt, "o-", color=COL_REF, lw=1.5, ms=4, label="reference")
        ax.plot(Ri[Ci], Ei[Ci], "s--", color=COL_PRED, lw=1.5, ms=4, label="prediction")
        if (~Ci).any():
            ax.plot(Ri[~Ci], Ei[~Ci], "x", color=COL_NC, ms=6, label="not converged")
        if ylabel:
            ax.set_ylabel("E (Hartree)")
        ax.set_xlabel("bond length (bohr)")
        ax.text(0.10, 0.05, tag, transform=ax.transAxes, ha="left", va="bottom",
                fontsize=9, fontweight="bold")
        ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9, borderpad=0.3,
                  labelspacing=0.35)
        ax.tick_params(top=False, right=False)

    panel(axes[0], "(a)", h2R, h2T, h2Ri, h2I, h2C, True)
    panel(axes[1], "(b)", cl2R, cl2T, cl2Ri, cl2I, cl2C, False)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(args.out, dpi=300, bbox_inches="tight", pad_inches=0.02)
    if args.out.lower().endswith(".png"):
        fig.savefig(args.out[:-4] + ".pdf", bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
