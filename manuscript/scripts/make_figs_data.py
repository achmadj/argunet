#!/usr/bin/env python3
"""Generate data-driven figures for the r7 manuscript (v2 AttentionResUNet run).

Reads inputs from the SI package layout (relative to the argunet repository
root, i.e. the parent of manuscript/scripts), so it runs unchanged from any
checkout:

  - history.jsonl                experiments/attn-resunet-paper-botk5-v2-a100/logs/
  - test_density_metrics.json    experiments/attn-resunet-paper-botk5-v2-a100/results/test-full/
  - inject_full_arrays.json      data/injection/

Figures are written to manuscript/figures/.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter, MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/attn-resunet-paper-botk5-v2-a100"
TMP_HISTORY = EXP / "logs/history.jsonl"
TMP_METRICS = EXP / "results/test-full/test_density_metrics.json"
TMP_INJECT = ROOT / "data/injection/inject_full_arrays.json"
FIG = ROOT / "manuscript/figures"

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "font.size": 11,
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linewidth": 0.6,
    "figure.dpi": 150,
})

# Unified palette across ALL appmains-r7 figures (including the PES figure):
#   blue  = reference / training / mean
#   red   = prediction / validation
#   orange= median line
#   slate = histogram bars / neutral accuracy
C_TRAIN = "#1f77b4"
C_VAL = "#d62728"
C_MED = "#e67e22"
C_OURS = "#d62728"
C_LIT = "#7f8c8d"
C_ACC = "#2c3e50"


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- loss curves
hist = [json.loads(l) for l in open(TMP_HISTORY)]
ep = [r["epoch"] + 1 for r in hist]
tr = [r["train_mae"] for r in hist]
va = [r["val_mae"] for r in hist]
best_i = int(np.argmin(va))
fig, ax = plt.subplots(figsize=(5.4, 5.4 / 1.618))  # golden-ratio height
ax.plot(ep, tr, "-o", ms=2.6, lw=1.3, color=C_TRAIN, label="Train MAE", alpha=0.9)
ax.plot(ep, va, "-s", ms=2.6, lw=1.3, color=C_VAL, label="Validation MAE", alpha=0.9)
ax.axvline(ep[best_i], color="k", ls="--", lw=0.9, alpha=0.6)
ax.annotate(f"best @ ep{ep[best_i]}\n{va[best_i]:.3e}",
            xy=(ep[best_i], va[best_i]), xytext=(ep[best_i] - 16, va[best_i] * 3.2),
            fontsize=8.5, arrowprops=dict(arrowstyle="->", lw=0.8))
ax.set_yscale("log")
ax.set_xlabel("Epoch")
ax.set_ylabel(r"MAE (e/$\mathrm{\AA^3}$)")
ax.set_xlim(0, 51)
ax.legend(frameon=False, loc="upper right")
save(fig, "loss_curves_v2")

# ------------------------------------------------------- test MAE distribution
tm = json.load(open(TMP_METRICS))
maes = np.array([m["mae"] for m in tm["per_molecule"]]) * 1e4  # plot in 1e-4 e/A^3 units
mean_mae = maes.mean()
med_mae = np.median(maes)
fig, ax = plt.subplots(figsize=(5.4, 5.4 / 1.618))  # golden-ratio height
bins = np.linspace(0, np.percentile(maes, 99.0), 60)
ax.hist(maes, bins=bins, color=C_ACC, alpha=0.82, edgecolor="white", linewidth=0.3)
ax.axvline(mean_mae, color=C_VAL, lw=1.4, label=f"mean = {mean_mae:.2f}")
ax.axvline(med_mae, color=C_MED, lw=1.4, ls="--", label=f"median = {med_mae:.2f}")
ax.set_xlabel(r"Per-molecule MAE ($10^{-4}$ e/$\mathrm{\AA^3}$)")
ax.set_ylabel("Count")
ax.set_yscale("log")
ax.xaxis.set_major_locator(MaxNLocator(8))
ax.legend(frameon=False)
save(fig, "mae_distribution_test")

# ------------------------------------------------------------ SOTA comparison
# palette order worst->best: DeepDFT, OrbNet, ChargE3Net, 3D-ResNet, This work
models = ["DeepDFT", "OrbNet-Equi", "ChargE3Net", "3D-ResNet (Li)", "This work"]
vals = [0.270, 0.206, 0.196, 0.140, tm["eps_mae_mean_pct"]]
colors = [C_LIT, C_LIT, C_LIT, C_LIT, C_OURS]
fig, ax = plt.subplots(figsize=(5.4, 5.4 / 1.618))  # golden-ratio height
ypos = np.arange(len(models))[::-1]
bars = ax.barh(ypos, vals, color=colors, alpha=0.88, edgecolor="white", height=0.62)
for y, v in zip(ypos, vals):
    ax.text(v + 0.006, y, f"{v:.3f}", va="center", fontsize=9,
            fontweight="bold" if v == vals[-1] else "normal")
ax.set_yticks(ypos)
ax.set_yticklabels(models)
ax.set_xlabel(r"$\varepsilon$-MAE (%)  (lower is better)")
ax.set_xlim(0, max(vals) * 1.18)
ax.grid(axis="y", alpha=0)
ax.set_axisbelow(True)
save(fig, "sota_comparison_v2")

# ------------------------------------------------------ injection distributions
inj = json.load(open(TMP_INJECT))
panels = [("e", r"$|\Delta E_{\mathrm{total}}|$ (meV)"),
          ("homo", r"$|\Delta$HOMO$|$ (meV)"),
          ("lumo", r"$|\Delta$LUMO$|$ (meV)"),
          ("gap", r"$|\Delta$Gap$|$ (meV)")]
# each panel golden-ratio (height = width/phi); 2x2 grid
_pw = 3.3
_ph = _pw / 1.618
fig, axes = plt.subplots(2, 2, figsize=(2 * _pw, 2 * _ph))
for ax, (k, lab) in zip(axes.flat, panels):
    arr = np.array(inj[k])
    arr_clip = arr[arr <= np.percentile(arr, 99)]
    ax.hist(arr_clip, bins=50, color=C_ACC, alpha=0.82, edgecolor="white", linewidth=0.3)
    ax.axvline(arr.mean(), color=C_VAL, lw=1.3, label=f"mean {arr.mean():.1f}")
    ax.axvline(np.median(arr), color=C_MED, lw=1.3, ls="--",
               label=f"median {np.median(arr):.1f}")
    ax.set_xlabel(lab, fontsize=9.5)
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=7.6, loc="upper right")
    ax.tick_params(labelsize=8.5)
axes.flat[0].set_ylabel("Count")
axes.flat[2].set_ylabel("Count")
fig.tight_layout()
save(fig, "injection_deltas_v2")

print("ALL DATA FIGURES DONE")
