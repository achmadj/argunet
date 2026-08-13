#!/usr/bin/env python3
"""Architecture diagram for the r7 manuscript (AttentionResUNet3D, v2 config)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG = Path(__file__).resolve().parents[2] / "manuscript/figures"
plt.rcParams.update({"font.size": 10, "font.family": "sans-serif",
                     "font.sans-serif": ["Latin Modern Sans", "CMU Sans Serif", "DejaVu Sans"],
                     "mathtext.fontset": "cm"})

C_IN = "#dbe9f6"; C_ENC = "#d6e4f0"; C_BOT = "#fdebd0"; C_ATT = "#d5f5e3"
C_DEC = "#e8daef"; C_OUT = "#fadbd8"; C_VAL = "#e8f8f5"; EDGE = "#2c3e50"

boxes = []

def box(ax, xc, yc, w, h, text, fc, fs=9, ec=EDGE, lw=1.2, weight="normal"):
    x0, y0, x1, y1 = xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2
    boxes.append((x0, y0, x1, y1, text.split("\n")[0]))
    ax.add_patch(FancyBboxPatch((x0, y0), w, h,
                 boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=lw, zorder=3))
    ax.text(xc, yc, text, ha="center", va="center", fontsize=fs, zorder=4,
            weight=weight, color="#1b2631")
    return (x0, y0, x1, y1)

def arrow(ax, p0, p1, color=EDGE, lw=1.4, style="-|>", ls="-", ms=13, alpha=1.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms,
                 color=color, lw=lw, linestyle=ls, zorder=2, shrinkA=1, shrinkB=1, alpha=alpha))

def right(b): return (b[2], (b[1] + b[3]) / 2)
def left(b): return (b[0], (b[1] + b[3]) / 2)
def top(b): return ((b[0] + b[2]) / 2, b[3])
def bottom(b): return ((b[0] + b[2]) / 2, b[1])

fig, ax = plt.subplots(figsize=(8.6, 7.4))
ax.set_xlim(0, 12); ax.set_ylim(2.4, 11.8); ax.axis("off")

b_in = box(ax, 1.5, 10.6, 2.3, 0.95, "SAD input\n$n_{\\mathrm{SAD}}(\\mathbf{r})$\n1 channel", C_IN, weight="bold")

e0 = box(ax, 1.5, 8.7, 2.3, 0.95, "ResDoubleConv\n64 ch", C_ENC)
e1 = box(ax, 1.5, 7.0, 2.3, 0.95, "ResDoubleConv\n128 ch", C_ENC)
e2 = box(ax, 1.5, 5.3, 2.3, 0.95, "ResDoubleConv\n256 ch", C_ENC)
arrow(ax, bottom(b_in), top(e0))
for a, b in [(e0, e1), (e1, e2)]:
    arrow(ax, bottom(a), top(b))
ax.text(0.62, 7.85, "maxpool\n$2^3$", fontsize=7.5, ha="center", style="italic", color="#34495e")
ax.text(0.62, 6.15, "maxpool\n$2^3$", fontsize=7.5, ha="center", style="italic", color="#34495e")

bot = box(ax, 6.0, 3.5, 4.1, 1.25,
          "Deep residual bottleneck\n$4\\times$ BottleneckResBlock3D ($k{=}5$, ratio 4)\n512 ch",
          C_BOT, weight="bold")
arrow(ax, bottom(e2), (bot[0] + 0.4, bot[3]))
ax.text(3.15, 4.35, "maxpool $2^3$", fontsize=7.5, ha="center", style="italic", color="#34495e")


d2 = box(ax, 10.5, 5.3, 2.3, 0.95, "ResDoubleConv\n256 ch", C_DEC)
d1 = box(ax, 10.5, 7.0, 2.3, 0.95, "ResDoubleConv\n128 ch", C_DEC)
d0 = box(ax, 10.5, 8.7, 2.3, 0.95, "ResDoubleConv\n64 ch", C_DEC)
arrow(ax, (bot[2] - 0.4, bot[3]), bottom(d2))
ax.text(8.85, 4.35, "trilinear up", fontsize=7.5, ha="center", style="italic", color="#34495e")
arrow(ax, top(d2), bottom(d1)); arrow(ax, top(d1), bottom(d0))
ax.text(11.55, 6.15, "trilinear\nup", fontsize=7.5, ha="center", style="italic", color="#34495e")
ax.text(11.55, 7.85, "trilinear\nup", fontsize=7.5, ha="center", style="italic", color="#34495e")

ag2 = box(ax, 6.0, 5.3, 1.95, 0.8, "Attention\nGate", C_ATT, fs=8.5, weight="bold")
ag1 = box(ax, 6.0, 7.0, 1.95, 0.8, "Attention\nGate", C_ATT, fs=8.5, weight="bold")
ag0 = box(ax, 6.0, 8.7, 1.95, 0.8, "Attention\nGate", C_ATT, fs=8.5, weight="bold")
arrow(ax, right(e2), left(ag2), color="#117a65", lw=1.5); arrow(ax, right(ag2), left(d2), color="#117a65", lw=1.5)
arrow(ax, right(e1), left(ag1), color="#117a65", lw=1.5); arrow(ax, right(ag1), left(d1), color="#117a65", lw=1.5)
arrow(ax, right(e0), left(ag0), color="#117a65", lw=1.5); arrow(ax, right(ag0), left(d0), color="#117a65", lw=1.5)
arrow(ax, (6.0, bot[3]), bottom(ag2), color="#7d3c98", lw=1.1, ls=(0, (4, 2)))
arrow(ax, (left(d2)[0], d2[3]), (ag1[0] + 1.0, ag1[1]), color="#7d3c98", lw=1.1, ls=(0, (4, 2)))
arrow(ax, (left(d1)[0], d1[3]), (ag0[0] + 1.0, ag0[1]), color="#7d3c98", lw=1.1, ls=(0, (4, 2)))

outc = box(ax, 10.5, 10.6, 2.3, 0.95, "$1{\\times}1{\\times}1$ conv\n$\\Delta\\hat{n}$, identity\n1 channel", C_OUT, fs=8.5)
arrow(ax, top(d0), bottom(outc))

val = box(ax, 6.0, 10.6, 3.5, 1.0,
          "Valence normalization\n$\\hat{n}=\\mathrm{ReLU}(n_{\\mathrm{SAD}}+\\Delta\\hat{n})"
          "\\cdot\\dfrac{N_{\\mathrm{val}}}{\\sum \\hat{n}_{\\mathrm{pos}}}$", C_VAL, fs=8.5, weight="bold")
arrow(ax, right(b_in), left(val), color="#1b4f72", lw=1.4)
arrow(ax, left(outc), right(val), color="#922b21", lw=1.4)
b_pred = box(ax, 6.0, 11.55, 2.6, 0.5, "predicted density  $\\hat{n}(\\mathbf{r})$", "#fdfefe", fs=9, weight="bold")
arrow(ax, top(val), bottom(b_pred), lw=1.5)

ax.text(1.5, 9.55, "Encoder", fontsize=10, weight="bold", ha="center", color="#1a5276")
ax.text(10.5, 9.55, "Decoder", fontsize=10, weight="bold", ha="center", color="#6c3483")
ax.text(6.0, 2.62, "bottleneck", fontsize=9, ha="center", style="italic", color="#7e5109")
ax.plot([], [], color="#117a65", lw=1.5, label="skip (encoder)")
ax.plot([], [], color="#7d3c98", lw=1.1, ls=(0, (4, 2)), label="gating (decoder)")
ax.legend(loc="lower left", frameon=False, fontsize=8, bbox_to_anchor=(0.005, 0.0))

def overlap(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])
bad = [(boxes[i][4], boxes[j][4]) for i in range(len(boxes)) for j in range(i + 1, len(boxes)) if overlap(boxes[i], boxes[j])]
print("OVERLAPS:", bad if bad else "none")

fig.savefig(f"{FIG}/architecture-attention-residual-unet.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{FIG}/architecture-attention-residual-unet.pdf", bbox_inches="tight")
print("wrote architecture-attention-residual-unet")
