#!/usr/bin/env python3
"""Element-presence analysis for the density test metrics (manuscript Table 1).

Reproduces every number reported in the manuscript's element-resolved analysis
from the full per-molecule array of the golden test run:

  - Table tab:element: F / N / O "with" vs "without" MAE and ratio.
  - Pure-hydrocarbon (C,H only) mean epsilon-MAE.
  - Pearson correlation of per-molecule error with heteroatom count and with
    heavy-atom count.
  - Per-molecule R2 percentiles and outlier counts.
  - Top-5 worst outliers and N dose-response.

Usage:
    python3 scripts/analyze_element_presence.py \
        --metrics models/experiments/attn-resunet-paper-botk5-v2-a100/results/test-full/test_density_metrics.json \
        --out data/analysis/element_presence_metrics.json

The input JSON must contain the "per_molecule" array with fields
{key, formula, mae, eps_mae_pct, r2} (the full-SI version, not the
summary-only version).
"""
import argparse
import json
import re
import sys

INTEGER_ATOM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def atom_counts(formula):
    """Return {element: count} parsed from QM9 Hill-notation formulas."""
    counts = {}
    for el, num in INTEGER_ATOM_RE.findall(formula):
        counts[el] = counts.get(el, 0) + (int(num) if num else 1)
    return counts


def heteroatom_count(formula):
    c = atom_counts(formula)
    return c.get("N", 0) + c.get("O", 0) + c.get("F", 0)


def heavy_atom_count(formula):
    c = atom_counts(formula)
    return sum(n for el, n in c.items() if el != "H")


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return float("nan")
    if n % 2:
        return xs[n // 2]
    return (xs[n // 2 - 1] + xs[n // 2]) / 2


def pct(xs, q):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return float("nan")
    k = (n - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, n - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def pearson(x, y):
    n = len(x)
    if n < 2:
        return float("nan")
    mx = mean(x)
    my = mean(y)
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y))
    vx = sum((a - mx) ** 2 for a in x)
    vy = sum((b - my) ** 2 for b in y)
    if vx == 0 or vy == 0:
        return float("nan")
    return cov / ((vx * vy) ** 0.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.metrics) as f:
        data = json.load(f)
    per = data.get("per_molecule")
    if not per:
        sys.exit("no per_molecule array in %s (use the full-SI version)" % args.metrics)

    elements = {"F": [[], []], "N": [[], []], "O": [[], []]}
    hydrocarbon_eps = []
    r2s = []
    hetero = []
    heavy = []
    eps = []
    n_dose = {}

    for r in per:
        formula = r.get("formula", "")
        mae = r.get("mae")
        e = r.get("eps_mae_pct")
        r2 = r.get("r2")
        if mae is None or e is None or r2 is None or not formula:
            continue
        counts = atom_counts(formula)
        for el in elements:
            (elements[el][0] if counts.get(el, 0) > 0 else elements[el][1]).append(mae)
        if set(counts) <= {"C", "H"}:
            hydrocarbon_eps.append(e)
        r2s.append(r2)
        hetero.append(heteroatom_count(formula))
        heavy.append(heavy_atom_count(formula))
        eps.append(e)
        nN = counts.get("N", 0)
        if 0 <= nN <= 4:
            n_dose.setdefault(nN, []).append(mae)

    table = {}
    for el, (with_, without_) in elements.items():
        mw = mean(with_)
        mwo = mean(without_)
        table[el] = {
            "with_n": len(with_),
            "with_mae": mw,
            "without_n": len(without_),
            "without_mae": mwo,
            "ratio": (mw / mwo) if mwo else float("nan"),
        }

    out = {
        "n_molecules": len(per),
        "element_presence": table,
        "hydrocarbon": {
            "n": len(hydrocarbon_eps),
            "eps_mae_mean_pct": mean(hydrocarbon_eps),
        },
        "pearson": {
            "eps_vs_hetero_count": pearson(hetero, eps),
            "eps_vs_heavy_atoms": pearson(heavy, eps),
            "mae_vs_hetero_count": pearson(hetero, [r["mae"] for r in per]),
            "mae_vs_heavy_atoms": pearson(heavy, [r["mae"] for r in per]),
        },
        "r2_percentiles": {
            "p1": pct(r2s, 1),
            "p5": pct(r2s, 5),
            "frac_gt_0p9999": mean(r2 > 0.9999 for r2 in r2s),
            "n_lt_0p999": sum(1 for r2 in r2s if r2 < 0.999),
        },
        "worst_outliers_top5": [
            {"key": r["key"], "formula": r["formula"], "eps_mae_pct": r["eps_mae_pct"]}
            for r in sorted(per, key=lambda x: x["eps_mae_pct"], reverse=True)[:5]
        ],
        "n_dose_response": {
            str(n): {"n": len(v), "mean_mae": mean(v)} for n, v in sorted(n_dose.items())
        },
    }

    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
