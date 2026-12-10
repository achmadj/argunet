#!/usr/bin/env python3
"""Aggregate KS20 batch inject results: |dE| frame-consistency per molecule/group.

Inputs (mahameru):
  models/experiments/ks20c_rot/results/gen-inject/gen_inject_shard_{0,1}_of_2_ks20k.json
  models/experiments/ks20c_rot/ks20_mols.json  (mol -> group mapping, if present)

Outputs: stdout table + JSON summary. Correlate with parity run5 self_mae/tgt_mae
(mahoni) as a follow-up step.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROTDIR = Path("/mgpfs/home/jaelani/3d-unet-qm9-jctc/models/experiments/ks20c_rot")
GENDIR = ROTDIR / "results" / "gen-inject"


def load_shards():
    recs = []
    for i in (0, 1):
        p = GENDIR / f"gen_inject_shard_{i}_of_2_ks20k.json"
        if not p.exists():
            print(f"MISSING: {p}", file=sys.stderr)
            continue
        d = json.load(open(p))
        recs.extend(d["per_molecule"])
    return recs


def main():
    recs = load_shards()
    print(f"total records: {len(recs)}")
    if len(recs) < 520:
        print(f"INCOMPLETE ({len(recs)}/520) -- partial view only", file=sys.stderr)

    by_mol = defaultdict(list)
    for r in recs:
        by_mol[r["mol"]].append(r)

    # optional group mapping
    groups = {}
    mp = ROTDIR / "ks20_mols.json"
    if mp.exists():
        groups = json.load(open(mp))

    print(f"\n{'mol':>22} {'formula':>7} {'n':>3} {'conv%':>6} "
          f"{'|dE|frame-std meV':>17} {'|dE|frame-max meV':>17} {'|dE|vs-ref mean meV':>21}")
    rows = []
    for mol, rs in sorted(by_mol.items()):
        des = np.array([r["delta_e_meV"] for r in rs])
        conv = np.mean([r["converged"] for r in rs]) * 100
        fstd = float(des.std())
        fmax = float(np.abs(des - des.mean()).max())
        rows.append({"mol": mol, "formula": rs[0].get("formula", "?"),
                     "n": len(rs), "conv_pct": conv,
                     "frame_std_meV": fstd, "frame_max_meV": fmax,
                     "vsref_mean_meV": float(np.abs(des).mean()),
                     "group": groups.get(mol, "?") if isinstance(groups, dict) else "?"})
        print(f"{mol:>22} {rows[-1]['formula']:>7} {len(rs):>3} {conv:>5.0f}% "
              f"{fstd:>17.2f} {fmax:>17.2f} {np.abs(des).mean():>21.1f}")

    out = ROTDIR / "results" / "gen-inject" / "ks20k_aggregate.json"
    json.dump(rows, open(out, "w"), indent=1)
    print(f"\nwrote {out}")

    # group rollup
    gr = defaultdict(list)
    for r in rows:
        gr[r["group"]].append(r["frame_std_meV"])
    print("\ngroup frame-std rollup (meV):")
    for g, v in sorted(gr.items()):
        print(f"  {g}: n={len(v)} mean={np.mean(v):.2f} max={np.max(v):.2f}")


if __name__ == "__main__":
    main()
