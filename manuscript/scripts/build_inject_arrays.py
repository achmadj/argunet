#!/usr/bin/env python
"""Aggregate the 16 from-h5 injection shards into the npz arrays consumed by
make_figs_data.py, so the injection_deltas figure uses the FULL 10,000-molecule
test set (not the partial 2,910).

Reads the `*_of_16_fromh5.json` shard format produced by
code/scripts/eval_inject_attn_resunet.py (per-molecule records carry
`abs_error_{e,homo,lumo,gap}_meV`). Each column is aggregated independently,
skipping only the values that are missing/NaN on that column; this reproduces
the n=10,000 (total/HOMO) and n=9,993 (LUMO/gap — 7 molecules have NaN
eigenvalues) counts of data/injection/inject_full_arrays.json.
"""
import argparse
import glob
import json
import math
import numpy as np


def _valid(x):
    return x is not None and not (isinstance(x, float) and math.isnan(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-glob", required=True,
                    help="glob for shard JSONs, e.g. .../test_inject_shard_*_of_16_fromh5.json")
    ap.add_argument("--out", required=True, help="output .npz path")
    args = ap.parse_args()

    files = sorted(glob.glob(args.shard_glob))
    dE, dH, dL, dG = [], [], [], []
    nfiles = 0
    for f in files:
        with open(f) as fh:
            d = json.load(fh)
        per = d.get("per_molecule") or d.get("per_mol") or []
        for r in per:
            e = r.get("abs_error_e_meV")
            h = r.get("abs_error_homo_meV")
            l = r.get("abs_error_lumo_meV")
            g = r.get("abs_error_gap_meV")
            if _valid(e):
                dE.append(float(e))
            if _valid(h):
                dH.append(float(h))
            if _valid(l):
                dL.append(float(l))
            if _valid(g):
                dG.append(float(g))
        nfiles += 1
    n = len(dE)
    np.savez(args.out, abs_dE_total_meV=np.array(dE), abs_dE_homo_meV=np.array(dH),
             abs_dE_lumo_meV=np.array(dL), abs_dE_gap_meV=np.array(dG), n=np.array([n]))
    print(f"aggregated {nfiles} shard files, {n} molecules -> {args.out}")
    for name, arr in [("dE", dE), ("dHOMO", dH), ("dLUMO", dL), ("dGap", dG)]:
        a = np.array(arr)
        print(f"  {name}: mean={a.mean():.1f} meV median={np.median(a):.1f} meV")


if __name__ == "__main__":
    main()
