#!/usr/bin/env python
"""Aggregate the 16 from-h5 injection shards into the npz arrays consumed by
make_figs_data.py, so the injection_deltas figure uses the FULL 10,000-molecule
test set (not the partial 2,910)."""
import argparse
import glob
import json
import numpy as np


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
        for r in d.get("per_mol", []):
            e = r.get("abs_dE_total_meV")
            h = r.get("abs_dE_homo_meV")
            l = r.get("abs_dE_lumo_meV")
            g = r.get("abs_dE_gap_meV")
            if e is None or h is None or l is None or g is None:
                continue
            dE.append(float(e)); dH.append(float(h)); dL.append(float(l)); dG.append(float(g))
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
