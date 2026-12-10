#!/usr/bin/env python
"""Merge per-process Gaussian part files into the single final store.

HDF5 has no safe multi-writer mode, so generation is sharded into
``part_XXX.h5`` files (one writer each) and this step produces the final
``gaussian_trainval.h5``.  The final file carries the same root attrs as the
parts plus ``n_keys``.  Existing keys in an output path are overwritten.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", required=True, help="Pattern, e.g. /path/parts/part_%%03d.h5 (24 parts)")
    parser.add_argument("--n-parts", type=int, required=True)
    parser.add_argument("--out-h5", required=True)
    args = parser.parse_args()

    part_paths = [Path(args.parts % i) for i in range(args.n_parts)]
    missing = [str(p) for p in part_paths if not p.exists()]
    if missing:
        print(f"FATAL: missing part files: {missing}", flush=True)
        sys.exit(1)

    out_path = Path(args.out_h5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        out_path.unlink()

    n_keys = 0
    t0 = time.time()
    with h5py.File(str(out_path), "w") as fout:
        root_attrs = None
        for i, part in enumerate(part_paths):
            with h5py.File(str(part), "r") as fin:
                if root_attrs is None:
                    root_attrs = {k: v for k, v in fin.attrs.items()}
                for key in fin.keys():
                    src_grp = fin[key]
                    grp = fout.create_group(key)
                    for attr_name, value in src_grp.attrs.items():
                        grp.attrs[attr_name] = value
                    chunk = src_grp["channels"][:]
                    grp.create_dataset(
                        "channels", data=None, dtype="float32",
                        shape=chunk.shape, chunks=(1, *chunk.shape[1:]), compression="lzf",
                    )
                    grp["channels"][...] = chunk
                    n_keys += 1
            print(f"  part {i+1}/{len(part_paths)} done, total keys={n_keys}", flush=True)
        if root_attrs:
            for k, v in root_attrs.items():
                fout.attrs[k] = v
        fout.attrs["n_keys"] = n_keys
    print(f"merged {n_keys} keys -> {out_path} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()