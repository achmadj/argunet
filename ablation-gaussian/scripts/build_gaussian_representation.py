#!/usr/bin/env python
"""Build the full element-resolved Gaussian representation store (option B).

Writes a single H5 with one group per molecule::

    /<key>
      channels   (6, dx, dy, dz) float32   [H, C, N, O, F, bg]
      attrs: key, formula, shape, cell, sigma_A, z_weight, background,
             centered_vacuum_bohr=4.0, builder_version

Grid geometry (shape + cell) comes from the target H5 ``n_pseudo`` /
``cell_angstrom`` so the store is exactly aligned with trainer and evaluator.
Positions are centered with ``Atoms(center(vacuum=4.0 * Bohr))`` and channels
are generated with the shared ``models.gaussian_rep`` math (Z-weight, 3-sigma
truncation, per-species sigma, bg = 1.0).

Sharding: ``--shard-idx/--shard-total`` split the key list deterministically
(round-robin) for SLURM arrays.  ``--max-mols N`` takes the first N keys
(only for smoke tests).  Re-running over an existing file is skipped per key
(resume).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.gaussian_rep import (
    ELEMENT_NAMES,
    N_CHANNELS,
    SIGMA_ANGSTROM,
    centered_positions,
    gaussian_channels,
)
from models.splits import load_molecule_keys

BUILDER_VERSION = "1.0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-h5", required=True)
    parser.add_argument("--raw-h5", required=True)
    # Repeatable: pass several split key lists (train + val + test) so the
    # store contains every key the trainer/evaluator may request.
    parser.add_argument("--keys-json", required=True, action="append",
                        help="Key list JSON (repeatable). Canonical shapes accepted.")
    parser.add_argument("--out-h5", required=True)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--shard-total", type=int, default=1)
    parser.add_argument("--max-mols", type=int, default=0, help="Only first N keys (smoke)")
    parser.add_argument("--sigma-scale", type=float, default=1.0)
    parser.add_argument("--no-z-weight", action="store_true")
    parser.add_argument("--no-background", action="store_true",
                        help="Write 5 channels only (ablation default keeps bg)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.shard_total < 1 or not (0 <= args.shard_idx < args.shard_total):
        raise ValueError("bad shard args")

    all_keys: list[str] = []
    for path in args.keys_json:
        loaded = load_molecule_keys(path)
        if not loaded:
            raise ValueError(f"No keys from {path}")
        all_keys.extend(loaded)
    # Preserve order, drop exact duplicates (a key should appear once).
    seen = set()
    keys: list[str] = []
    for key in all_keys:
        if key in seen:
            continue
        seen.add(key)
        keys.append(key)
    print(f"key lists: " + " + ".join(str(p) for p in args.keys_json) +
          f"  -> {len(keys)} unique keys", flush=True)
    if args.max_mols > 0:
        keys = keys[: args.max_mols]
    keys = [key for i, key in enumerate(keys) if i % args.shard_total == args.shard_idx]
    print(f"[shard {args.shard_idx}/{args.shard_total}] {len(keys)} keys", flush=True)

    out_path = Path(args.out_h5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ftrain = h5py.File(args.training_h5, "r")
    fraw = h5py.File(args.raw_h5, "r")
    n_written = n_skipped = n_missing = 0
    t0 = time.time()
    with h5py.File(str(out_path), "a") as fout:
        # Root convention attrs are written by every part (identical content);
        # the merge step carries them from part 0 into the final store.
        if "builder_version" not in fout.attrs:
            fout.attrs["builder_version"] = BUILDER_VERSION
            fout.attrs["sigma_A"] = SIGMA_ANGSTROM.tolist()
            fout.attrs["z_weight"] = not args.no_z_weight
            fout.attrs["background"] = not args.no_background
            fout.attrs["sigma_scale"] = args.sigma_scale
            fout.attrs["centering"] = "Atoms.center(vacuum=4.0*Bohr)"
            fout.attrs["n_channels"] = 5 if args.no_background else N_CHANNELS
            fout.attrs["channel_order"] = np.asarray(
                (*ELEMENT_NAMES, ) + (() if args.no_background else ("bg",)),
                dtype=h5py.special_dtype(vlen=str),
            )
        for i, key in enumerate(keys):
            if key in fout:
                n_skipped += 1
                continue
            if key not in ftrain or key not in fraw:
                n_missing += 1
                print(f"  WARN missing key in H5: {key}", flush=True)
                continue
            group = ftrain[key]
            raw_group = fraw[key]
            target = np.asarray(group["n_pseudo"], dtype=np.float32)
            cell = np.asarray(group.attrs["cell_angstrom"], dtype=np.float32)
            shape = target.shape
            numbers = np.asarray(raw_group["numbers"], dtype=np.int32)
            positions = centered_positions(numbers, np.asarray(raw_group["positions"], dtype=np.float32))
            if not np.isfinite(positions).all():
                raise ValueError(f"non-finite centered positions for {key}")
            five = gaussian_channels(
                positions, numbers, cell, shape,
                sigma_scale=args.sigma_scale, z_weight=not args.no_z_weight,
            )
            if not np.isfinite(five).all():
                raise ValueError(f"non-finite gaussian channels for {key}")
            if args.no_background:
                channels = five
            else:
                bg = np.ones((1, *shape), dtype=np.float32)
                channels = np.concatenate([five, bg], axis=0)
            grp = fout.create_group(key)
            grp.attrs["key"] = key
            grp.attrs["formula"] = str(np.asarray(group.attrs["formula"]))
            grp.attrs["shape"] = np.asarray(shape, dtype=np.int64)
            grp.attrs["cell"] = np.asarray(cell, dtype=np.float32)
            grp.attrs["sigma_A"] = SIGMA_ANGSTROM.tolist()
            grp.attrs["z_weight"] = not args.no_z_weight
            grp.attrs["background"] = not args.no_background
            grp.create_dataset("channels", data=channels, dtype="float32", compression="lzf")
            n_written += 1
            if (i + 1) % 1000 == 0 or i == len(keys) - 1:
                elapsed = time.time() - t0
                rate = max(n_written, 1) / max(elapsed, 1e-9)
                print(f"  [{i+1}/{len(keys)}] written={n_written} skipped={n_skipped} "
                      f"({elapsed:.0f}s, {rate:.2f} mol/s, ETA {(len(keys)-i-1)/max(rate,1e-9):.0f}s)", flush=True)
    ftrain.close()
    fraw.close()
    print(f"[shard {args.shard_idx}/{args.shard_total}] DONE written={n_written} "
          f"skipped={n_skipped} missing={n_missing} out={out_path}", flush=True)


if __name__ == "__main__":
    main()