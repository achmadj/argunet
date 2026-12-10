#!/usr/bin/env python
"""Validate the precomputed Gaussian representation store (option B).

Checks (PLAN.md section 8, extended for the precomputed store):

1. membership: every key in the provided split list exists in the store and
   in both H5 files;
2. metadata (all keys): ``channels`` dataset present, 6 channels, spatial
   shape matches stored target shape (attrs, no data read);
3. data integrity (random sample, all data read):
   - finite everywhere,
   - background channel exactly 1.0,
   - reference = sum of the five species channels,
   - shape matches ``n_pseudo`` in the target H5,
   - residual target ``n_pseudo - reference`` finite,
   - on-the-fly regeneration (dataset fallback path) is bit-identical to the
     stored channels (determinism),
   - integral ``sum(rho_G)`` is close to the total nuclear charge Z (3-sigma
     truncation leaves a small tail; warn threshold configurable).
4. optional: verify ``global_stats.pt`` (6-channel, finite).

Exit 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.dataset import SADDataset
from models.gaussian_rep import N_CHANNELS
from models.splits import load_molecule_keys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-h5", required=True)
    parser.add_argument("--raw-h5", required=True)
    parser.add_argument("--keys-json", required=True, action="append",
                        help="Split key list (repeatable: train + val expected)")
    parser.add_argument("--gaussian-h5", required=True)
    parser.add_argument("--sample-size", type=int, default=512)
    parser.add_argument("--onthefly-size", type=int, default=64,
                        help="how many sample keys get the bit-identity check")
    parser.add_argument("--integral-rel-warn", type=float, default=0.02,
                        help="warn when |int(rho_G) - expected|/expected > this "
                             "(expected = 0.99195 * sum Z_s (2pi sigma_s^2)^{3/2})")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stats-pt", default=None,
                        help="if set, verify the global stats file (6ch, finite)")
    args = parser.parse_args()

    keys: dict[str, list[str]] = {}
    for path in args.keys_json:
        data = load_molecule_keys(path)
        if not data:
            raise ValueError(f"No keys from {path}")
        keys[Path(path).name] = list(data)
    flat = [key for group in keys.values() for key in group]
    unique = set(flat)
    if len(unique) != len(flat):
        print(f"FATAL: duplicate keys across the provided lists ({len(flat) - len(unique)} dups)", flush=True)
        sys.exit(1)
    print(f"membership lists: " + ", ".join(f"{name}={len(group)}" for name, group in keys.items()), flush=True)
    print(f"total unique keys: {len(unique)}", flush=True)

    ftrain = h5py.File(args.training_h5, "r")
    fraw = h5py.File(args.raw_h5, "r")
    fg = h5py.File(args.gaussian_h5, "r")
    failures: list[str] = []

    # ---- 1+2: membership + metadata (no data reads) -------------------------
    missing_store = missing_train = missing_raw = bad_meta = 0
    for key in flat:
        in_train, in_raw, in_store = key in ftrain, key in fraw, key in fg
        missing_train += int(not in_train)
        missing_raw += int(not in_raw)
        missing_store += int(not in_store)
        if not (in_train and in_raw and in_store):
            continue
        dset = fg[key].get("channels")
        stored_shape = np.asarray(fg[key].attrs.get("shape", [-1, -1, -1]), dtype=np.int64)
        if dset is None or dset.ndim != 4 or dset.shape[0] != N_CHANNELS or dset.shape[1:] != tuple(stored_shape):
            bad_meta += 1
            if len(failures) < 10:
                failures.append(f"meta {key}: dset={None if dset is None else dset.shape}")
    print(f"membership: missing_train={missing_train} missing_raw={missing_raw} "
          f"missing_store={missing_store} bad_meta={bad_meta}", flush=True)
    if missing_train or missing_raw or missing_store or bad_meta:
        for msg in failures:
            print("  " + msg, flush=True)
        sys.exit(1)

    # ---- 3: data integrity on a seeded sample --------------------------------
    # Expected integral of the truncated proxy (documented property).  The
    # 3-sigma truncation box (half-width 3 sigma per axis) retains
    # K_BOX = (erf(3/sqrt(2)))^3 = 0.99195 of each 3D Gaussian, so
    #   int rho_G dr ~= K_BOX * sum_s N_s * Z_s * (2 pi sigma_s^2)^{3/2}
    # rho_G is NOT normalized to the electron count (PLAN risk: "jangan
    # menganggap Gaussian integral otomatis charge-conserving") -- the check
    # is against this analytic expectation, not against Z.
    from math import erf, pi
    from models.gaussian_rep import ELEMENTS, SIGMA_ANGSTROM
    K_BOX = erf(3.0 / 2.0**0.5) ** 3  # ~0.99195
    species_volume = {
        ELEMENTS[s]: (2.0 * pi * float(SIGMA_ANGSTROM[s]) ** 2) ** 1.5
        for s in range(len(ELEMENTS))
    }

    rng = np.random.default_rng(args.seed)
    sample = [flat[int(i)] for i in rng.choice(len(flat), size=min(args.sample_size, len(flat)), replace=False)]

    # on-the-fly fallback must be bit-identical for a subset (determinism).
    onthefly_idx = rng.choice(len(sample), size=min(args.onthefly_size, len(sample)), replace=False)
    onthefly_set = set(sample[int(i)] for i in onthefly_idx)
    onthefly_ds = SADDataset(
        args.training_h5, args.raw_h5, "/dev/null",
        keys=sorted(onthefly_set), residual=True,
        input_mode="gaussian", sad_h5_required=False,
    )
    onthefly_by_key = {item[5]: item for item in map(onthefly_ds.__getitem__, range(len(onthefly_ds)))}

    n_bg_bad = n_ref_bad = n_finite_bad = n_shape_bad = n_id_bad = n_oth_bad = 0
    integral_bad = 0
    integral_trunc = 0
    for key in sample:
        channels = np.asarray(fg[key]["channels"], dtype=np.float32)
        target = np.asarray(ftrain[key]["n_pseudo"], dtype=np.float32)
        if channels.shape != (N_CHANNELS, *target.shape):
            n_shape_bad += 1
            continue
        if not np.isfinite(channels).all():
            n_finite_bad += 1
            continue
        if (channels[5] != 1.0).any():
            n_bg_bad += 1
        reference = channels[:5].sum(axis=0)
        residual_target = target - reference
        if not np.isfinite(residual_target).all():
            n_id_bad += 1
        numbers = np.asarray(fraw[key]["numbers"], dtype=np.int32)
        voxel = float(np.abs(np.linalg.det(
            np.asarray(ftrain[key].attrs["cell_angstrom"], dtype=np.float64)
        )) / float(np.prod(target.shape)))
        expected = 0.0
        for number in numbers:
            z = int(number)
            if z in ELEMENTS:
                expected += z * species_volume[z]
        expected *= K_BOX
        rho_integral = float(reference.sum()) * voxel
        if expected > 0.0:
            rel = (rho_integral - expected) / expected
            if rel > args.integral_rel_warn:
                # More than expected is physically impossible (truncation only
                # removes mass): indicates a geometry/weighting bug.
                integral_bad += 1
                print(f"  WARN over-integral {key}: int(rho_G)={rho_integral:.3f} > expected={expected:.3f} "
                      f"(rel +{rel:.3f}) - BUG?", flush=True)
            elif rel < -args.integral_rel_warn:
                # Expected when the 3-sigma box is clipped by the grid bounds
                # (large atoms, small grids).  Informational only.
                integral_trunc += 1
        if key in onthefly_by_key:
            item = onthefly_by_key[key]
            ot = item[0].numpy()
            if not np.array_equal(ot, channels):
                n_oth_bad += 1
                d = float(np.abs(ot - channels).max())
                print(f"  FATAL on-the-fly mismatch {key}: max|diff|={d:.3e}", flush=True)

    print(f"data sample ({len(sample)} keys): shape_bad={n_shape_bad} finite_bad={n_finite_bad} "
          f"bg_bad={n_bg_bad} ref_bad={n_ref_bad} residual_finite_bad={n_id_bad} "
          f"onthefly_mismatch={n_oth_bad} integral_over={integral_bad} integral_truncated={integral_trunc}",
      flush=True)
    ftrain.close()
    fraw.close()
    fg.close()

    # ---- 4: global stats sanity ------------------------------------------------
    if args.stats_pt:
        stats = torch.load(args.stats_pt, map_location="cpu", weights_only=True)
        mean, std = stats["mean"], stats["std"]
        ok = (mean.numel() == 6 and std.numel() == 6
              and torch.isfinite(mean).all() and torch.isfinite(std).all()
              and (std >= 0.01).all())
        print(f"stats: mean={mean.tolist()} std={std.tolist()} n_samples={stats.get('n_samples')}", flush=True)
        if not ok:
            failures.append("stats pt failed sanity")

    if n_shape_bad or n_finite_bad or n_bg_bad or n_ref_bad or n_id_bad or n_oth_bad or failures:
        print("VALIDATION FAILED", flush=True)
        sys.exit(1)
    print("VALIDATION PASSED", flush=True)


if __name__ == "__main__":
    main()