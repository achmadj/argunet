#!/usr/bin/env python
"""Compute per-channel scale-only normalization statistics for SAD inputs.

Stats should be computed on the **training membership only** for fair protocol.

Legacy::

    python scripts/compute_global_stats.py \\
        --experiment-name EXP --training-h5 ... --raw-h5 ... --sad-h5 ... \\
        --sad-keys-json POOL.json --max-samples 100000

Paper / external (train keys only)::

    python scripts/compute_global_stats.py \\
        --experiment-name EXP --training-h5 ... --raw-h5 ... --sad-h5 ... \\
        --train-keys-json .tmp/paper_qm9_train_keys.json

Or reload from an experiment split manifest::

    python scripts/compute_global_stats.py \\
        --experiment-name EXP --training-h5 ... --raw-h5 ... --sad-h5 ... \\
        --from-experiment EXP
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.dataset import SADDataset
from models.splits import (
    common_h5_keys,
    load_molecule_keys,
    membership_from_datasplits,
    read_split_keys,
)


def resolve_stats_keys(args: argparse.Namespace) -> list[str] | None:
    """Return explicit key list for stats, or ``None`` to use pool + max_samples."""
    sources = [
        bool(args.from_experiment),
        bool(args.train_keys_json),
        bool(args.datasplits_json),
        bool(args.sad_keys_json),
    ]
    if sum(sources) > 1 and not (args.sad_keys_json and not any([args.from_experiment, args.train_keys_json, args.datasplits_json])):
        # Allow sad-keys alone; forbid mixing exclusive sources.
        exclusive = [args.from_experiment, args.train_keys_json, args.datasplits_json]
        if sum(bool(x) for x in exclusive) > 1:
            raise ValueError("Use only one of --from-experiment, --train-keys-json, --datasplits-json")
        if any(exclusive) and args.sad_keys_json:
            raise ValueError("--sad-keys-json cannot be combined with paper/external stats sources")

    if args.from_experiment:
        exp_dir = PROJECT_ROOT / "models" / "experiments" / args.from_experiment
        keys = read_split_keys(exp_dir, "train")
        if keys is None:
            raise FileNotFoundError(
                f"No split_train_keys.json under {exp_dir}/logs/. Train once or pass --train-keys-json."
            )
        return keys
    if args.train_keys_json:
        keys = load_molecule_keys(args.train_keys_json)
        if not keys:
            raise ValueError(f"Empty train key list: {args.train_keys_json}")
        return keys
    if args.datasplits_json:
        available = common_h5_keys(args.training_h5, args.raw_h5, args.sad_h5)
        membership = membership_from_datasplits(args.datasplits_json, available)
        return membership.train_keys
    return load_molecule_keys(args.sad_keys_json)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--training-h5", required=True)
    parser.add_argument("--raw-h5", required=True)
    parser.add_argument("--sad-h5", required=True)
    parser.add_argument("--sad-keys-json", help="Legacy pool JSON")
    parser.add_argument("--train-keys-json", help="Stats on these train keys only (paper/external)")
    parser.add_argument("--datasplits-json", help="Use paper datasplits train membership")
    parser.add_argument(
        "--from-experiment",
        help="Load train keys from models/experiments/NAME/logs/split_train_keys.json",
    )
    parser.add_argument("--max-samples", type=int, default=0,
                        help="Legacy prefix cap; ignored when using explicit train keys / datasplits")
    parser.add_argument("--multi-channel-sad", action="store_true")
    args = parser.parse_args()

    keys = resolve_stats_keys(args)
    using_fixed_membership = bool(args.from_experiment or args.train_keys_json or args.datasplits_json)
    max_samples = None if using_fixed_membership else args.max_samples

    dataset = SADDataset(
        args.training_h5, args.raw_h5, args.sad_h5,
        max_samples=max_samples,
        keys=keys,
        multi_channel=args.multi_channel_sad,
    )
    channels = 6 if args.multi_channel_sad else 1
    total = torch.zeros(channels, dtype=torch.float64)
    total_sq = torch.zeros(channels, dtype=torch.float64)
    voxel_count = 0
    for index in range(len(dataset)):
        sad, *_ = dataset[index]
        flat = sad.double().reshape(channels, -1)
        total += flat.sum(dim=1)
        total_sq += (flat * flat).sum(dim=1)
        voxel_count += flat.shape[1]
    mean = total / voxel_count
    std = (total_sq / voxel_count - mean.square()).clamp_min(0).sqrt().clamp_min(0.01)
    output = PROJECT_ROOT / "models" / "experiments" / args.experiment_name
    output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"mean": mean.float(), "std": std.float(), "n_samples": len(dataset), "n_voxels": voxel_count},
        output / "global_stats.pt",
    )
    with open(output / "global_stats.json", "w") as handle:
        json.dump(
            {
                "mean": mean.tolist(),
                "std": std.tolist(),
                "n_samples": len(dataset),
                "n_voxels": voxel_count,
                "fixed_membership": using_fixed_membership,
                "source": {
                    "from_experiment": args.from_experiment,
                    "train_keys_json": args.train_keys_json,
                    "datasplits_json": args.datasplits_json,
                    "sad_keys_json": args.sad_keys_json,
                    "max_samples": max_samples,
                },
            },
            handle,
            indent=2,
        )
    print(f"saved {channels}-channel statistics for {len(dataset)} samples to {output}", flush=True)
    print(f"mean={mean.tolist()} std={std.tolist()}", flush=True)


if __name__ == "__main__":
    main()
