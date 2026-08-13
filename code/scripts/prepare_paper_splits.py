#!/usr/bin/env python
"""Convert DeepDFT/ChargE3Net datasplits.json into local key-list JSON files.

Maps paper integer indices with ``dsgdb9nsd_{i+1:06d}``, intersects with
HGH ∩ raw ∩ SAD, and writes train/val/test molecule lists plus a coverage
report. Missing IDs are dropped (expected ~66 train / 0 val / 7 test on the
local GPAW HGH corpus).

Example::

    python scripts/prepare_paper_splits.py \\
        --datasplits-json .tmp/datasplits.json \\
        --out-dir .tmp
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.splits import (
    PAPER_INDEX_MAPPING,
    common_h5_keys,
    load_datasplits,
    membership_from_datasplits,
    write_keys_json,
)

DEFAULT_DATASPLITS = PROJECT_ROOT / ".tmp" / "datasplits.json"
DEFAULT_TRAINING_H5 = "/home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5"
DEFAULT_RAW_H5 = "/home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5"
DEFAULT_SAD_H5 = "/home/jaelani/gpaw-qm9/dataset/gpaw_qm9_sad_grids_hgh_133k.h5"


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare paper-protocol QM9 key lists")
    parser.add_argument("--datasplits-json", type=Path, default=DEFAULT_DATASPLITS)
    parser.add_argument("--training-h5", default=DEFAULT_TRAINING_H5)
    parser.add_argument("--raw-h5", default=DEFAULT_RAW_H5)
    parser.add_argument("--sad-h5", default=DEFAULT_SAD_H5)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / ".tmp")
    args = parser.parse_args()

    if not args.datasplits_json.is_file():
        raise FileNotFoundError(
            f"Missing datasplits JSON: {args.datasplits_json}. "
            "Expected ChargE3Net/figshare datasplits.json under .tmp/"
        )
    for path in (args.training_h5, args.raw_h5, args.sad_h5):
        if not Path(path).is_file():
            raise FileNotFoundError(path)

    print(f"datasplits: {args.datasplits_json}", flush=True)
    print(f"mapping:    {PAPER_INDEX_MAPPING}", flush=True)
    print(f"training:   {args.training_h5}", flush=True)
    print(f"raw:        {args.raw_h5}", flush=True)
    print(f"sad:        {args.sad_h5}", flush=True)

    # Validate raw structure early (clear error if file is corrupt).
    raw_splits = load_datasplits(args.datasplits_json)
    print(
        f"paper sizes: train={len(raw_splits['train'])} "
        f"val={len(raw_splits['validation'])} test={len(raw_splits['test'])}",
        flush=True,
    )

    available = common_h5_keys(args.training_h5, args.raw_h5, args.sad_h5)
    print(f"local HGH∩raw∩SAD: {len(available)} keys", flush=True)

    membership = membership_from_datasplits(args.datasplits_json, available)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_path = args.out_dir / "paper_qm9_train_keys.json"
    val_path = args.out_dir / "paper_qm9_val_keys.json"
    test_path = args.out_dir / "paper_qm9_test_keys.json"
    coverage_path = args.out_dir / "paper_qm9_split_coverage.json"

    write_keys_json(train_path, membership.train_keys)
    write_keys_json(val_path, membership.val_keys)
    write_keys_json(test_path, membership.test_keys)

    coverage = {
        **membership.meta,
        "outputs": {
            "train_keys_json": str(train_path.resolve()),
            "val_keys_json": str(val_path.resolve()),
            "test_keys_json": str(test_path.resolve()),
        },
        "n_available_h5": len(available),
        "training_h5": args.training_h5,
        "raw_h5": args.raw_h5,
        "sad_h5": args.sad_h5,
    }
    with coverage_path.open("w") as handle:
        json.dump(coverage, handle, indent=2)
        handle.write("\n")

    for role in ("train", "val", "test"):
        block = membership.meta[role]
        print(
            f"  {role:5s}: kept={block['n_kept']:6d} / requested={block['n_requested']:6d} "
            f"(missing={block['n_missing']})",
            flush=True,
        )
        if block["n_missing"] and block["n_missing"] <= 20:
            print(f"         missing: {block['missing_keys']}", flush=True)
        elif block["n_missing"]:
            print(f"         missing (first 10): {block['missing_keys'][:10]}", flush=True)

    print(f"wrote {train_path}", flush=True)
    print(f"wrote {val_path}", flush=True)
    print(f"wrote {test_path}", flush=True)
    print(f"wrote {coverage_path}", flush=True)


if __name__ == "__main__":
    main()
