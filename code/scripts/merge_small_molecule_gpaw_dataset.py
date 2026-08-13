#!/usr/bin/env python
"""Merge sharded small-molecule raw/target/SAD HDF5 outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shard-dir", type=Path, action="append", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: args.out_dir / f"{name}.h5" for name in ("raw", "target", "sad")}
    keys: list[str] = []
    reports = []
    for shard in args.shard_dir:
        reports.append(json.loads((shard / "generation_report.json").read_text()))
        with h5py.File(shard / "raw.h5", "r") as raw_in, h5py.File(shard / "target.h5", "r") as target_in, h5py.File(shard / "sad.h5", "r") as sad_in:
            if not paths["raw"].exists():
                raw_out = h5py.File(paths["raw"], "w")
                target_out = h5py.File(paths["target"], "w")
                sad_out = h5py.File(paths["sad"], "w")
            else:
                raw_out = h5py.File(paths["raw"], "a")
                target_out = h5py.File(paths["target"], "a")
                sad_out = h5py.File(paths["sad"], "a")
            try:
                for key in raw_in.keys():
                    if key in raw_out or key in target_out or key in sad_out:
                        raise RuntimeError(f"duplicate key while merging: {key}")
                    raw_in.copy(key, raw_out)
                    target_in.copy(key, target_out)
                    sad_in.copy(key, sad_out)
                    keys.append(key)
            finally:
                raw_out.close()
                target_out.close()
                sad_out.close()
    keys = sorted(keys)
    (args.out_dir / "keys.json").write_text(json.dumps({"molecules": [{"key": key} for key in keys]}, indent=2) + "\n")
    (args.out_dir / "merge_report.json").write_text(json.dumps({"n_keys": len(keys), "shards": reports}, indent=2) + "\n")
    print(f"merged={len(keys)} out={args.out_dir}")


if __name__ == "__main__":
    main()
