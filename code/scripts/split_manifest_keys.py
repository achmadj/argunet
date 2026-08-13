#!/usr/bin/env python
"""Write evaluator key lists from a geometry manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    payload = json.loads(args.manifest.read_text())
    entries = payload["entries"]
    groups: dict[str, list[str]] = {}
    for entry in entries:
        group = entry.get("experiment_group", entry["tier"])
        groups.setdefault(group, []).append(entry["key"])
        groups.setdefault(f"molecule:{entry['molecule']}", []).append(entry["key"])
        groups.setdefault(f"tier:{entry['tier']}", []).append(entry["key"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, keys in groups.items():
        safe = name.replace(":", "_").replace("/", "_")
        (args.out_dir / f"{safe}.json").write_text(json.dumps({"molecules": [{"key": k} for k in keys]}, indent=2) + "\n")
    print(f"wrote={len(groups)} key lists to {args.out_dir}")
    for name, keys in sorted(groups.items()):
        if name.startswith(("experiment", "tier:", "molecule:")):
            print(f"{name}: {len(keys)}")


if __name__ == "__main__":
    main()
