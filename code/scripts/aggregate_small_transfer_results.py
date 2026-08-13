#!/usr/bin/env python
"""Aggregate density-injection JSONL/JSON results by tier, molecule, mode."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--result-json", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    metadata = {e["key"]: e for e in json.loads(args.manifest.read_text())["entries"]}
    records = {}
    for path in args.result_json:
        data = json.loads(path.read_text())
        for rec in data.get("per_molecule", []):
            records[rec["key"]] = rec
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for key, rec in records.items():
        e = metadata.get(key, {})
        groups[(e.get("tier", "unknown"), e.get("molecule", rec.get("formula", "unknown")), e.get("mode", "unknown"))].append(rec)
    summary = []
    for (tier, molecule, mode), rows in sorted(groups.items()):
        ok = [r for r in rows if r.get("status") == "ok"]
        err_e = np.asarray([r["abs_error_e_meV"] for r in ok], dtype=float)
        density = np.asarray([r["density_mae"] for r in ok], dtype=float)
        summary.append({"tier": tier, "molecule": molecule, "mode": mode, "n": len(rows), "n_ok": len(ok), "n_converged": sum(bool(r.get("converged", False)) for r in ok), "energy_mae_meV": float(err_e.mean()) if len(err_e) else None, "energy_median_meV": float(np.median(err_e)) if len(err_e) else None, "density_mae_mean": float(density.mean()) if len(density) else None})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"n_records": len(records), "n_groups": len(summary), "groups": summary}, indent=2) + "\n")
    csv_path = args.out.with_suffix(".csv")
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]) if summary else ["tier"])
        writer.writeheader()
        writer.writerows(summary)
    print(f"records={len(records)} groups={len(summary)} out={args.out}")


if __name__ == "__main__":
    main()
