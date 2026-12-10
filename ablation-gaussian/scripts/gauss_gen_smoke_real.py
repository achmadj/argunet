"""Real-data generation smoke (run on cluster-ui): build 16 molecules, validate
against the same 16-key subset, and report per-molecule size + full-store estimate."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/achmadjae/3d-unet-qm9-jctc")
sys.path.insert(0, str(ROOT / "ablation-gaussian"))
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

TRAINING = "/home/achmadjae/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5"
RAW = "/home/achmadjae/gpaw-qm9/dataset/raw/qm9_full.h5"
OUT = ROOT / ".tmp/gauss_smoke16.h5"
SUBKEYS = ROOT / ".tmp/gauss_smoke16_keys.json"

from models.splits import load_molecule_keys

sub = load_molecule_keys(str(ROOT / ".tmp/paper_qm9_train_keys.json"))[:16]
json.dump({"molecules": [{"key": k} for k in sub]}, open(SUBKEYS, "w"))
print(f"subset keys: {len(sub)}", flush=True)


def run(cmd):
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    proc = subprocess.run([str(c) for c in cmd], text=True, capture_output=True)
    print(proc.stdout[-2500:] if proc.stdout else "(no stdout)", flush=True)
    if proc.returncode != 0:
        print(proc.stderr[-3000:] if proc.stderr else "(no stderr)", flush=True)
        raise SystemExit(proc.returncode)


if OUT.exists():
    OUT.unlink()
run([sys.executable, "-u", "ablation-gaussian/scripts/build_gaussian_representation.py",
     "--training-h5", TRAINING, "--raw-h5", RAW,
     "--keys-json", ".tmp/paper_qm9_train_keys.json",
     "--keys-json", ".tmp/paper_qm9_val_keys.json",
     "--keys-json", ".tmp/paper_qm9_test_keys.json",
     "--out-h5", str(OUT), "--max-mols", "16"])
run([sys.executable, "-u", "ablation-gaussian/scripts/validate_gaussian_representation.py",
     "--training-h5", TRAINING, "--raw-h5", RAW,
     "--keys-json", str(SUBKEYS), "--gaussian-h5", str(OUT),
     "--sample-size", "16", "--onthefly-size", "16"])

n = OUT.stat().st_size
print(f"\n16 mols -> {n/1e6:.2f} MB  (per-mol {n/16/1e3:.1f} KB compressed)")
print(f"full store (133,885) -> ~{n/16*133885/1e9:.1f} GB")
print(f"24 parts -> ~{(n/16*133885)/24/1e9:.2f} GB each", flush=True)
print("GAUSS-GEN-SMOKE-OK")