#!/usr/bin/env python3
"""Build KS20 rotated-density pair + tare H5s on mahameru (GPFS).

For each of the 20 molecules and 24 O(24) rotations, the rotated densities
were already frame-backed on mahoni (g^-1 P_g) into the ks20c frameback H5,
keyed <mol>/<frame>. The inject script
``eval_inject_attn_resunet.py --mode custom --from-h5`` needs density entries
keyed by plain molecule key, so this script re-keys:
  ks20c_frameback.h5  <mol>/<frame>   ->  ks20_ema_density.h5 <mol>
for the canonical g00 frame of every molecule (= the orientation-frame
baseline), and builds a SEPARATE tare H5 pairing:
  ks20_tare.h5        <mol>           =  g00 density again (control: inject
                                        the same density twice -> must be
                                        bit-deterministic).

Rotated-frame densities (r01..r23) are injected under their own molecule key
by separate inject runs reading the SAME ks20c file with an explicit key list
+ a JSON key-map (mol -> <mol>/<frame>). Resolution of that mapping happens in
``run_ks20_inject.py`` (next step), not here.

Usage:
  python3 build_ks20_density_h5s.py
"""
import h5py
import json
import os
import sys

KS_DIR = "/mgpfs/home/jaelani/3d-unet-qm9-jctc/models/experiments/ks20c_rot"
FRAMEBACK = os.path.join(KS_DIR, "ks20c_frameback.h5")


def main() -> None:
    with h5py.File(FRAMEBACK, "r") as f:
        mols = sorted(f.keys())
        base_path = os.path.join(KS_DIR, "ks20_ema_density.h5")
        if os.path.exists(base_path):
            os.remove(base_path)
        with h5py.File(base_path, "w") as fo:
            for mol in mols:
                arr = f[mol]["r00"][:].astype("float32")
                fo.create_dataset(mol, data=arr, compression="lzf")
        print(f"wrote {base_path} nmol={len(mols)}", flush=True)
        tare_path = os.path.join(KS_DIR, "ks20_tare.h5")
        if os.path.exists(tare_path):
            os.remove(tare_path)
        with h5py.File(tare_path, "w") as fo:
            for mol in mols:
                arr = f[mol]["r00"][:].astype("float32")
                fo.create_dataset(mol, data=arr, compression="lzf")
        print(f"wrote {tare_path} nmol={len(mols)}", flush=True)
    json.dump({"mols": mols}, open(os.path.join(KS_DIR, "ks20_mols.json"), "w"))
    print("OK")


if __name__ == "__main__":
    main()
