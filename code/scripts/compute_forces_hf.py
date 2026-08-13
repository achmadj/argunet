#!/usr/bin/env python
"""Hellmann-Feynman forces from predicted vs true density grids (numerical integral).
Test set 100 mols default, HGH valence Z.
"""
import argparse, json, pathlib, re, sys
import numpy as np, h5py
from ase import Atoms
from ase.units import Bohr

VAL_Z = {1:1, 6:4, 7:5, 8:6, 9:7}

def parse_formula(f):
    import re
    return f

def compute_hf_forces(numbers, positions, cell, n_grid, spacing):
    """numbers: (N,), positions: (N,3) Angstrom, cell: (3,3) diag, n_grid: (Nx,Ny,Nz) float, spacing: float or array"""
    # assume cell diag orthorhombic, spacing = cell.diag / shape
    shape = np.array(n_grid.shape, dtype=int)
    cell_diag = np.diag(cell) if cell.shape==(3,3) else np.array([cell[0,0], cell[1,1], cell[2,2]])
    dx = cell_diag / shape
    dV = float(np.prod(dx))
    # grid coordinates: voxel centers
    xs = (np.arange(shape[0]) + 0.5) * dx[0]
    ys = (np.arange(shape[1]) + 0.5) * dx[1]
    zs = (np.arange(shape[2]) + 0.5) * dx[2]
    # to avoid large mesh 64k *3 ~ 192k OK, compute per atom integral via broadcasting chunk
    # flatten grid
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    grid_pos = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)  # (Nvox,3)
    rho_flat = n_grid.ravel()  # e/Ang^3
    forces = []
    for idx, (num, R) in enumerate(zip(numbers, positions)):
        Z = VAL_Z.get(int(num), int(num))
        # electron contribution: Z * int rho(r) * (r - R)/|r-R|^3 dV
        dr = grid_pos - R  # (Nvox,3)
        r = np.linalg.norm(dr, axis=1)
        # regularize near nucleus: skip r < 0.2 Angstrom (~h) to avoid 1/r^2 singularity
        mask = r > 0.25
        # compute integrand: rho * dr / r^3
        inv_r3 = np.zeros_like(r)
        inv_r3[mask] = 1.0 / (r[mask]**3)
        # weighted
        contrib = (rho_flat[:,None] * dr * inv_r3[:,None]).sum(axis=0) * dV
        e_term = Z * contrib
        # nucleus-nucleus repulsion term: - Z * sum_{beta != alpha} Z_beta (R_beta - R_alpha)/|R_beta - R_alpha|^3  but formula earlier: F = Z*(int - sum Z_beta ... )
        # Actually earlier: F = Z*(int - sum Z_beta (R_beta - R_alpha)/|...|^3 ) with sign? Check Wikipedia: F = Z*(int rho*(r-R)/|r-R|^3 - sum Z_alpha ... )
        # Use that.
        nuc = np.zeros(3)
        for j, (num2, R2) in enumerate(zip(numbers, positions)):
            if j == idx: continue
            Z2 = VAL_Z.get(int(num2), int(num2))
            d = R2 - R
            dist = np.linalg.norm(d)
            if dist < 1e-6: continue
            nuc += Z2 * d / (dist**3)
        f = Z * (contrib - nuc) if False else e_term - Z * nuc  # e_term already Z*int, so Z*int - Z*nuc
        # Actually e_term = Z*int, so total = Z*int - Z*nuc = Z*(int - nuc)
        # So f = Z*int - Z*nuc
        # But nuc currently sum Z2*d/r^3, so Z*nuc = Z*sum...
        # So f = e_term - Z*nuc
        f = e_term - Z * nuc
        forces.append(f)
    return np.array(forces)  # (N,3) eV/Ang? Units: rho e/Ang^3 * Ang^-2 * Ang^3 = e/Ang^2 * Z => e^2/Ang^2 ~ eV/Ang? Need Hartree conversion? Approx.
    # Units: rho e/A^3, dr/r^3 1/A^2, dV A^3 => e/A^2, *Z (e) => e^2/A^2 => 14.4 eV/A * (e^2/A) ? Factor 14.3996 eV*Ang / e^2 . So multiply by 14.4
    # We omitted Coulomb constant. For comparison pred vs true, constant cancels, so relative ok.

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred-h5", default="/mgpfs/home/jaelani/3d-unet-qm9-jctc/models/experiments/attn-resunet-paper-botk5-v2-a100/results/test-full/test_pred_grids.h5")
    p.add_argument("--training-h5", default="/home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5")
    p.add_argument("--raw-h5", default="/home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5")
    p.add_argument("--density-json", default="/mgpfs/home/jaelani/3d-unet-qm9-jctc/models/experiments/attn-resunet-paper-botk5-v2-a100/results/test-full/test_density_metrics.json")
    p.add_argument("--out", default="/mgpfs/home/jaelani/3d-unet-qm9-jctc/results/forces/force_errors.json")
    p.add_argument("--max-mols", type=int, default=100)
    args = p.parse_args()
    import json, h5py
    dm=json.load(open(args.density_json)) if pathlib.Path(args.density_json).exists() else {"per_molecule":[]}
    keys=[r["key"] for r in dm.get("per_molecule",[])]
    if not keys:
        # fallback to pred h5 keys
        import h5py as h5
        with h5.File(args.pred_h5,"r") as f:
            keys=list(f.keys())[:args.max_mols]
    else:
        keys=keys[:args.max_mols]
    print(f"Computing forces for {len(keys)} mols", flush=True)
    import h5py
    f_pred=h5py.File(args.pred_h5,"r")
    f_train=h5py.File(args.training_h5,"r")
    f_raw=h5py.File(args.raw_h5,"r")
    results=[]
    for i,k in enumerate(keys):
        try:
            # load pred
            obj=f_pred[k]
            if isinstance(obj, h5py.Dataset):
                n_pred=np.array(obj, dtype=np.float32)
            elif "n_pred" in obj:
                n_pred=np.array(obj["n_pred"], dtype=np.float32)
            else:
                # try group with dataset named same?
                n_pred=np.array(obj[list(obj.keys())[0]], dtype=np.float32)
            n_true=np.array(f_train[k]["n_pseudo"], dtype=np.float32)
            numbers=np.array(f_raw[k]["numbers"])
            positions=np.array(f_raw[k]["positions"], dtype=float)
            cell=np.array(f_train[k].attrs["cell_angstrom"], dtype=float)
            # ensure 3x3
            if cell.shape==(3,):
                cell=np.diag(cell)
            elif cell.shape==(3,3):
                pass
            else:
                cell=np.diag(np.array([20,20,20],float))
            # positions are already centered? raw positions are not centered, but we center as in inject: Atoms.center
            # For forces, need positions relative to cell origin. Use positions as stored + centering offset?
            # Simplify: use positions as in raw + center correction: Atoms.center(vacuum=4*Bohr) then cell from train
            from ase import Atoms
            from ase.units import Bohr
            atoms=Atoms(numbers=numbers, positions=positions)
            atoms.center(vacuum=4.0*Bohr)
            atoms.cell=cell
            pos_centered=atoms.get_positions()
            # compute forces pred vs true
            # HF forces need consistent positions: use centered
            fp=compute_hf_forces(numbers, pos_centered, cell, n_pred, 0.2)
            ft=compute_hf_forces(numbers, pos_centered, cell, n_true, 0.2)
            # error metrics: MAE per atom, max
            diff=np.linalg.norm(fp-ft, axis=1)  # per atom
            # convert to eV/Ang via Coulomb 14.3996 factor (approx)
            diff_eV = diff * 14.3996457
            fp_eV = np.linalg.norm(fp, axis=1)*14.3996457
            # also compute total force norm error
            results.append(dict(key=k, formula=str(np.array(f_train[k].attrs["formula"])), n_atoms=int(len(numbers)), mean_abs_force_error=float(diff_eV.mean()), max_abs_force_error=float(diff_eV.max()), median_abs_force_error=float(np.median(diff_eV)), forces_pred=fp.tolist(), forces_true=ft.tolist()))
            if (i+1)%10==0:
                print(f" [{i+1}/{len(keys)}] {k} mean {diff_eV.mean():.3f} eV/A max {diff_eV.max():.3f}", flush=True)
        except Exception as e:
            import traceback
            print(f" ERROR {k}: {e}", flush=True)
            traceback.print_exc()
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    summary=dict(n=len(results), mean_mae=float(np.mean([r["mean_abs_force_error"] for r in results])) if results else 0, median_mae=float(np.median([r["mean_abs_force_error"] for r in results])) if results else 0, p95=float(np.percentile([r["mean_abs_force_error"] for r in results],95)) if results else 0, max=float(np.max([r["max_abs_force_error"] for r in results])) if results else 0, per_molecule=results)
    json.dump(summary, open(args.out,"w"), indent=2)
    print(f"SAVED {args.out} n={len(results)} mean {summary["mean_mae"]:.3f} p95 {summary["p95"]:.3f}", flush=True)
    f_pred.close(); f_train.close(); f_raw.close()

if __name__=="__main__":
    main()
