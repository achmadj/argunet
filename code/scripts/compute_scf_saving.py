#!/usr/bin/env python
"""SCF acceleration: SAD init vs n_ML init -> n_iter saving (GPAW HGH).
100 mol subset, compare converged SCF n_iter to 1e-5 eV.
"""
import argparse, json, pathlib, numpy as np, h5py, time
from ase import Atoms
from ase.units import Bohr, Hartree

def run_scf(numbers, positions, cell, n_init=None, h=0.2, convergence_energy=1e-5):
    from gpaw import GPAW
    atoms=Atoms(numbers=numbers, positions=positions)
    atoms.center(vacuum=4.0*Bohr)
    atoms.cell=cell
    calc=GPAW(h=h, mode="fd", xc="PBE", setups="hgh", spinpol=False, occupations={"name":"fermi-dirac","width":0.01}, txt=None, convergence={"energy":convergence_energy, "density":1e-4})
    atoms.calc=calc
    try:
        if n_init is not None:
            calc.initialize(atoms)
            # inject n_init into initial density before SCF? Use set_positions logic
            # GPAW initial density is from SAD; we overwrite density after initialize but before SCF
            # Need to handle shape match as in inject_hgh
            nx,ny,nz=calc.density.nt_sG.shape[1:]
            full=n_init.astype(np.float64)
            def axis_slice(s,d):
                if s==d: return slice(0,d)
                if s==d+1: return slice(1,1+d)
                start=(s-d)//2
                return slice(start, start+d)
            sx=axis_slice(full.shape[0], nx)
            sy=axis_slice(full.shape[1], ny)
            sz=axis_slice(full.shape[2], nz)
            calc.density.nt_sG[0]=full[sx,sy,sz]*(Bohr**3)
            calc.density.interpolate_pseudo_density()
            calc.density.calculate_pseudo_charge()
            calc.hamiltonian.update(calc.density)
        t0=time.time()
        e=atoms.get_potential_energy()
        # get n_iter from calculator
        n_iter=getattr(calc, "n_iter", None)
        # gpaw stores iteration count in calc.scf? Try different attrs
        if n_iter is None:
            n_iter=getattr(getattr(calc, "scf", None), "niter", None) or getattr(getattr(calc, "scf", None), "n_iter", None)
        if n_iter is None:
            n_iter=0
        dt=time.time()-t0
        atoms.calc=None
        del calc
        return e, int(n_iter), dt, True
    except Exception as exc:
        import traceback
        tb=traceback.format_exc()
        try:
            atoms.calc=None
            del calc
        except: pass
        return None, 0, 0, f"{type(exc).__name__}: {exc}\n{tb[:500]}"

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--pred-h5", default="/mgpfs/home/jaelani/3d-unet-qm9-jctc/models/experiments/attn-resunet-paper-botk5-v2-a100/results/test-full/test_pred_grids.h5")
    p.add_argument("--training-h5", default="/home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5")
    p.add_argument("--raw-h5", default="/home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5")
    p.add_argument("--out", default="/mgpfs/home/jaelani/3d-unet-qm9-jctc/results/forces/scf_saving_100.json")
    p.add_argument("--max-mols", type=int, default=100)
    args=p.parse_args()
    import h5py, pathlib, json
    f_pred=h5py.File(args.pred_h5,"r")
    f_train=h5py.File(args.training_h5,"r")
    f_raw=h5py.File(args.raw_h5,"r")
    keys=list(f_pred.keys())[:args.max_mols]
    print(f"SCF saving for {len(keys)} mols", flush=True)
    results=[]
    for i,k in enumerate(keys):
        try:
            obj=f_pred[k]
            if isinstance(obj, h5py.Dataset):
                n_pred=np.array(obj, dtype=np.float32)
            elif "n_pred" in obj:
                n_pred=np.array(obj["n_pred"], dtype=np.float32)
            else:
                n_pred=np.array(obj[list(obj.keys())[0]], dtype=np.float32)
            numbers=np.array(f_raw[k]["numbers"])
            positions=np.array(f_raw[k]["positions"], dtype=float)
            cell=np.array(f_train[k].attrs["cell_angstrom"], dtype=float)
            if cell.shape==(3,): cell=np.diag(cell)
            # SAD baseline: run without n_init (default SAD)
            e_sad, iter_sad, dt_sad, ok_sad = run_scf(numbers, positions, cell, n_init=None)
            e_ml, iter_ml, dt_ml, ok_ml = run_scf(numbers, positions, cell, n_init=n_pred)
            if ok_sad is not True or ok_ml is not True:
                print(f" [{i+1}/{len(keys)}] {k} FAILED sad_ok={ok_sad} ml_ok={ok_ml}", flush=True)
                results.append(dict(key=k, formula=str(np.array(f_train[k].attrs["formula"])), n_atoms=int(len(numbers)), sad_iter=iter_sad, ml_iter=iter_ml, sad_ok=str(ok_sad), ml_ok=str(ok_ml), status="error"))
                continue
            saving = iter_sad - iter_ml
            pct = saving/max(iter_sad,1)*100
            print(f" [{i+1}/{len(keys)}] {k} SAD {iter_sad} ML {iter_ml} saving {saving} ({pct:.0f}%)", flush=True)
            results.append(dict(key=k, formula=str(np.array(f_train[k].attrs["formula"])), n_atoms=int(len(numbers)), sad_iter=iter_sad, ml_iter=iter_ml, saving=saving, pct=pct, sad_time=dt_sad, ml_time=dt_ml, status="ok"))
        except Exception as e:
            import traceback
            print(f" ERROR {k}: {e}", flush=True)
            traceback.print_exc()
            results.append(dict(key=k, status="error", error=str(e)))
    ok=[r for r in results if r.get("status")=="ok"]
    if ok:
        avg_sad=sum(r["sad_iter"] for r in ok)/len(ok)
        avg_ml=sum(r["ml_iter"] for r in ok)/len(ok)
        avg_save=sum(r["saving"] for r in ok)/len(ok)
        print(f"AVG SAD {avg_sad:.1f} ML {avg_ml:.1f} saving {avg_save:.1f} ({avg_save/avg_sad*100:.1f}%)", flush=True)
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(n=len(keys), n_ok=len(ok), results=results), open(args.out,"w"), indent=2)
    print(f"SAVED {args.out}", flush=True)
    f_pred.close(); f_train.close(); f_raw.close()

if __name__=="__main__":
    main()
