"""Smoke test: compute 1 missing molecule."""
import h5py, numpy as np
from ase import Atoms
from ase.units import Bohr, Hartree
from gpaw import GPAW, KohnShamConvergenceError

key = "dsgdb9nsd_001386"
print(f"Testing {key} with smearing...")

raw = h5py.File("/home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5", "r")
nums = raw[key]["numbers"][:]
positions = np.asarray(raw[key]["positions"][:], dtype=np.float64)
numbers = np.asarray(nums, dtype=np.int32)
raw.close()
atoms = Atoms(numbers=numbers, positions=positions)
atoms.center(vacuum=4.0 * Bohr)
print(f"  Atoms: {len(numbers)}, formula: {atoms.get_chemical_formula()}")

calc = GPAW(h=0.2, mode="fd", xc="PBE", setups="hgh",
            spinpol=False, txt=None,
            occupations={"name": "fermi-dirac", "width": 0.01})
atoms.calc = calc
e_scf = float(atoms.get_potential_energy())
n_pseudo = calc.get_pseudo_density()
print(f"  SCF converged! Energy: {e_scf:.6f} eV, n_pseudo shape: {n_pseudo.shape}")

# SAD: initialize fresh calculator, no SCF
calc2 = GPAW(h=0.2, mode="fd", xc="PBE", setups="hgh", spinpol=False, txt=None)
atoms2 = atoms.copy()
atoms2.calc = calc2
calc2.initialize(atoms2)
calc2.initialize_positions(atoms2)
sad = calc2.density.nt_sG[0].copy() / (Bohr ** 3)
print(f"  SAD shape: {sad.shape}")

calc = None; calc2 = None
print("  SMOKE TEST PASSED")
