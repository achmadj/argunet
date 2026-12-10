# ARGnet

ARGnet predicts pseudo-electron densities of QM9 molecules directly from atomic
coordinates. A superposition of atomic densities (SAD) is used as the input
prior and the network learns only the correction, so the valence electron count
is conserved by construction. The predicted density can be injected once into a
fixed-density GPAW Kohn–Sham solver to obtain total energy, HOMO, LUMO and gap
without running an SCF cycle.

This repository contains the code, data and experiment artifacts for the paper
*Deep Learning Prediction of Molecular Electron Density* (J. Phys. Chem. A,
jp-2026-05969g).

## Contents

| Path | Description |
|---|---|
| `code/models/` | Model, dataset, training entry point, split handling |
| `code/scripts/` | Evaluation, density injection, dataset generation, analysis |
| `jobs/` | SLURM job scripts for training, evaluation and ablations |
| `experiments/` | Run configurations, logs and metric files (per-molecule arrays included) |
| `ablation-gaussian/` | Gaussian-prior control with matched budget |
| `data/` | QM9 splits, injection data, PES inputs, equivariance results, analysis output |
| `environment/environment.yml` | Pinned conda environment |

## Results (10,000-molecule test set)

| Quantity | Value |
|---|---|
| Density ε-MAE (mean / median) | 0.395% / 0.316% |
| Voxel MAE | 3.12 × 10⁻⁴ e/Å³ |
| R² | 0.99996 |
| Total-energy error (mean / median) | 12.9 / 6.9 meV |
| Molecules within 43 meV | 95.8% |

Ablations (test ε-MAE): no residual 0.817%, Gaussian prior 1.434%, no attention
0.426%, no valence normalization 0.744%. Learning curve with 1k / 10k / 50k
training molecules: 2.481% / 0.841% / 0.507%.

## Getting started

```bash
conda env create -f environment/environment.yml
```

- Train: `code/models/train.py`
- Density evaluation: `code/scripts/eval_val_attn_resunet.py`
- Single-shot energy injection: `code/scripts/eval_inject_attn_resunet.py`

Exact configurations are in `jobs/`. GPAW (HGH setups) is needed for reference
generation and injection.

## Notes

Large files are not tracked: reference HDF5 datasets, `last.pt` checkpoints and
predicted density grids. The `best.pt` checkpoints for the golden and
no-attention runs are attached to the GitHub release. The manuscript is not
distributed through this repository.

## Contact

Achmad Jaelani — BRIN / Universitas Indonesia

achmad.jaelani31@ui.ac.id
