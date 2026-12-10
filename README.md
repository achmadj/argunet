# ARGnet — Code, Models, and Results Package

Supporting code and data for the manuscript:

> **Deep Learning Prediction of Molecular Electron Density**
> (*J. Phys. Chem. A*, manuscript ID jp-2026-05969g)

The repository is named `argunet`; the model is referred to as **ARGnet** in the
manuscript. ARGnet predicts pseudo-electron density fields **n(r)** directly
from atomic coordinates, bypassing the iterative self-consistent field (SCF)
cycle of DFT. It takes a Superposition of Atomic Densities (SAD) as a
physically motivated input prior, learns only the residual correction, and
enforces exact valence electron-count conservation by construction. The
predicted density can be injected single-shot into a GPAW Kohn–Sham solver to
recover total energy, HOMO, LUMO, and gap without an SCF cycle.

---

## Package layout

```
argunet/
├── manuscript/            # appmains-r8 (current), appmains-r7 (archived),
│   ├── figures/           #   appref-r7.bib, all figures (PDF + PNG)
│   └── scripts/           #   figure-generation scripts (self-contained paths)
├── code/
│   ├── models/            # model definition, dataset, training, splits
│   │   ├── model.py / attention_resunet.py / attention_modules.py
│   │   ├── train.py       # training entry point
│   │   ├── dataset.py / splits.py / film_conditioning.py
│   └── scripts/           # evaluation, injection, dataset generation, analysis
├── jobs/                  # SLURM job scripts (training, eval, ablations)
├── experiments/           # per-experiment run_config.json + history.jsonl +
│   │                      #   full metric JSON (per-molecule arrays included)
│   ├── attn-resunet-paper-botk5-v2-a100/            # golden (0.395%)
│   │   ├── results/       #   test-full (density metrics + per-mol arrays),
│   │   │                  #   gen-test (PES/transfer density metrics),
│   │   │                  #   gen-inject (single-shot KS energies H2/N2/tier1-3),
│   │   │                  #   equivariance-s4, h2-pes-r0p5-2p5 (pred grids)
│   ├── attn-resunet-paper-botk5-v2-direct-a100/     # no residual
│   ├── attn-resunet-paper-botk5-v2-novalence-a100/  # no valence norm
│   ├── attn-resunet-paper-botk5-v2-lc{1k,10k,50k}-a100/  # learning curve
│   ├── noatt-resunet-paper-botk5-v2-a100/           # no attention gates (0.426%)
│   └── attn-resunet-paper-hgh-a100/                 # global_stats hub (σ = 0.2840)
├── ablation-gaussian/     # Gaussian-prior control (matched-budget baseline)
├── data/
│   ├── splits/            # the fixed DeepDFT/ChargE3Net QM9 partition
│   │   └── lc-{1k,10k,50k}/   # per-size train keys for learning-curve runs
│   ├── injection/         # full 10k single-shot KS data and summaries
│   ├── pes/               # H2/Cl2 PES: target H5 + injected-energy JSON
│   ├── small-transfer/    # 20-molecule / 297-conformer injection summary
│   ├── tier1-pes/         # N2/CO/HF/F2 PES summaries
│   ├── equivariance/      # S4 rotation test metrics + figures
│   └── analysis/          # element-presence analysis (Table 1) output
├── presentation/          # conference deck and figure sources
├── environment/
│   └── environment.yml    # conda environment (pinned versions)
└── README-original-repo.md
```

---

## Headline results (10,000-molecule held-out test set)

| Quantity | Value |
|----------|-------|
| Density ε-MAE (mean / median) | **0.395% / 0.316%** |
| Voxel-wise MAE (mean) | 3.12 × 10⁻⁴ e/Å³ |
| R² | 0.99996 |
| Electron-count error | ~10⁻⁶ % (exact by construction) |
| Single-shot total-energy error (mean / median) | **12.9 / 6.9 meV** |
| Molecules within chemical accuracy (≤ 43 meV) | **95.8%** |

### Ablations (test ε-MAE)

| Change | Result | Effect |
|--------|--------|--------|
| Full model (golden) | 0.395% | — |
| No residual (predict n directly) | 0.817% | 2.07× worse |
| Gaussian-prior control | 1.434% | 3.63× worse |
| No attention gates | 0.426% | 7.85% worse |
| No valence normalization | 0.744% | ECE 3.9e-6% → 0.352% |

### Data efficiency (learning curve, test ε-MAE)

| Train size | 1k | 10k | 50k | 123k (full) |
|-----------|-----|------|------|-------------|
| ε-MAE | 2.481% | 0.841% | 0.507% | **0.395%** |

### Revision (r8)

The current manuscript adds a target-free valence-electron normalization path,
checkpoint-stability and larger-holdout checks, vacuum-masked R² variants, the
uncorrected-SAD energy benchmark, and a corrected rotational-equivariance
control. It also reports the model's non-equivariance as an explicit
limitation.

---

## Reproduction overview

1. **Environment.** `conda env create -f environment/environment.yml`. GPAW
   (25.7.0, HGH setups) is additionally needed for reference generation and
   single-shot injection (separate `gpaw` env; no GPU required).
2. **Data.** Reference pseudo-densities are generated with GPAW HGH-PBE on a
   0.2 Å real-space grid. The exact protocol is in
   `code/scripts/generate_qm9_hgh_dataset.py` (see also
   `code/scripts/compute_missing_hgh_sad.py`). The fixed QM9 train/val/test
   partition is in `data/splits/`, and the per-size training key lists for the
   learning-curve runs are in `data/splits/lc-{1k,10k,50k}/`.
3. **Training.** See `jobs/`. Entry point: `code/models/train.py`.
4. **Evaluation.** Density metrics: `code/scripts/eval_val_attn_resunet.py`
   (optional `--checkpoint` selects `best.pt` or `last.pt`). Single-shot energy
   injection: `code/scripts/eval_inject_attn_resunet.py` (optional
   `--eigensolver-max-iters`).
5. **Analysis.** `code/scripts/analyze_element_presence.py` reproduces Table 1
   (element presence) from the golden test metric JSON and writes
   `data/analysis/element_presence_metrics.json`.
6. **Figures.** `manuscript/scripts/` regenerates the manuscript figures from
   the inputs shipped under `experiments/…/results/` and `data/` (paths are
   relative to this repository).

## Artifact ↔ manuscript traceability

| Manuscript item | Artifact |
|-----------------|----------|
| Global scaling σ_glob = 0.2840 | `experiments/attn-resunet-paper-hgh-a100/global_stats.json` |
| Loss curves | `experiments/attn-resunet-paper-botk5-v2-a100/logs/history.jsonl` |
| Test density metrics (ε-MAE, MAE, R², ECE) | `experiments/attn-resunet-paper-botk5-v2-a100/results/test-full/test_density_metrics.json` (per-molecule arrays included) |
| MAE distribution | same `test_density_metrics.json` `per_molecule[].mae` |
| Element-presence table | `data/analysis/element_presence_metrics.json` |
| Injection distributions | `data/injection/shards/test_inject_shard_*_of_16_fromh5.json` → `data/injection/inject_full_arrays.json` |
| Energy percentiles, 95.8% ≤ 43 meV | `data/injection/energy_10k_v2_summary.json`, `energy_10k_joint.csv` |
| No-residual ablation | `experiments/attn-resunet-paper-botk5-v2-direct-a100/results/test-full/…` |
| No-attention ablation | `experiments/noatt-resunet-paper-botk5-v2-a100/results/test-full/…` |
| No-valence ablation | `experiments/attn-resunet-paper-botk5-v2-novalence-a100/results/test-full/…` |
| Gaussian-prior control | `ablation-gaussian/` |
| Learning curve | `experiments/attn-resunet-paper-botk5-v2-lc{1k,10k,50k}-a100/results/test-full/…` + `data/splits/lc-*` |
| Diatomic PES | `data/pes/h2-fig/`, `data/pes/cl2-fig/`, `data/pes/h2-pes-r0p5-2p5/` |
| Small-molecule transfer | `data/small-transfer/injection_summary.json` |
| S4 equivariance test | `data/equivariance/`, `experiments/…/results/equivariance-s4/` |

---

## What is intentionally excluded

- Large model checkpoints (`last.pt`, ~390 MB each) and predicted density grids
  (`test_pred_grids.h5`, ~2.4 GB each). `best.pt` checkpoints for the golden and
  no-attention runs are attached to the GitHub release.
- Reference / SAD HDF5 datasets (41 GB and 46 GB) — regenerable with
  `code/scripts/generate_qm9_hgh_dataset.py`; raw QM9 is `raw/qm9_full.h5`
  (917 MB, publicly available).
- Raw SLURM output, H2/Cl2 raw/SCF log directories, and scratch files.

---

## Contact

Achmad Jaelani (BRIN / Universitas Indonesia). Corresponding authors:
Muhammad Aziz Majidi (aziz.majidi@sci.ui.ac.id),
Yanoar Pribadi Sarwono (yano001@brin.go.id),
Rui-Qin Zhang (aprqz@cityu.edu.hk).
