# ARG-Unet — Code, Models, and Results Package

Supporting code and data for the manuscript:

> **Deep Learning Prediction of Molecular Electron Density**
> (target journal: *Journal of Chemical Theory and Computation*)

ARG-Unet predicts pseudo-electron density fields **n(r)** directly from atomic
coordinates, bypassing the iterative self-consistent field (SCF) cycle of DFT.
It takes a Superposition of Atomic Densities (SAD) as a physically motivated
input prior, learns only the residual correction, and enforces exact valence
electron-count conservation by construction. The predicted density can be
injected single-shot into a GPAW Kohn–Sham solver to recover total energy,
HOMO, LUMO, and gap without an SCF cycle.

---

## Package layout

```
argunet/
├── manuscript/            # The paper (appmains-r7.tex / .pdf / appref-r7.bib),
│   ├── figures/           #   all manuscript figures (PDF + PNG)
│   └── scripts/           #   figure-generation scripts (self-contained paths)
├── code/
│   ├── models/            # model definition, dataset, training, splits
│   │   ├── model.py / attention_resunet.py / attention_modules.py
│   │   ├── train.py       # training entry point
│   │   ├── dataset.py / splits.py / film_conditioning.py
│   └── scripts/           # evaluation, injection, dataset generation, analysis
├── jobs/                  # SLURM job scripts (training, eval, ablations B1/B3/B5)
├── experiments/           # per-experiment run_config.json + history.jsonl +
│   │                      #   full metric JSON (per-molecule arrays included)
│   ├── attn-resunet-paper-botk5-v2-a100/            # golden (full data, 0.395%)
│   │   ├── checkpoints/best.pt                       #   checkpoint (provided)
│   │   └── results/       #   test-full (density metrics + per-mol arrays),
│   │                      #   gen-test (PES/transfer density metrics),
│   │                      #   gen-inject (single-shot KS energies H2/N2/tier1-3),
│   │                      #   equivariance-s4, h2-pes-r0p5-2p5 (pred grids)
│   ├── attn-resunet-paper-botk5-v2-direct-a100/     # B3: no residual
│   ├── attn-resunet-paper-botk5-v2-novalence-a100/  # B5: no valence norm
│   ├── attn-resunet-paper-botk5-v2-lc1k-a100/       # B1 learning curve (1k)
│   ├── attn-resunet-paper-botk5-v2-lc10k-a100/      # B1 learning curve (10k)
│   ├── attn-resunet-paper-botk5-v2-lc50k-a100/      # B1 learning curve (50k)
│   ├── noatt-resunet-paper-botk5-v2-a100/           # B4: no attention gates (0.426%)
│   │   ├── checkpoints/best.pt                       #   checkpoint (provided)
│   │   └── results/       #   test-full metrics + equivariance-s4,
│   └── attn-resunet-paper-hgh-a100/                 # global_stats hub (σ = 0.2840)
├── data/
│   ├── splits/            # the fixed DeepDFT/ChargE3Net QM9 partition
│   │   │                  #   (train/val/test key lists + datasplits.json)
│   │   └── lc-{1k,10k,50k}/   # per-size train keys for learning-curve runs
│   ├── injection/         # full 10k single-shot KS data: 16 shard JSONs,
│   │   │                  #   inject_full_arrays.json, inject_partial_arrays.json,
│   │   │                  #   energy_10k_v2_summary.json, energy_10k_joint.csv
│   ├── pes/               # H2/Cl2 PES: target H5 + injected-energy JSON
│   │   └── h2-pes-r0p5-2p5/ h2-chain/ cl2-fig/ h2-fig/
│   ├── small-transfer/    # 20-molecule / 297-conformer injection summary
│   ├── tier1-pes/         # N2/CO/HF/F2 PES summaries + repaired figure
│   ├── equivariance/      # S4 rotation test metrics + figures (golden & noatt)
│   └── analysis/          # element-presence analysis (Table 1) output
└── environment/
    └── environment.yml    # conda environment (pinned versions)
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
| B3: no residual (predict n directly) | 0.817% | 2.07× worse |
| B4: no attention gates | 0.426% | 7.3% worse |
| B5: no valence normalization | 0.744% | ECE 3.9e-6% → 0.352% (~10⁵×) |

### Data efficiency (B1 learning curve, test ε-MAE)
| Train size | 1k | 10k | 50k | 123k (full) |
|-----------|-----|------|------|-------------|
| ε-MAE | 2.481% | 0.841% | 0.507% | **0.395%** |

---

## Reproduction overview

1. **Environment.** `conda env create -f environment/environment.yml`. GPAW
   (25.7.0, HGH setups) is additionally needed for reference generation and
   single-shot injection (separate `gpaw` env; no GPU required).
2. **Data.** Reference pseudo-densities are generated with GPAW HGH-PBE on a
   0.2 Å real-space grid. The exact protocol is provided in
   `code/scripts/generate_qm9_hgh_dataset.py` (see also
   `code/scripts/compute_missing_hgh_sad.py`, which uses the same recipes).
   The fixed QM9 train/val/test partition is provided in `data/splits/`, and
   the per-size training key lists for the learning-curve runs (B1) are in
   `data/splits/lc-{1k,10k,50k}/`.
3. **Training.** See `jobs/` (e.g. the golden run and ablations B1/B3/B5).
   Entry point: `code/models/train.py`.
4. **Evaluation.** Density metrics: `code/scripts/eval_val_attn_resunet.py`.
   Single-shot energy injection: `code/scripts/eval_inject_attn_resunet.py`.
5. **Analysis.** `code/scripts/analyze_element_presence.py` reproduces
   manuscript Table 1 (element presence) from the golden test metric JSON and
   writes `data/analysis/element_presence_metrics.json`.
6. **Figures.** `manuscript/scripts/` regenerates all manuscript figures from
   the inputs shipped under `experiments/…/results/` and `data/` (paths in the
   plot scripts are relative to this repository; no absolute machine paths).

## Artifact ↔ manuscript traceability

| Manuscript item | SI artifact |
|-----------------|-------------|
| Eq. 8, σ_glob = 0.2840 | `experiments/attn-resunet-paper-hgh-a100/global_stats.json` |
| Loss curves (Fig. 1) | `experiments/attn-resunet-paper-botk5-v2-a100/logs/history.jsonl` |
| Test density metrics (ε-MAE 0.395%, MAE, R², ECE) | `experiments/attn-resunet-paper-botk5-v2-a100/results/test-full/test_density_metrics.json` (per-molecule arrays included) |
| MAE distribution (Fig. 2) | same `test_density_metrics.json` `per_molecule[].mae` |
| Table 1 (element presence) | `data/analysis/element_presence_metrics.json` (script: `code/scripts/analyze_element_presence.py`) |
| Table 2 / Fig. 4 (injection) | `data/injection/shards/test_inject_shard_*_of_16_fromh5.json` → `data/injection/inject_full_arrays.json` (builder: `manuscript/scripts/build_inject_arrays.py`) |
| Energy percentiles, 95.8% ≤43 meV | `data/injection/energy_10k_v2_summary.json`, `energy_10k_joint.csv` |
| Ablation B3 (no residual) | `experiments/attn-resunet-paper-botk5-v2-direct-a100/results/test-full/…` |
| Ablation B4 (no attention) | `experiments/noatt-resunet-paper-botk5-v2-a100/results/test-full/…` (+ `logs/run_config.json` `no_attention:true`) |
| Ablation B5 (no valence norm) | `experiments/attn-resunet-paper-botk5-v2-novalence-a100/results/test-full/…` |
| Learning curve B1 (1k/10k/50k) | `experiments/attn-resunet-paper-botk5-v2-lc{1k,10k,50k}-a100/results/test-full/…` + `data/splits/lc-*` |
| Diatomic PES (Fig. 5: H₂, Cl₂) | `data/pes/h2-fig/`, `data/pes/cl2-fig/`, `data/pes/h2-pes-r0p5-2p5/` (figure: `manuscript/scripts/plot_pes_figure.py`) |
| Small-molecule transfer (20 mol / 297 conf.) | `data/small-transfer/injection_summary.json` |
| S4 equivariance test | `data/equivariance/golden/` (+ `noatt/`), also `experiments/…/results/equivariance-s4/` |

---

## What is intentionally excluded

This package is a clean, self-contained snapshot for review and reproduction.
The following large or non-essential artifacts are **not** included:

- Large model checkpoints (`last.pt`, ~390 MB each) and predicted density grids
  (`test_pred_grids.h5`, ~2.4 GB each). `best.pt` checkpoints for the golden
  run and the no-attention (B4) run **are** shipped.
- Reference / SAD HDF5 datasets (`gpaw_pseudo_hgh_pbe_full.h5` 41 GB,
  `gpaw_qm9_sad_grids_hgh_133k.h5` 46 GB) — regenerable with
  `code/scripts/generate_qm9_hgh_dataset.py`; the raw QM9 input is
  `raw/qm9_full.h5` (917 MB, publicly download-able).
- Raw training/evaluation SLURM output files.
- H2/Cl2 raw+SCF log directories (only the reduced target/injection inputs and
  summaries that drive figures/metrics are shipped).
- Session/daily logs and intermediate scratch files.

Full checkpoints and density grids are available on request / via the project
archive (BRIN Mahameru / Mahoni, `~jaelani`).

---

## Contact

Achmad Jaelani (BRIN / Universitas Indonesia). Corresponding authors:
Yanoar Pribadi Sarwono (yano001@brin.go.id), Rui-Qin Zhang (aprqz@cityu.edu.hk).
