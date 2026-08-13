# 3D Attention Res-U-Net for QM9 density prediction

This project implements the novelty plan in
`plan-novelty-manuscript-3d-unet-qm9-jctc.md`: a residual 3D U-Net with
attention-gated skips, a deep residual bottleneck, FiLM conditioning from
molecular composition, a gradient-density regularizer, and a six-channel SAD
input.

The production data set does not yet contain the planned 6-channel SAD HDF5.
For development, `--multi-channel-sad` uses the physical total-SAD grid plus
five element-resolved Gaussian proxy channels constructed from QM9 coordinates.
When a HDF5 group contains `sad_H`, `sad_C`, `sad_N`, `sad_O`, and `sad_F`,
those precomputed channels are used instead.

## Train / val / test protocols

Two membership protocols are supported. **Default is legacy** (backward
compatible with existing 100k jobs).

| Protocol | How to enable | Train | Val | Test |
|----------|---------------|------:|----:|-----:|
| **Legacy** (default) | `--sad-keys-json` + `--train-split` | ~80% of pool | ~20% of pool | none |
| **Paper** (DeepDFT / ChargE3Net) | `--datasplits-json` or `--train/val/test-keys-json` | ~123769 | 50 | ~9993 |

Paper sizes after filtering to local GPAW HGH∩SAD (missing IDs dropped). Official
lists are 123835 / 50 / 10000. Index mapping: `dsgdb9nsd_{i+1:06d}`.

**Important:** literature uses **10 000 as the held-out TEST set**. Local legacy
jobs often use 10k/50k/100k as a **training pool** — opposite role.

GPAW HGH densities are **not** VASP (DeepDFT/ChargE3Net) labels. Matching
molecule IDs enables a protocol-aligned comparison, not apple-to-apple ε-MAE.

### Prepare paper key lists (once)

```bash
python scripts/prepare_paper_splits.py \
  --datasplits-json .tmp/datasplits.json \
  --out-dir .tmp
# writes paper_qm9_{train,val,test}_keys.json + coverage report
```

### Legacy smoke train

```bash
sbatch jobs/train_attention_resunet_a100.sh
```

### Legacy 100k production train (unchanged)

```bash
sbatch jobs/train_attention_resunet_a100_real.sh
```

### Paper-protocol train (new experiment name)

```bash
sbatch jobs/train_attention_resunet_paper_a100.sh
```

Training always writes:

- `models/experiments/<name>/logs/split_train_keys.json`
- `.../split_val_keys.json`
- `.../split_test_keys.json` (empty list for legacy)
- `.../split_meta.json`

Eval prefers these manifests so val/test membership matches training.

### Eval

```bash
# Legacy / paper val (manifest if present, else stratified fallback)
sbatch jobs/eval_val_attn_resunet_a100.sh

# Paper test (~9993 mols) on paper experiment
sbatch jobs/eval_test_attn_resunet_a100.sh
# EXP=attn-resunet-100k-single-sad-a100 sbatch ...  # optional override
```

Density metrics land under `results/val-full/`, `results/test-full/`, or
`results/gen-test/` depending on mode.


> **Note (historical):** this file documents the *initial* development pipeline
> (six-channel SAD, FiLM, gradient loss, 160M-parameter dense config). The
> manuscript and the SI package describe the **final** configuration used for
> all reported results — see `experiments/*/logs/run_config.json` (golden:
> single-channel SAD, `film_dim=0`, `loss=l1`, 32.47M params) and README.md.
