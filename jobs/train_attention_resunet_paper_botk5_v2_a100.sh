#!/usr/bin/env bash
#SBATCH --job-name=attn-resunet-botk5-v2
#SBATCH --partition=long
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/attn-resunet-botk5-v2-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/attn-resunet-botk5-v2-%j.err

# Phase 1 ablation: pure L1 loss, no gradient loss, no FiLM, ReLU valence norm, no weight decay.
# Same bottleneck k=5 architecture, same paper split (123k train / 50 val / 9993 test).
set -euo pipefail
ENV=/home/jaelani/miniconda3/envs/3d-unet-qm9
export PATH="$ENV/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
cd /home/jaelani/3d-unet-qm9-jctc
mkdir -p logs

EXPERIMENT="attn-resunet-paper-botk5-v2-a100"
EXPERIMENT_DIR="models/experiments/${EXPERIMENT}"
SOURCE_STATS_EXP="models/experiments/attn-resunet-paper-hgh-a100"
TRAINING_H5="/home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5"
RAW_H5="/home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5"
SAD_H5="/home/jaelani/gpaw-qm9/dataset/gpaw_qm9_sad_grids_hgh_133k.h5"
TRAIN_KEYS=".tmp/paper_qm9_train_keys.json"
VAL_KEYS=".tmp/paper_qm9_val_keys.json"
TEST_KEYS=".tmp/paper_qm9_test_keys.json"

if [[ ! -f "$TRAIN_KEYS" || ! -f "$VAL_KEYS" || ! -f "$TEST_KEYS" ]]; then
  echo "Paper key lists missing; running prepare_paper_splits.py ..."
  python -u scripts/prepare_paper_splits.py \
    --datasplits-json .tmp/datasplits.json \
    --training-h5 "$TRAINING_H5" \
    --raw-h5 "$RAW_H5" \
    --sad-h5 "$SAD_H5" \
    --out-dir .tmp
fi

mkdir -p "$EXPERIMENT_DIR"

# Reuse paper global_stats (same train membership).
if [[ -f "$EXPERIMENT_DIR/global_stats.pt" ]]; then
  echo "Reusing existing global_stats.pt"
elif [[ -f "$SOURCE_STATS_EXP/global_stats.pt" ]]; then
  echo "Linking global_stats.pt from $SOURCE_STATS_EXP"
  ln -s "$(realpath "$SOURCE_STATS_EXP/global_stats.pt")" "$EXPERIMENT_DIR/global_stats.pt"
  if [[ -f "$SOURCE_STATS_EXP/global_stats.json" && ! -e "$EXPERIMENT_DIR/global_stats.json" ]]; then
    ln -s "$(realpath "$SOURCE_STATS_EXP/global_stats.json")" "$EXPERIMENT_DIR/global_stats.json" || true
  fi
else
  python -u scripts/compute_global_stats.py \
    --experiment-name "$EXPERIMENT" \
    --training-h5 "$TRAINING_H5" \
    --raw-h5 "$RAW_H5" \
    --sad-h5 "$SAD_H5" \
    --train-keys-json "$TRAIN_KEYS"
fi

python -u models/train.py \
  --experiment-name "$EXPERIMENT" \
  --training-h5 "$TRAINING_H5" \
  --raw-h5 "$RAW_H5" \
  --sad-h5 "$SAD_H5" \
  --train-keys-json "$TRAIN_KEYS" \
  --val-keys-json "$VAL_KEYS" \
  --test-keys-json "$TEST_KEYS" \
  --max-samples 0 \
  --epochs 50 \
  --batch-size 8 \
  --num-workers 4 \
  --base-channels 64 \
  --n-bottleneck-blocks 4 \
  --res-block-type bottleneck \
  --kernel-size 5 \
  --bottleneck-ratio 4 \
  --film-dim 0 \
  --residual \
  --output-act identity \
  --norm-mode scale_only \
  --loss l1 \
  --grad-loss-weight 0.0 \
  --norm-valence \
  --valence-act relu \
  --weight-decay 0.0 \
  --lr 1e-3 \
  --eta-min 1e-5 \
  --warmup-epochs 5 \
  --grad-clip 1.0 \
  --seed 42
