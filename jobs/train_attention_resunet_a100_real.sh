#!/usr/bin/env bash
#SBATCH --job-name=attn-resunet-100k-a100
#SBATCH --partition=long
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/attn-resunet-100k-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/attn-resunet-100k-%j.err

set -euo pipefail
source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
cd /home/jaelani/3d-unet-qm9-jctc

EXPERIMENT="attn-resunet-100k-single-sad-a100"
EXPERIMENT_DIR="models/experiments/${EXPERIMENT}"
SOURCE_STATS="/home/jaelani/jctc-escnn-qm9/models/experiments/epvn-dense-sad-100k-residual-hgh-a100/global_stats.pt"
TRAINING_H5="/home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5"
RAW_H5="/home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5"
SAD_H5="/home/jaelani/gpaw-qm9/dataset/gpaw_qm9_sad_grids_hgh_133k.h5"
KEYS="/home/jaelani/jctc-escnn-qm9/.tmp/sad_100k_balanced_indices.json"

mkdir -p "$EXPERIMENT_DIR"
if [[ ! -e "$EXPERIMENT_DIR/global_stats.pt" ]]; then
  ln -s "$SOURCE_STATS" "$EXPERIMENT_DIR/global_stats.pt"
fi

python -u models/train.py \
  --experiment-name "$EXPERIMENT" \
  --training-h5 "$TRAINING_H5" \
  --raw-h5 "$RAW_H5" \
  --sad-h5 "$SAD_H5" \
  --sad-keys-json "$KEYS" \
  --max-samples 100000 \
  --epochs 200 \
  --batch-size 8 \
  --num-workers 4 \
  --base-channels 64 \
  --n-bottleneck-blocks 8 \
  --film-dim 16 \
  --residual \
  --output-act identity \
  --norm-mode scale_only \
  --huber-loss 0.01 \
  --norm-valence \
  --grad-loss-weight 0.05 \
  --gradient-checkpointing \
  --lr 1e-3 \
  --eta-min 1e-5 \
  --warmup-epochs 5 \
  --grad-clip 1.0 \
  --train-split 0.80 \
  --seed 42

