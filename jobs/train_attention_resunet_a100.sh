#!/usr/bin/env bash
#SBATCH --job-name=attn-resunet-smoke-a100
#SBATCH --partition=long
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/attn-resunet-smoke-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/attn-resunet-smoke-%j.err

set -euo pipefail
source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
cd /home/jaelani/3d-unet-qm9-jctc

EXPERIMENT="attn-resunet-a100-smoke-${SLURM_JOB_ID}"
TRAINING_H5="/home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5"
RAW_H5="/home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5"
SAD_H5="/home/jaelani/gpaw-qm9/dataset/gpaw_qm9_sad_grids_hgh_133k.h5"
KEYS=".tmp/sad_100k_balanced_indices.json"

python scripts/compute_global_stats.py \
  --experiment-name "$EXPERIMENT" --training-h5 "$TRAINING_H5" --raw-h5 "$RAW_H5" \
  --sad-h5 "$SAD_H5" --sad-keys-json "$KEYS" --max-samples 96 --multi-channel-sad
python models/train.py \
  --experiment-name "$EXPERIMENT" --training-h5 "$TRAINING_H5" --raw-h5 "$RAW_H5" \
  --sad-h5 "$SAD_H5" --sad-keys-json "$KEYS" --max-samples 96 --epochs 3 \
  --batch-size 2 --num-workers 4 --base-channels 16 --n-bottleneck-blocks 2 --film-dim 16 \
  --multi-channel-sad --residual --output-act identity --norm-mode scale_only \
  --huber-loss 0.01 --norm-valence --grad-loss-weight 0.05 --gradient-checkpointing \
  --lr 1e-3 --warmup-epochs 3 --train-split 0.8 --seed 42 --no-resume
