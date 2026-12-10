#!/bin/bash
#SBATCH --job-name=gauss-eval-a100
#SBATCH --partition=long
#SBATCH --nodelist=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/gauss-eval-a100-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/gauss-eval-a100-%j.err

# Option-B Gaussian ablation: full 10,000-paper-test density metrics, on-the-fly
# Gaussian forward, same evaluator pipeline/split/target as the SAD baseline.
set -euo pipefail
ENV=/home/jaelani/miniconda3/envs/3d-unet-qm9
export PATH="$ENV/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
export HDF5_USE_FILE_LOCKING=FALSE
cd /home/jaelani/3d-unet-qm9-jctc
mkdir -p logs .tmp

EXPERIMENT="attn-resunet-paper-botk5-gaussian-v1-a100"
TRAINING_H5="/home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5"
RAW_H5="/home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5"
SAD_H5="/home/jaelani/gpaw-qm9/dataset/gpaw_qm9_sad_grids_hgh_133k.h5"
GAUSSIAN_H5="/home/jaelani/3d-unet-qm9-jctc/ablation-gaussian/.tmp/gaussian_trainval.h5"
AB="ablation-gaussian"

python -u "$AB/scripts/eval_val_attn_resunet.py" \
  --mode test \
  --exp-name "$EXPERIMENT" \
  --training-h5 "$TRAINING_H5" \
  --raw-h5 "$RAW_H5" \
  --sad-h5 "$SAD_H5" \
  --device cuda \
  --num-threads 8 \
  --input-mode gaussian \
  --gaussian-h5 "$GAUSSIAN_H5" \
  --save-pred-h5 "$AB/models/experiments/$EXPERIMENT/results/test-full/test_pred_grids.h5"