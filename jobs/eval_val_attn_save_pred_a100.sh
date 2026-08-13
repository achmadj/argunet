#!/bin/bash
#SBATCH --job-name=attn-val-pred-h5
#SBATCH --partition=long
#SBATCH --nodelist=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/attn-val-pred-h5-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/attn-val-pred-h5-%j.err
#
# Density eval on-the-fly + save n_pred grids for later inject.

set -euo pipefail

source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export HDF5_USE_FILE_LOCKING=FALSE

cd /home/jaelani/3d-unet-qm9-jctc
mkdir -p logs

EXP="attn-resunet-100k-single-sad-a100"
PRED_H5="models/experiments/${EXP}/results/val-full/val_pred_grids.h5"
OUT_JSON="models/experiments/${EXP}/results/val-full/val_density_metrics_predgrids.json"

echo "=== Attention Res-U-Net val density + save pred H5 ==="
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo unknown)"
echo "Experiment: ${EXP}"
echo "save-pred-h5: ${PRED_H5}"
echo ""

if [[ ! -f "models/experiments/${EXP}/checkpoints/best.pt" ]]; then
  echo "ERROR: missing best.pt" >&2
  exit 1
fi

mkdir -p "models/experiments/${EXP}/results/val-full"

python -u scripts/eval_val_attn_resunet.py \
  --mode val \
  --on-the-fly \
  --exp-name "${EXP}" \
  --training-h5 /home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5 \
  --raw-h5 /home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5 \
  --sad-h5 /home/jaelani/gpaw-qm9/dataset/gpaw_qm9_sad_grids_hgh_133k.h5 \
  --keys-json /home/jaelani/jctc-escnn-qm9/.tmp/sad_100k_balanced_indices.json \
  --train-split 0.80 \
  --val-split 0.20 \
  --seed 42 \
  --device cuda \
  --num-threads 8 \
  --save-pred-h5 "${PRED_H5}" \
  --out-suffix _predgrids

# Force metrics JSON name consistency (script uses out-suffix)
if [[ -f "models/experiments/${EXP}/results/val-full/val_density_metrics_predgrids.json" ]]; then
  echo "Metrics JSON ready."
fi

ls -lh "${PRED_H5}" || true
echo ""
echo "=== Complete: $(date) ==="
