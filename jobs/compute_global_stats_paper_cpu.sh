#!/usr/bin/env bash
#SBATCH --job-name=paper-global-stats
#SBATCH --partition=medium-small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/paper-global-stats-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/paper-global-stats-%j.err

# CPU-only: per-channel SAD mean/std on paper TRAIN keys (~123769).
# No GPU required. Safe to run on mahameru short/medium-small nodes.
set -euo pipefail

ROOT="/home/jaelani/3d-unet-qm9-jctc"
source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONUNBUFFERED=1

cd "${ROOT}"
mkdir -p logs models/experiments/attn-resunet-paper-hgh-a100

EXPERIMENT="attn-resunet-paper-hgh-a100"
TRAINING_H5="/home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5"
RAW_H5="/home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5"
SAD_H5="/home/jaelani/gpaw-qm9/dataset/gpaw_qm9_sad_grids_hgh_133k.h5"
TRAIN_KEYS="${ROOT}/.tmp/paper_qm9_train_keys.json"

echo "=== Paper global stats (CPU) ==="
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "Job: ${SLURM_JOB_ID:-manual}"
echo "Experiment: ${EXPERIMENT}"
echo "Train keys: ${TRAIN_KEYS}"
echo ""

for path in "${TRAINING_H5}" "${RAW_H5}" "${SAD_H5}" "${TRAIN_KEYS}"; do
  if [[ ! -f "${path}" ]]; then
    echo "ERROR: missing ${path}" >&2
    exit 1
  fi
done

# Ensure key lists exist (no-op if already prepared)
if [[ ! -f "${ROOT}/.tmp/paper_qm9_val_keys.json" ]]; then
  python -u scripts/prepare_paper_splits.py \
    --datasplits-json .tmp/datasplits.json \
    --training-h5 "${TRAINING_H5}" \
    --raw-h5 "${RAW_H5}" \
    --sad-h5 "${SAD_H5}" \
    --out-dir .tmp
fi

python -u scripts/compute_global_stats.py \
  --experiment-name "${EXPERIMENT}" \
  --training-h5 "${TRAINING_H5}" \
  --raw-h5 "${RAW_H5}" \
  --sad-h5 "${SAD_H5}" \
  --train-keys-json "${TRAIN_KEYS}"

echo ""
ls -lah "models/experiments/${EXPERIMENT}/global_stats.pt" \
        "models/experiments/${EXPERIMENT}/global_stats.json"
echo "=== Complete: $(date) ==="
