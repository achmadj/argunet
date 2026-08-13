#!/usr/bin/env bash
#SBATCH --job-name=rerun-splits-stats
#SBATCH --partition=medium-small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/rerun-splits-stats-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/rerun-splits-stats-%j.err

# Re-run paper splits after 73 missing molecules were added (2026-07-31),
# then recompute global stats on the complete train membership (123835).
# Writes global_stats to attn-resunet-paper-hgh-a100 (v2 symlinks to it).
set -euo pipefail

ROOT="/home/jaelani/3d-unet-qm9-jctc"
TRAINING_H5="/home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5"
RAW_H5="/home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5"
SAD_H5="/home/jaelani/gpaw-qm9/dataset/gpaw_qm9_sad_grids_hgh_133k.h5"

source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONUNBUFFERED=1

cd "${ROOT}"
mkdir -p logs .tmp

echo "=== Re-run paper splits + global stats (CPU) ==="
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "Job: ${SLURM_JOB_ID:-manual}"
echo ""

for path in "${TRAINING_H5}" "${RAW_H5}" "${SAD_H5}"; do
  if [[ ! -f "${path}" ]]; then
    echo "ERROR: missing ${path}" >&2
    exit 1
  fi
done

echo "--- Step 1: prepare_paper_splits.py ---"
python -u scripts/prepare_paper_splits.py \
  --datasplits-json .tmp/datasplits.json \
  --training-h5 "${TRAINING_H5}" \
  --raw-h5 "${RAW_H5}" \
  --sad-h5 "${SAD_H5}" \
  --out-dir .tmp

echo ""
echo "--- Step 2: compute_global_stats.py (train keys only) ---"
python -u scripts/compute_global_stats.py \
  --experiment-name attn-resunet-paper-hgh-a100 \
  --training-h5 "${TRAINING_H5}" \
  --raw-h5 "${RAW_H5}" \
  --sad-h5 "${SAD_H5}" \
  --train-keys-json "${ROOT}/.tmp/paper_qm9_train_keys.json"

echo ""
ls -lah "models/experiments/attn-resunet-paper-hgh-a100/global_stats.pt" \
        "models/experiments/attn-resunet-paper-hgh-a100/global_stats.json" \
        ".tmp/paper_qm9_split_coverage.json"
echo "=== Complete: $(date) ==="
