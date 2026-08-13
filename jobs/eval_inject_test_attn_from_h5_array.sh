#!/usr/bin/env bash
#SBATCH --job-name=inject-test-v2
#SBATCH --partition=short
#SBATCH --array=0-3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=23:00:00
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/inject-test-v2-%A_%a.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/inject-test-v2-%A_%a.err

# HGH injection for the paper TEST set (10,000 mols) from cached density grids.
# Density source: --from-h5 (test_pred_grids.h5 from mahoni eval 27863, rsynced here).
# Array of 4 shards (--array=0-3): each task = 1 node x 64 CPU, 2 run concurrently
# (student MaxJobs=2). Skip-if-exists -> resume-safe.
set -euo pipefail

ROOT="/home/jaelani/3d-unet-qm9-jctc"
EXP="attn-resunet-paper-botk5-v2-a100"
SHARD_IDX="${SLURM_ARRAY_TASK_ID}"
SHARD_TOTAL=4
PRED_H5="${ROOT}/models/experiments/${EXP}/results/test-full/test_pred_grids.h5"
OUT_JSON="${ROOT}/models/experiments/${EXP}/results/test-inject/test_inject_shard_${SHARD_IDX}_of_${SHARD_TOTAL}_fromh5.json"

source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-64}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-64}"
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONUNBUFFERED=1

cd "${ROOT}"
mkdir -p logs

if [[ -f "${OUT_JSON}" ]]; then
  echo "Shard ${SHARD_IDX}/${SHARD_TOTAL}: output exists, skipping (${OUT_JSON})"
  exit 0
fi
if [[ ! -f "${PRED_H5}" ]]; then
  echo "ERROR: missing pred H5: ${PRED_H5}" >&2
  exit 1
fi

echo "Shard ${SHARD_IDX}/${SHARD_TOTAL} start: $(date)"
python -u scripts/eval_inject_attn_resunet.py \
  --mode test \
  --from-h5 "${PRED_H5}" \
  --exp-name "${EXP}" \
  --shard-idx "${SHARD_IDX}" \
  --shard-total "${SHARD_TOTAL}" \
  --out-suffix "_fromh5" \
  --num-threads "${SLURM_CPUS_PER_TASK:-64}"
echo "Shard ${SHARD_IDX}/${SHARD_TOTAL} done: $(date)"
