#!/usr/bin/env bash
#SBATCH --job-name=inject-test-v2
#SBATCH --partition=medium-small
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/inject-test-v2-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/inject-test-v2-%j.err

# HGH injection for the paper TEST set (10,000 mols) from cached density grids.
# Density source: --from-h5 (test_pred_grids.h5 from mahoni eval 27863, rsynced here).
# Runs 4 sequential shards on 1 node with skip-if-exists (resume-safe).
set -euo pipefail

ROOT="/home/jaelani/3d-unet-qm9-jctc"
EXP="attn-resunet-paper-botk5-v2-a100"
PRED_H5="${ROOT}/models/experiments/${EXP}/results/test-full/test_pred_grids.h5"

source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-64}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-64}"
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONUNBUFFERED=1

cd "${ROOT}"
mkdir -p logs

if [[ ! -f "${PRED_H5}" ]]; then
  echo "ERROR: missing pred H5: ${PRED_H5}" >&2
  exit 1
fi
echo "Pred H5: ${PRED_H5}"
ls -la "${PRED_H5}"

SHARD_TOTAL=4
for i in $(seq 0 $((SHARD_TOTAL - 1))); do
  OUT_JSON="${ROOT}/models/experiments/${EXP}/results/test-inject/test_inject_shard_${i}_of_${SHARD_TOTAL}_fromh5.json"
  if [[ -f "${OUT_JSON}" ]]; then
    echo "Shard ${i}/${SHARD_TOTAL}: output exists, skipping (${OUT_JSON})"
    continue
  fi
  echo "=== Shard ${i}/${SHARD_TOTAL}: $(date) ==="
  python -u scripts/eval_inject_attn_resunet.py \
    --mode test \
    --from-h5 "${PRED_H5}" \
    --exp-name "${EXP}" \
    --shard-idx "${i}" \
    --shard-total "${SHARD_TOTAL}" \
    --out-suffix "_fromh5" \
    --num-threads "${SLURM_CPUS_PER_TASK:-64}"
  echo "Shard ${i}/${SHARD_TOTAL} done: $(date)"
done

echo "=== Inject complete: $(date) ==="
