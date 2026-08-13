#!/usr/bin/env bash
#SBATCH --job-name=inject-test-smoke
#SBATCH --partition=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/inject-test-smoke-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/inject-test-smoke-%j.err

# Smoke test: HGH inject on 3 test mols from cached density H5.
# Validates: GPAW env on trembesi, H5 read, keys resolve, JSON output.
set -euo pipefail

ROOT="/home/jaelani/3d-unet-qm9-jctc"
EXP="attn-resunet-paper-botk5-v2-a100"
PRED_H5="${ROOT}/models/experiments/${EXP}/results/test-full/test_pred_grids.h5"

source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONUNBUFFERED=1

cd "${ROOT}"
mkdir -p logs

echo "Pred H5: ${PRED_H5}"
python -u scripts/eval_inject_attn_resunet.py \
  --mode test \
  --from-h5 "${PRED_H5}" \
  --exp-name "${EXP}" \
  --shard-idx 0 \
  --shard-total 1 \
  --max-mols 3 \
  --out-suffix "_smoke" \
  --num-threads 16

echo "=== Smoke complete: $(date) ==="
