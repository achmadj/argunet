#!/usr/bin/env bash
#SBATCH --job-name=inject-smoke-v2
#SBATCH --partition=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/inject-smoke-v2-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/inject-smoke-v2-%j.err

# Smoke: 3 mols, patched script (jsonl resume), thread-pinning env.
# Validate: OPENBLAS/OMP/MKL pinned -> per-process thread count == 16.
set -u

ROOT="/home/jaelani/3d-unet-qm9-jctc"
EXP="attn-resunet-paper-botk5-v2-a100"
PRED_H5="${ROOT}/models/experiments/${EXP}/results/test-full/test_pred_grids.h5"

source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export OMP_PROC_BIND=TRUE
export OMP_PLACES=cores

cd "${ROOT}"
mkdir -p logs
echo "nproc: $(nproc)  pid: $$"
python -u scripts/eval_inject_attn_resunet.py \
  --mode test \
  --from-h5 "${PRED_H5}" \
  --exp-name "${EXP}" \
  --shard-idx 0 \
  --shard-total 1 \
  --max-mols 3 \
  --out-suffix "_smoke2" \
  --num-threads 16

echo "=== Smoke2 complete: $(date) ==="
