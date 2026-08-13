#!/usr/bin/env bash
#SBATCH --job-name=inject-test-v2
#SBATCH --partition=short
#SBATCH --array=0-1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=23:00:00
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/inject-test-v2-%A_%a.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/inject-test-v2-%A_%a.err

# HGH injection for paper TEST set (10,000 mols), 16 shards TOTAL, ALL CONCURRENT.
# Design (verified): nodes expose 128 cores; partition MaxCPUsPerNode=64 is only
# accounting (no cgroup -> Cpus_allowed=0-127). 8 processes x 16 pinned threads
# = 128 threads = matches 128 cores/node. Node 0 -> shards 0-7, node 1 -> 8-15.
# Both array tasks run concurrently (MaxJobs=2). No waves.
# Resume: per-mol jsonl history (patched script) + skip-if-exists shard JSON.
set -u

ROOT="/home/jaelani/3d-unet-qm9-jctc"
EXP="${EXP:-attn-resunet-paper-botk5-v2-a100}"
NODE_IDX="${SLURM_ARRAY_TASK_ID:-0}"     # 0 or 1
SHARD_TOTAL=16
THREADS=16
PRED_H5="${ROOT}/models/experiments/${EXP}/results/test-full/test_pred_grids.h5"
RESULT_DIR="${ROOT}/models/experiments/${EXP}/results/test-inject"

source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${THREADS}"
export MKL_NUM_THREADS="${THREADS}"
export OPENBLAS_NUM_THREADS="${THREADS}"

cd "${ROOT}"
mkdir -p logs

if [[ ! -f "${PRED_H5}" ]]; then
  echo "ERROR: missing pred H5: ${PRED_H5}" >&2
  exit 1
fi
echo "[node ${NODE_IDX}] start $(date) | nproc=$(nproc) | pid=$$"

PIDS=()
for slot in 0 1 2 3 4 5 6 7; do
  SHARD_IDX=$(( NODE_IDX * 8 + slot ))
  OUT_JSON="${RESULT_DIR}/test_inject_shard_${SHARD_IDX}_of_${SHARD_TOTAL}_fromh5.json"
  if [[ -f "${OUT_JSON}" ]]; then
    echo "[node ${NODE_IDX}] shard ${SHARD_IDX}: output exists, skip"
    continue
  fi
  # Pin each process to 16 cores: slot k -> cores [k*16, k*16+15]
  CPU_OFFSET=$(( slot * THREADS ))
  CPU_RANGE="${CPU_OFFSET}-$(( CPU_OFFSET + THREADS - 1 ))"
  echo "[node ${NODE_IDX}] start shard ${SHARD_IDX} on CPUs ${CPU_RANGE}: $(date)"
  taskset -c "${CPU_RANGE}" python -u scripts/eval_inject_attn_resunet.py \
    --mode test \
    --from-h5 "${PRED_H5}" \
    --exp-name "${EXP}" \
    --shard-idx "${SHARD_IDX}" \
    --shard-total "${SHARD_TOTAL}" \
    --out-suffix "_fromh5" \
    --num-threads "${THREADS}" \
    > "logs/inject-shard-${SHARD_IDX}.log" 2>&1 &
  PIDS+=("$!")
done

for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    echo "[node ${NODE_IDX}] WARNING: a shard FAILED (see logs/inject-shard-*.log)"
  fi
done

echo "[node ${NODE_IDX}] ALL SHARDS DONE: $(date)"
