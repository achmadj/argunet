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

# HGH injection for paper TEST set (10,000 mols) from cached density grids.
# --from-h5 (test_pred_grids.h5 from mahoni eval 27863, rsynced here).
# Design: 16 shards TOTAL (625 mol/shard), 2 nodes (--array=0-1) in PARALLEL.
#   node 0 -> shards 0-7,  node 1 -> shards 8-15
# Per node: 4 shard-processes CONCURRENTLY x 16 threads (4x16=64 CPU = node max),
#   then a 2nd wave of 4. Skip-if-exists per shard -> resume-safe.
# Expected wall: ~2 waves x ~1.75h = ~3.5-4h.
set -u

ROOT="/home/jaelani/3d-unet-qm9-jctc"
EXP="attn-resunet-paper-botk5-v2-a100"
NODE_IDX="${SLURM_ARRAY_TASK_ID:-0}"     # 0 or 1
SHARD_TOTAL=16
CONCURRENCY=4
THREADS=16
PRED_H5="${ROOT}/models/experiments/${EXP}/results/test-full/test_pred_grids.h5"

source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${THREADS}"
export MKL_NUM_THREADS="${THREADS}"

cd "${ROOT}"
mkdir -p logs

if [[ ! -f "${PRED_H5}" ]]; then
  echo "ERROR: missing pred H5: ${PRED_H5}" >&2
  exit 1
fi
echo "[node ${NODE_IDX}] start $(date) | pred: ${PRED_H5}"

# node N handles shards [N*8, N*8+7], 2 waves x 4 concurrent
for wave in 0 1; do
  PIDS=()
  for slot in 0 1 2 3; do
    SHARD_IDX=$(( NODE_IDX * 8 + wave * 4 + slot ))
    OUT_JSON="${ROOT}/models/experiments/${EXP}/results/test-inject/test_inject_shard_${SHARD_IDX}_of_${SHARD_TOTAL}_fromh5.json"
    if [[ -f "${OUT_JSON}" ]]; then
      echo "[node ${NODE_IDX}] shard ${SHARD_IDX}: output exists, skip"
      continue
    fi
    echo "[node ${NODE_IDX}] wave ${wave} start shard ${SHARD_IDX}: $(date)"
    python -u scripts/eval_inject_attn_resunet.py \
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
      echo "[node ${NODE_IDX}] WARNING: a shard in wave ${wave} FAILED (see logs/inject-shard-*.log)"
    fi
  done
  echo "[node ${NODE_IDX}] wave ${wave} done: $(date)"
done

echo "[node ${NODE_IDX}] ALL SHARDS DONE: $(date)"
