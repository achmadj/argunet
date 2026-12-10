#!/usr/bin/env bash
#SBATCH --job-name=ks20-resume-short
#SBATCH --partition=short
#SBATCH --array=0-1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=23:00:00
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/ks20-resume-short-%A_%a.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/ks20-resume-short-%A_%a.err

# KS20 resume on short: same _ks20w outputs; per-mol jsonl resume auto-skips
# the 134 already done on interactive (545031 TIMEOUT @1:50, jsonl intact).
set -u

ROOT="/home/jaelani/3d-unet-qm9-jctc"
ROTDIR="models/experiments/ks20c_rot"
NODE_IDX="${SLURM_ARRAY_TASK_ID:-0}"
THREADS=32

source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS="${THREADS}"
export MKL_NUM_THREADS="${THREADS}"
export OPENBLAS_NUM_THREADS="${THREADS}"
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONUNBUFFERED=1

cd "${ROOT}"
mkdir -p logs

OUT_JSON="${ROOT}/${ROTDIR}/results/gen-inject/gen_inject_shard_${NODE_IDX}_of_2_ks20w.json"
if [[ -f "${OUT_JSON}" ]]; then
  echo "[node ${NODE_IDX}] output exists, skip: ${OUT_JSON}"
  exit 0
fi

echo "[node ${NODE_IDX}] resume start $(date) | nproc=$(nproc)"
python -u scripts/eval_inject_attn_resunet.py \
  --mode custom \
  --training-h5 /mgpfs/home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5 \
  --raw-h5 /mgpfs/home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5 \
  --custom-keys-json "${ROTDIR}/ks20i_keys.json" \
  --from-h5 "${ROTDIR}/ks20i_flat.h5" \
  --key-map-json "${ROTDIR}/ks20i_keymap.json" \
  --exp-name ks20c_rot \
  --shard-idx "${NODE_IDX}" \
  --shard-total 2 \
  --out-suffix _ks20w \
  --num-threads "${THREADS}" \
  --eigensolver-max-iters 300

echo "[node ${NODE_IDX}] DONE: $(date)"
