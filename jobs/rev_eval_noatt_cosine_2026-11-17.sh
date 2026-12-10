#!/usr/bin/env bash
#SBATCH --job-name=rev-eval-noatt-cos
#SBATCH --partition=a100-long
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --qos=a100_1gpu
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/rev-eval-noatt-cos-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/rev-eval-noatt-cos-%j.err

# Evaluate the no-attention cosine retrain (job 32458) on the 10k paper test
# split: best.pt first (with pred H5), then last.pt (metrics only).
# Intended to be submitted with: --dependency=afterok:32458
set -uo pipefail

source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export HDF5_USE_FILE_LOCKING=FALSE

cd /home/jaelani/3d-unet-qm9-jctc
mkdir -p logs

EXP="noatt-resunet-paper-botk5-v2-cosine-a100"
EXP_DIR="models/experiments/${EXP}"
BEST="${EXP_DIR}/checkpoints/best.pt"
LAST="${EXP_DIR}/checkpoints/last.pt"
RESULT_DIR="${EXP_DIR}/results/test-full"
PRED_H5="${RESULT_DIR}/test_pred_grids.h5"

for ckpt in "$BEST" "$LAST"; do
  if [[ ! -f "$ckpt" ]]; then
    echo "ERROR: missing checkpoint $ckpt" >&2
    exit 1
  fi
done

mkdir -p "$RESULT_DIR"

echo "=== Eval noatt cosine retrain: $EXP ==="
echo "Date: $(date)"
echo "Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "Checkpoints:"
ls -lh "$BEST" "$LAST"
echo

rc_best=0
rc_last=0

echo "--- best.pt: test density + pred H5 ---"
python -u scripts/eval_val_attn_resunet.py \
  --mode test \
  --exp-name "$EXP" \
  --checkpoint "$BEST" \
  --device cuda \
  --num-threads 8 \
  --on-the-fly \
  --save-pred-h5 "$PRED_H5" || rc_best=$?

echo
echo "--- last.pt: test density metrics only ---"
python -u scripts/eval_val_attn_resunet.py \
  --mode test \
  --exp-name "$EXP" \
  --checkpoint "$LAST" \
  --device cuda \
  --num-threads 8 \
  --on-the-fly \
  --out-suffix _last || rc_last=$?

echo
echo "=== Summary ==="
ls -lh "$RESULT_DIR"/test_density_metrics*.json 2>/dev/null || true
ls -lh "$PRED_H5" 2>/dev/null || true
echo "best rc=$rc_best last rc=$rc_last"

if [[ $rc_best -ne 0 || $rc_last -ne 0 ]]; then
  exit 1
fi
echo "=== Complete: $(date) ==="
