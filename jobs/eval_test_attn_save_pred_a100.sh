#!/usr/bin/env bash
#SBATCH --job-name=attn-test-pred-a100
#SBATCH --partition=long
#SBATCH --nodelist=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/attn-test-pred-a100-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/attn-test-pred-a100-%j.err

# Paper test density eval + save n_pred grids for later HGH injection.
# Single pass: produces test_density_metrics.json AND test_pred_grids.h5.
set -euo pipefail

source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export HDF5_USE_FILE_LOCKING=FALSE

cd /home/jaelani/3d-unet-qm9-jctc
mkdir -p logs

EXP="${EXP:-attn-resunet-paper-botk5-b64n4-a100}"
PRED_H5="models/experiments/${EXP}/results/test-full/test_pred_grids.h5"
OUT_JSON="models/experiments/${EXP}/results/test-full/test_density_metrics.json"

if [[ ! -f "models/experiments/${EXP}/checkpoints/best.pt" ]]; then
  echo "ERROR: missing best.pt for ${EXP}" >&2
  exit 1
fi

mkdir -p "models/experiments/${EXP}/results/test-full"

python -u scripts/eval_val_attn_resunet.py \
  --mode test \
  --exp-name "$EXP" \
  --device cuda \
  --num-threads 8 \
  --on-the-fly \
  --save-pred-h5 "$PRED_H5"

echo "Pred H5: $PRED_H5"
if [[ -f "$OUT_JSON" ]]; then
  echo "Metrics: $OUT_JSON"
fi
echo "=== Complete: $(date) ==="
