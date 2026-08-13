#!/usr/bin/env bash
#SBATCH --job-name=b1-lc-eval-a100
#SBATCH --partition=long
#SBATCH --nodelist=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/b1-lc-eval-a100-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/b1-lc-eval-a100-%j.err

# B1 learning-curve eval: test density metrics for lc1k, lc10k, lc50k in ONE allocation.
# Single job => no MaxSubmit=2 juggling. No -e so one failed eval does not skip the rest.
set -uo pipefail

source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export HDF5_USE_FILE_LOCKING=FALSE

cd /home/jaelani/3d-unet-qm9-jctc
mkdir -p logs

for SIZE in lc1k lc10k lc50k; do
  EXP="attn-resunet-paper-botk5-v2-${SIZE}-a100"
  PRED_H5="models/experiments/${EXP}/results/test-full/test_pred_grids.h5"
  echo "===== EVAL ${EXP} ====="
  if [[ ! -f "models/experiments/${EXP}/checkpoints/best.pt" ]]; then
    echo "ERROR: missing best.pt for ${EXP}" >&2
    continue
  fi
  mkdir -p "models/experiments/${EXP}/results/test-full"
  python -u scripts/eval_val_attn_resunet.py \
    --mode test \
    --exp-name "${EXP}" \
    --device cuda \
    --num-threads 8 \
    --on-the-fly \
    --save-pred-h5 "${PRED_H5}"
  echo "===== DONE ${EXP} ====="
done

echo "=== All B1 lc evals complete: $(date) ==="
