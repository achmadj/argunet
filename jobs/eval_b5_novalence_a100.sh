#!/usr/bin/env bash
#SBATCH --job-name=b5-noval-eval-a100
#SBATCH --partition=long
#SBATCH --nodelist=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/b5-noval-eval-a100-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/b5-noval-eval-a100-%j.err

# B5 valence-normalization ablation eval: evaluate the novalence model WITHOUT
# valence norm (--no-norm-valence) so the electron-count error reflects the raw
# model output. residual stays ON (B5 = residual, no_attention=False).
set -euo pipefail

source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export HDF5_USE_FILE_LOCKING=FALSE

cd /home/jaelani/3d-unet-qm9-jctc
mkdir -p logs

EXP="attn-resunet-paper-botk5-v2-novalence-a100"
PRED_H5="models/experiments/${EXP}/results/test-full/test_pred_grids.h5"

if [[ ! -f "models/experiments/${EXP}/checkpoints/best.pt" ]]; then
  echo "ERROR: missing best.pt for ${EXP}" >&2
  exit 1
fi
mkdir -p "models/experiments/${EXP}/results/test-full"

python -u scripts/eval_val_attn_resunet.py \
  --mode test \
  --exp-name "${EXP}" \
  --device cuda \
  --num-threads 8 \
  --on-the-fly \
  --no-norm-valence \
  --save-pred-h5 "${PRED_H5}"

echo "=== Complete: $(date) ==="
