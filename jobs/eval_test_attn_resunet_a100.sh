#!/usr/bin/env bash
#SBATCH --job-name=attn-test-eps-a100
#SBATCH --partition=long
#SBATCH --nodelist=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/attn-test-eps-a100-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/attn-test-eps-a100-%j.err

# Density ε-MAE on paper test membership (~9993 mols).
# Default experiment is the paper-protocol run; override EXP if needed.
set -euo pipefail

source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export HDF5_USE_FILE_LOCKING=FALSE

cd /home/jaelani/3d-unet-qm9-jctc
mkdir -p logs

EXP="${EXP:-attn-resunet-paper-hgh-a100}"

echo "=== Attention Res-U-Net paper TEST density (best.pt) ==="
echo "Date: $(date)"
echo "Experiment: ${EXP}"
echo ""

if [[ ! -f "models/experiments/${EXP}/checkpoints/best.pt" ]]; then
  echo "ERROR: missing best.pt for ${EXP}" >&2
  exit 1
fi

python -u scripts/eval_val_attn_resunet.py \
  --mode test \
  --exp-name "$EXP" \
  --device cuda \
  --num-threads 8

echo ""
echo "=== Complete: $(date) ==="
