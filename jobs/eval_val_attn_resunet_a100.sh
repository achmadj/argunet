#!/bin/bash
#SBATCH --job-name=attn-val-eps-a100
#SBATCH --partition=long
#SBATCH --nodelist=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/attn-val-eps-a100-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/attn-val-eps-a100-%j.err

set -euo pipefail

source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export HDF5_USE_FILE_LOCKING=FALSE

cd /home/jaelani/3d-unet-qm9-jctc
mkdir -p logs

echo "=== Attention Res-U-Net val density (best.pt A100 - GPU inference) ==="
echo "Date: $(date)"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'unknown')"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-8}"
echo "Experiment: attn-resunet-100k-single-sad-a100"
echo "Checkpoint: models/experiments/attn-resunet-100k-single-sad-a100/checkpoints/best.pt"
echo "Device: cuda"
echo ""

python -u scripts/eval_val_attn_resunet.py \
  --mode val \
  --exp-name attn-resunet-100k-single-sad-a100 \
  --device cuda \
  --num-threads 8

echo ""
echo "=== Complete: $(date) ==="
