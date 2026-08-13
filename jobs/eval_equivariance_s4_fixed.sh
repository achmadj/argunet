#!/usr/bin/env bash
#SBATCH --job-name=eq-s4-fixed
#SBATCH --partition=short
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/eq-s4-fixed-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/eq-s4-fixed-%j.err

set -euo pipefail
ENV=/home/jaelani/miniconda3/envs/3d-unet-qm9
export PATH="$ENV/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
cd /home/jaelani/3d-unet-qm9-jctc

echo "=== S4 Equivariance (np.rot90 fixed): WITH attention (50 ep) ==="
python -u scripts/eval_equivariance_s4.py \
  --exp-name attn-resunet-paper-botk5-v2-a100 \
  --mol-key dsgdb9nsd_000001 \
  --device cuda

echo ""
echo "=== S4 Equivariance (np.rot90 fixed): WITHOUT attention (2 ep) ==="
python -u scripts/eval_equivariance_s4.py \
  --exp-name noatt-resunet-paper-botk5-v2-a100 \
  --mol-key dsgdb9nsd_000001 \
  --device cuda

echo "=== Done: $(date) ==="
