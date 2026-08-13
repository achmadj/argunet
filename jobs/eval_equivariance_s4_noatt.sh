#!/usr/bin/env bash
#SBATCH --job-name=eq-s4-noatt
#SBATCH --partition=short
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/eq-s4-noatt-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/eq-s4-noatt-%j.err

set -euo pipefail
ENV=/home/jaelani/miniconda3/envs/3d-unet-qm9
export PATH="$ENV/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
cd /home/jaelani/3d-unet-qm9-jctc

echo "=== S4 Equivariance Test: noatt-resunet-paper-botk5-v2-a100 (2-epoch) ==="
echo "Date: $(date)"
echo "Node: $(hostname)"

python -u scripts/eval_equivariance_s4.py \
  --exp-name noatt-resunet-paper-botk5-v2-a100 \
  --mol-key dsgdb9nsd_000001 \
  --device cuda

echo "=== Done: $(date) ==="
