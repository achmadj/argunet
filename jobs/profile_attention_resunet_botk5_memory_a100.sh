#!/usr/bin/env bash
#SBATCH --job-name=attn-botk5-vram
#SBATCH --partition=long
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/attn-botk5-vram-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/attn-botk5-vram-%j.err

# VRAM sweep for bottleneck k=5, mid=C/4, b=64, n_bot=4 (~32.5M).
# Avoid `conda activate` (plugin crash on some compute nodes); use env bin directly.
set -uo pipefail
ENV=/home/jaelani/miniconda3/envs/3d-unet-qm9
export PATH="$ENV/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
cd /home/jaelani/3d-unet-qm9-jctc

BASE=64
NBOT=4
for batch in 16 24 32 40 48; do
  python -u scripts/profile_memory.py \
    --base-channels "$BASE" \
    --n-bottleneck-blocks "$NBOT" \
    --batch-size "$batch" \
    --shape 48 64 48 \
    --film-dim 16 \
    --res-block-type bottleneck \
    --kernel-size 5 \
    --bottleneck-ratio 4 \
    --gradient-checkpointing
done
