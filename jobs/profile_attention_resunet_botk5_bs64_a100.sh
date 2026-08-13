#!/usr/bin/env bash
#SBATCH --job-name=attn-botk5-bs64
#SBATCH --partition=long
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/attn-botk5-bs64-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/attn-botk5-bs64-%j.err

set -uo pipefail
ENV=/home/jaelani/miniconda3/envs/3d-unet-qm9
export PATH="$ENV/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
cd /home/jaelani/3d-unet-qm9-jctc

for batch in 56 64; do
  python -u scripts/profile_memory.py \
    --base-channels 64 \
    --n-bottleneck-blocks 4 \
    --batch-size "$batch" \
    --shape 48 64 48 \
    --film-dim 16 \
    --res-block-type bottleneck \
    --kernel-size 5 \
    --bottleneck-ratio 4 \
    --gradient-checkpointing
done
