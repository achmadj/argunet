#!/usr/bin/env bash
#SBATCH --job-name=attn-botk5-bs64c1
#SBATCH --partition=long
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/attn-botk5-bs64c1-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/attn-botk5-bs64c1-%j.err

# Paper training uses single-channel SAD (in_channels=1), not 6.
set -uo pipefail
ENV=/home/jaelani/miniconda3/envs/3d-unet-qm9
export PATH="$ENV/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
cd /home/jaelani/3d-unet-qm9-jctc

for batch in 48 56 64 72; do
  for shape in "48 64 48" "64 64 64"; do
    echo "=== bs=$batch shape=$shape in_channels=1 ==="
    python -u scripts/profile_memory.py \
      --base-channels 64 \
      --n-bottleneck-blocks 4 \
      --batch-size "$batch" \
      --shape $shape \
      --in-channels 1 \
      --film-dim 16 \
      --res-block-type bottleneck \
      --kernel-size 5 \
      --bottleneck-ratio 4 \
      --gradient-checkpointing
  done
done
