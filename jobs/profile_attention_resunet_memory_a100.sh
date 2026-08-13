#!/usr/bin/env bash
#SBATCH --job-name=attn-resunet-vram-a100
#SBATCH --partition=long
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/attn-resunet-vram-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/attn-resunet-vram-%j.err

set -uo pipefail
source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
cd /home/jaelani/3d-unet-qm9-jctc

for config in "16 2 2" "32 4 4" "64 8 4" "64 8 8"; do
  read -r base blocks batch <<< "$config"
  python scripts/profile_memory.py --base-channels "$base" --n-bottleneck-blocks "$blocks" \
    --batch-size "$batch" --shape 48 64 48 --film-dim 16 --gradient-checkpointing
done

