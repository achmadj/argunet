#!/usr/bin/env bash
#SBATCH --job-name=rev-equiv-fix
#SBATCH --partition=a1-short
#SBATCH --gres=gpu:v100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --qos=a1_1gpu
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/rev-equiv-fix-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/rev-equiv-fix-%j.err

set -euo pipefail
ENV=/home/jaelani/miniconda3/envs/3d-unet-qm9
export PATH="$ENV/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
export HDF5_USE_FILE_LOCKING=FALSE
cd /home/jaelani/3d-unet-qm9-jctc

python -u scripts/rev_equiv_centerfix.py \
  --exp-name attn-resunet-paper-botk5-v2-a100 \
  --device cuda
