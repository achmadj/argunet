#!/usr/bin/env bash
#SBATCH --job-name=prep-paper-splits
#SBATCH --partition=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/prep-paper-splits-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/prep-paper-splits-%j.err

set -euo pipefail
source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
cd /home/jaelani/3d-unet-qm9-jctc
mkdir -p logs .tmp

python -u scripts/prepare_paper_splits.py \
  --datasplits-json .tmp/datasplits.json \
  --out-dir .tmp
