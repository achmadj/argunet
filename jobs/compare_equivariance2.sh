#!/bin/bash
#SBATCH --job-name=cmp-eq2
#SBATCH --partition=short
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/cmp-eq2-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/cmp-eq2-%j.err

ENV=/home/jaelani/miniconda3/envs/3d-unet-qm9
export PATH="$ENV/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
cd /home/jaelani/3d-unet-qm9-jctc
python -u compare_equivariance2.py
echo "=== Done: $(date) ==="
