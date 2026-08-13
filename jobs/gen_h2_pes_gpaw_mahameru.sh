#!/usr/bin/env bash
#SBATCH --job-name=gen-h2-pes
#SBATCH --partition=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/gen-h2-pes-%j.out
#SBATCH --error=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/gen-h2-pes-%j.err

set -euo pipefail
ROOT="/mgpfs/home/jaelani/3d-unet-qm9-jctc"
OUT_DIR="${ROOT}/.tmp/h2_pes_r0p5_2p5_step0p1"
source /mgpfs/home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
cd "${ROOT}"
mkdir -p logs "${OUT_DIR}"
python -u scripts/gen_h2_pes_gpaw_dataset.py --out-dir "${OUT_DIR}"
