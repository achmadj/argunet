#!/usr/bin/env bash
#SBATCH --job-name=gen-h2-gpaw
#SBATCH --partition=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/gen-h2-gpaw-%j.out
#SBATCH --error=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/gen-h2-gpaw-%j.err

set -euo pipefail

ROOT="/mgpfs/home/jaelani/3d-unet-qm9-jctc"
OUT_DIR="${ROOT}/.tmp/h2_r1p4_gpaw"

source /mgpfs/home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

cd "${ROOT}"
mkdir -p logs "${OUT_DIR}"

echo "=== H2 GPAW HGH/PBE FD dataset generation ==="
echo "date=$(date) host=$(hostname)"
python -u scripts/gen_h2_gpaw_dataset.py \
  --out-dir "${OUT_DIR}" \
  --txt "${OUT_DIR}/h2_scf.txt"
echo "=== complete $(date) ==="
