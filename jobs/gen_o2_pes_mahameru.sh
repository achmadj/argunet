#!/usr/bin/env bash
#SBATCH --job-name=gen-o2-pes
#SBATCH --partition=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/gen-o2-pes-%j.out
#SBATCH --error=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/gen-o2-pes-%j.err

set -euo pipefail
ROOT="/mgpfs/home/jaelani/3d-unet-qm9-jctc"
MANIFEST="${ROOT}/.tmp/o2_pes_manifest.json"
OUT="${ROOT}/.tmp/o2_pes_dataset"
source /mgpfs/home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1
cd "${ROOT}"
mkdir -p logs "${OUT}"
echo "=== O2 PES GPAW generation (HGH/PBE/FD, closed-shell) ==="
echo "date=$(date) host=$(hostname)"
python -u scripts/generate_small_molecule_gpaw_dataset.py \
  --manifest "${MANIFEST}" \
  --out-dir "${OUT}" \
  --shard-idx 0 \
  --shard-total 1
echo "=== complete $(date) ==="
