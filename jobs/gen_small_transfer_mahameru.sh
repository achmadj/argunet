#!/usr/bin/env bash
#SBATCH --job-name=gen-small-transfer
#SBATCH --partition=short
#SBATCH --array=0-1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=20:00:00
#SBATCH --output=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/gen-small-transfer-%A_%a.out
#SBATCH --error=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/gen-small-transfer-%A_%a.err

set -euo pipefail
ROOT="/mgpfs/home/jaelani/3d-unet-qm9-jctc"
MANIFEST="${ROOT}/.tmp/small_molecule_transfer_manifest.json"
OUT="${ROOT}/.tmp/small_transfer_shards/shard_${SLURM_ARRAY_TASK_ID}"
source /mgpfs/home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1
cd "${ROOT}"
mkdir -p logs "${OUT}"
echo "=== Tier-2/3 small-molecule GPAW generation ==="
echo "date=$(date) host=$(hostname) shard=${SLURM_ARRAY_TASK_ID}"
python -u scripts/generate_small_molecule_gpaw_dataset.py \
  --manifest "${MANIFEST}" \
  --out-dir "${OUT}" \
  --shard-idx "${SLURM_ARRAY_TASK_ID}" \
  --shard-total 2
echo "=== complete $(date) ==="
