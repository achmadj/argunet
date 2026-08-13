#!/usr/bin/env bash
#SBATCH --job-name=gen-tier1-diatomic
#SBATCH --partition=short
#SBATCH --array=0-1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=23:00:00
#SBATCH --output=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/gen-tier1-diatomic-%A_%a.out
#SBATCH --error=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/gen-tier1-diatomic-%A_%a.err

set -euo pipefail
ROOT="/mgpfs/home/jaelani/3d-unet-qm9-jctc"
MANIFEST="${ROOT}/.tmp/tier1_diatomic_pes_manifest.json"
OUT="${ROOT}/.tmp/tier1_diatomic_pes_shards/shard_${SLURM_ARRAY_TASK_ID}"
SMALL_MANIFEST="${ROOT}/.tmp/small_molecule_transfer_manifest.json"
SMALL_OUT="${ROOT}/.tmp/small_transfer_shards/shard_${SLURM_ARRAY_TASK_ID}"
source /mgpfs/home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1
cd "${ROOT}"
mkdir -p logs "${OUT}"
echo "=== Tier-1 diatomic GPAW generation ==="
echo "date=$(date) host=$(hostname) shard=${SLURM_ARRAY_TASK_ID}"
python -u scripts/generate_small_molecule_gpaw_dataset.py \
  --manifest "${MANIFEST}" \
  --out-dir "${OUT}" \
  --shard-idx "${SLURM_ARRAY_TASK_ID}" \
  --shard-total 2
echo "=== Tier-1 diatomic generation complete; small transfer generation follows ==="
python -u scripts/generate_small_molecule_gpaw_dataset.py \
  --manifest "${SMALL_MANIFEST}" \
  --out-dir "${SMALL_OUT}" \
  --shard-idx "${SLURM_ARRAY_TASK_ID}" \
  --shard-total 2
if [[ "${SLURM_ARRAY_TASK_ID}" == "0" ]]; then
  NEXT=$(sbatch --parsable --dependency="afterok:${SLURM_ARRAY_JOB_ID}" jobs/merge_tier1_diatomic_pes_mahameru.sh)
  echo "submitted_merge_job=${NEXT} dependency=${SLURM_ARRAY_JOB_ID}"
fi
echo "=== complete $(date) ==="
