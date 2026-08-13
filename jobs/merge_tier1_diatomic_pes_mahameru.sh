#!/usr/bin/env bash
#SBATCH --job-name=merge-tier1-diatomic
#SBATCH --partition=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/merge-tier1-diatomic-%j.out
#SBATCH --error=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/merge-tier1-diatomic-%j.err

set -euo pipefail
ROOT="/mgpfs/home/jaelani/3d-unet-qm9-jctc"
source /mgpfs/home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
cd "${ROOT}"
mkdir -p logs "${ROOT}/.tmp/tier1_diatomic_pes_dataset" "${ROOT}/.tmp/tier1_diatomic_pes_keys"
python -u scripts/merge_small_molecule_gpaw_dataset.py \
  --shard-dir "${ROOT}/.tmp/tier1_diatomic_pes_shards/shard_0" \
  --shard-dir "${ROOT}/.tmp/tier1_diatomic_pes_shards/shard_1" \
  --out-dir "${ROOT}/.tmp/tier1_diatomic_pes_dataset"
python -u scripts/split_manifest_keys.py \
  --manifest "${ROOT}/.tmp/tier1_diatomic_pes_manifest.json" \
  --out-dir "${ROOT}/.tmp/tier1_diatomic_pes_keys"

# Transfer only completed reference datasets/manifests to mahoni.  This is a
# file transfer from a compute node; no scientific calculation runs on login.
MAHONI_ROOT="/home/jaelani/3d-unet-qm9-jctc"
ssh mahoni "mkdir -p ${MAHONI_ROOT}/.tmp/tier1_diatomic_pes_dataset ${MAHONI_ROOT}/.tmp/tier1_diatomic_pes_keys ${MAHONI_ROOT}/.tmp/small_transfer_dataset ${MAHONI_ROOT}/.tmp/small_transfer_keys"
rsync -a "${ROOT}/.tmp/tier1_diatomic_pes_dataset/" "mahoni:${MAHONI_ROOT}/.tmp/tier1_diatomic_pes_dataset/"
rsync -a "${ROOT}/.tmp/tier1_diatomic_pes_keys/" "mahoni:${MAHONI_ROOT}/.tmp/tier1_diatomic_pes_keys/"
rsync -a "${ROOT}/.tmp/small_transfer_dataset/" "mahoni:${MAHONI_ROOT}/.tmp/small_transfer_dataset/"
rsync -a "${ROOT}/.tmp/small_transfer_keys/" "mahoni:${MAHONI_ROOT}/.tmp/small_transfer_keys/"
rsync -a "${ROOT}/.tmp/tier1_diatomic_pes_manifest.json" "${ROOT}/.tmp/small_molecule_transfer_manifest.json" "mahoni:${MAHONI_ROOT}/.tmp/"
ssh mahoni "cd ${MAHONI_ROOT} && sbatch --parsable jobs/eval_tier1_and_small_a100.sh" > "${ROOT}/.tmp/mahoni_eval_job_id.txt"
echo "submitted_mahoni_eval_job=$(cat "${ROOT}/.tmp/mahoni_eval_job_id.txt")"
echo "=== complete $(date) ==="
