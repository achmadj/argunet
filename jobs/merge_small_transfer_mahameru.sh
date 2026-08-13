#!/usr/bin/env bash
#SBATCH --job-name=merge-small-transfer
#SBATCH --partition=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/merge-small-transfer-%j.out
#SBATCH --error=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/merge-small-transfer-%j.err

set -euo pipefail
ROOT="/mgpfs/home/jaelani/3d-unet-qm9-jctc"
source /mgpfs/home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
cd "${ROOT}"
mkdir -p logs "${ROOT}/.tmp/small_transfer_dataset" "${ROOT}/.tmp/small_transfer_keys"
python -u scripts/merge_small_molecule_gpaw_dataset.py \
  --shard-dir "${ROOT}/.tmp/small_transfer_shards/shard_0" \
  --shard-dir "${ROOT}/.tmp/small_transfer_shards/shard_1" \
  --out-dir "${ROOT}/.tmp/small_transfer_dataset"
python -u scripts/split_manifest_keys.py \
  --manifest "${ROOT}/.tmp/small_molecule_transfer_manifest.json" \
  --out-dir "${ROOT}/.tmp/small_transfer_keys"
echo "=== complete $(date) ==="
