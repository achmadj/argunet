#!/usr/bin/env bash
#SBATCH --job-name=aggregate-tier1-small
#SBATCH --partition=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/aggregate-tier1-small-%j.out
#SBATCH --error=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/aggregate-tier1-small-%j.err

set -euo pipefail
ROOT="/mgpfs/home/jaelani/3d-unet-qm9-jctc"
EXP="attn-resunet-paper-botk5-v2-a100"
source /mgpfs/home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
cd "${ROOT}"
R="${ROOT}/models/experiments/${EXP}/results/gen-inject"

python -u scripts/aggregate_small_transfer_results.py \
  --manifest "${ROOT}/.tmp/tier1_diatomic_pes_manifest.json" \
  --result-json "${R}/gen_inject_shard_0_of_2_n2-target-pes.json" \
  --result-json "${R}/gen_inject_shard_1_of_2_n2-target-pes.json" \
  --result-json "${R}/gen_inject_shard_0_of_2_tier1-transfer-pes.json" \
  --result-json "${R}/gen_inject_shard_1_of_2_tier1-transfer-pes.json" \
  --out "${ROOT}/.tmp/tier1_diatomic_pes_dataset/injection_summary.json"

python -u scripts/aggregate_small_transfer_results.py \
  --manifest "${ROOT}/.tmp/small_molecule_transfer_manifest.json" \
  --result-json "${R}/gen_inject_shard_0_of_2_tier2-transfer.json" \
  --result-json "${R}/gen_inject_shard_1_of_2_tier2-transfer.json" \
  --result-json "${R}/gen_inject_shard_0_of_2_tier3-isomer.json" \
  --result-json "${R}/gen_inject_shard_1_of_2_tier3-isomer.json" \
  --out "${ROOT}/.tmp/small_transfer_dataset/injection_summary.json"

python -u scripts/plot_diatomic_pes.py \
  --target-h5 "${ROOT}/.tmp/tier1_diatomic_pes_dataset/target.h5" \
  --manifest "${ROOT}/.tmp/tier1_diatomic_pes_manifest.json" \
  --result-json "${R}/gen_inject_shard_0_of_2_n2-target-pes.json" \
  --result-json "${R}/gen_inject_shard_1_of_2_n2-target-pes.json" \
  --result-json "${R}/gen_inject_shard_0_of_2_tier1-transfer-pes.json" \
  --result-json "${R}/gen_inject_shard_1_of_2_tier1-transfer-pes.json" \
  --out "${ROOT}/.tmp/tier1_diatomic_pes_dataset/tier1_diatomic_true_vs_inject.png"
echo "=== complete $(date) ==="
