#!/usr/bin/env bash
#SBATCH --job-name=inject-tier1-small
#SBATCH --partition=short
#SBATCH --array=0-1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=20:00:00
#SBATCH --output=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/inject-tier1-small-%A_%a.out
#SBATCH --error=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/inject-tier1-small-%A_%a.err

set -euo pipefail
ROOT="/mgpfs/home/jaelani/3d-unet-qm9-jctc"
EXP="attn-resunet-paper-botk5-v2-a100"
source /mgpfs/home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export PYTHONUNBUFFERED=1
cd "${ROOT}"
mkdir -p logs "${ROOT}/models/experiments/${EXP}/results/gen-inject"

run_inject() {
  local label="$1" data="$2" keys="$3" pred="$4"
  python -u scripts/eval_inject_attn_resunet.py \
    --mode custom --exp-name "${EXP}" \
    --training-h5 "${data}/target.h5" --raw-h5 "${data}/raw.h5" \
    --custom-keys-json "${keys}" --from-h5 "${pred}.h5" \
    --shard-idx "${SLURM_ARRAY_TASK_ID}" --shard-total 2 \
    --eigensolver-max-iters 50 --out-suffix "_${label}"
}

D="${ROOT}/.tmp/tier1_diatomic_pes_dataset"
K="${ROOT}/.tmp/tier1_diatomic_pes_keys"
R="${ROOT}/models/experiments/${EXP}/results/tier1-small-density"
run_inject n2-target-pes "${D}" "${K}/molecule_N2.json" "${R}/n2_target_pes_pred"
run_inject tier1-transfer-pes "${D}" "${K}/transfer_pes_tier1.json" "${R}/tier1_transfer_pes_pred"

D="${ROOT}/.tmp/small_transfer_dataset"
K="${ROOT}/.tmp/small_transfer_keys"
run_inject tier2-transfer "${D}" "${K}/tier_tier2_transferability.json" "${R}/tier2_transfer_pred"
run_inject tier3-isomer "${D}" "${K}/tier_tier3_isomer_pairs.json" "${R}/tier3_isomer_pred"
if [[ "${SLURM_ARRAY_TASK_ID}" == "0" ]]; then
  NEXT=$(sbatch --parsable --dependency="afterok:${SLURM_ARRAY_JOB_ID}" jobs/aggregate_tier1_and_small_mahameru.sh)
  echo "submitted_aggregate_job=${NEXT} dependency=${SLURM_ARRAY_JOB_ID}"
fi
echo "=== complete $(date) ==="
