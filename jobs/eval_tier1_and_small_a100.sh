#!/usr/bin/env bash
#SBATCH --job-name=eval-tier1-small-a100
#SBATCH --partition=long
#SBATCH --nodelist=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/eval-tier1-small-a100-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/eval-tier1-small-a100-%j.err

set -euo pipefail
ROOT="/home/jaelani/3d-unet-qm9-jctc"
EXP="attn-resunet-paper-botk5-v2-a100"
source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTHONUNBUFFERED=1
cd "${ROOT}"
mkdir -p logs "${ROOT}/models/experiments/${EXP}/results/tier1-small-density"

run_eval() {
  local label="$1" data="$2" keys="$3" out="$4"
  python -u scripts/eval_val_attn_resunet.py \
    --mode custom --exp-name "${EXP}" \
    --training-h5 "${data}/target.h5" --raw-h5 "${data}/raw.h5" \
    --custom-keys-json "${keys}" --custom-sad-h5 "${data}/sad.h5" \
    --device cuda --num-threads 8 --normalize-electrons-from-attrs \
    --save-pred-h5 "${out}.h5" --out-suffix "_${label}"
}

echo "=== target-free density inference; compute node=$(hostname) ==="
D="${ROOT}/.tmp/tier1_diatomic_pes_dataset"
K="${ROOT}/.tmp/tier1_diatomic_pes_keys"
run_eval n2-target-pes "${D}" "${K}/molecule_N2.json" "${ROOT}/models/experiments/${EXP}/results/tier1-small-density/n2_target_pes_pred"
run_eval tier1-transfer-pes "${D}" "${K}/transfer_pes_tier1.json" "${ROOT}/models/experiments/${EXP}/results/tier1-small-density/tier1_transfer_pes_pred"

D="${ROOT}/.tmp/small_transfer_dataset"
K="${ROOT}/.tmp/small_transfer_keys"
run_eval tier2-transfer "${D}" "${K}/tier_tier2_transferability.json" "${ROOT}/models/experiments/${EXP}/results/tier1-small-density/tier2_transfer_pred"
run_eval tier3-isomer "${D}" "${K}/tier_tier3_isomer_pairs.json" "${ROOT}/models/experiments/${EXP}/results/tier1-small-density/tier3_isomer_pred"

# Return prediction grids to mahameru for CPU fixed-density injection.
MAHAMERU_ROOT="/mgpfs/home/jaelani/3d-unet-qm9-jctc"
ssh mahameru "mkdir -p ${MAHAMERU_ROOT}/models/experiments/${EXP}/results/tier1-small-density"
rsync -a "${ROOT}/models/experiments/${EXP}/results/tier1-small-density/" \
  "mahameru:${MAHAMERU_ROOT}/models/experiments/${EXP}/results/tier1-small-density/"
rsync -a "${ROOT}/.tmp/tier1_diatomic_pes_dataset/" "mahameru:${MAHAMERU_ROOT}/.tmp/tier1_diatomic_pes_dataset/"
rsync -a "${ROOT}/.tmp/small_transfer_dataset/" "mahameru:${MAHAMERU_ROOT}/.tmp/small_transfer_dataset/"
ssh mahameru "cd ${MAHAMERU_ROOT} && sbatch --parsable jobs/inject_tier1_and_small_mahameru.sh" > "${ROOT}/.tmp/mahameru_inject_job_id.txt"
echo "submitted_mahameru_inject_job=$(cat "${ROOT}/.tmp/mahameru_inject_job_id.txt")"
echo "=== complete $(date) ==="
