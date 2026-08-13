#!/usr/bin/env bash
#SBATCH --job-name=all-tiers-gpaw-attn
#SBATCH --partition=long
#SBATCH --nodelist=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=23:00:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/all-tiers-gpaw-attn-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/all-tiers-gpaw-attn-%j.err

set -euo pipefail
ROOT="/home/jaelani/3d-unet-qm9-jctc"
EXP="attn-resunet-paper-botk5-v2-a100"
source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export PYTHONUNBUFFERED=1
# GPAW is a single SLURM task here.  Avoid the cluster's UCX transport,
# whose locked-memory limit otherwise emits pml_ucx errors and can deadlock
# the GPAW 25.7 atomic-density initializer.
export OMPI_MCA_pml=ob1
export OMPI_MCA_btl=self,vader,tcp
export OMPI_MCA_mtl=^ofi
export UCX_TLS=self,sm,tcp
cd "${ROOT}"

D1="${ROOT}/.tmp/tier1_diatomic_pes_dataset"
D2="${ROOT}/.tmp/small_transfer_dataset"
M1="${ROOT}/.tmp/tier1_diatomic_pes_manifest.json"
M2="${ROOT}/.tmp/small_molecule_transfer_manifest.json"
K1="${ROOT}/.tmp/tier1_diatomic_pes_keys"
K2="${ROOT}/.tmp/small_transfer_keys"
R="${ROOT}/models/experiments/${EXP}/results/tier1-small-density"
mkdir -p logs "${D1}" "${D2}" "${K1}" "${K2}" "${R}" "${ROOT}/models/experiments/${EXP}/results/gen-inject"

echo "=== all-tier generation on compute node $(hostname) ==="
echo "GPAW=$(python -c 'import gpaw; print(gpaw.__version__)')"

# One shard on this compute node.  Reference and injection use this same
# GPAW environment, avoiding a version mismatch between target and injected
# energies while the mahameru queue is occupied.
python -u scripts/generate_small_molecule_gpaw_dataset.py \
  --manifest "${M1}" --out-dir "${D1}" --shard-idx 0 --shard-total 1
python -u scripts/generate_small_molecule_gpaw_dataset.py \
  --manifest "${M2}" --out-dir "${D2}" --shard-idx 0 --shard-total 1
python -u scripts/split_manifest_keys.py --manifest "${M1}" --out-dir "${K1}"
python -u scripts/split_manifest_keys.py --manifest "${M2}" --out-dir "${K2}"

run_eval() {
  local label="$1" data="$2" keys="$3" out="$4"
  python -u scripts/eval_val_attn_resunet.py \
    --mode custom --exp-name "${EXP}" \
    --training-h5 "${data}/target.h5" --raw-h5 "${data}/raw.h5" \
    --custom-keys-json "${keys}" --custom-sad-h5 "${data}/sad.h5" \
    --device cuda --num-threads 16 --normalize-electrons-from-attrs \
    --save-pred-h5 "${out}.h5" --out-suffix "_${label}"
}

echo "=== target-free density inference ==="
run_eval n2-target-pes "${D1}" "${K1}/molecule_N2.json" "${R}/n2_target_pes_pred"
run_eval tier1-transfer-pes "${D1}" "${K1}/transfer_pes_tier1.json" "${R}/tier1_transfer_pes_pred"
run_eval tier2-transfer "${D2}" "${K2}/tier_tier2_transferability.json" "${R}/tier2_transfer_pred"
run_eval tier3-isomer "${D2}" "${K2}/tier_tier3_isomer_pairs.json" "${R}/tier3_isomer_pred"

run_inject() {
  local label="$1" data="$2" keys="$3" pred="$4"
  python -u scripts/eval_inject_attn_resunet.py \
    --mode custom --exp-name "${EXP}" \
    --training-h5 "${data}/target.h5" --raw-h5 "${data}/raw.h5" \
    --custom-keys-json "${keys}" --from-h5 "${pred}.h5" \
    --shard-idx 0 --shard-total 1 --num-threads 16 \
    --eigensolver-max-iters 50 --out-suffix "_${label}"
}

echo "=== fixed-density injection, max_iter=50 ==="
run_inject n2-target-pes "${D1}" "${K1}/molecule_N2.json" "${R}/n2_target_pes_pred"
run_inject tier1-transfer-pes "${D1}" "${K1}/transfer_pes_tier1.json" "${R}/tier1_transfer_pes_pred"
run_inject tier2-transfer "${D2}" "${K2}/tier_tier2_transferability.json" "${R}/tier2_transfer_pred"
run_inject tier3-isomer "${D2}" "${K2}/tier_tier3_isomer_pairs.json" "${R}/tier3_isomer_pred"

RESULTS="${ROOT}/models/experiments/${EXP}/results/gen-inject"
python -u scripts/aggregate_small_transfer_results.py \
  --manifest "${M1}" \
  --result-json "${RESULTS}/gen_inject_shard_0_of_1_n2-target-pes.json" \
  --result-json "${RESULTS}/gen_inject_shard_0_of_1_tier1-transfer-pes.json" \
  --out "${D1}/injection_summary.json"
python -u scripts/aggregate_small_transfer_results.py \
  --manifest "${M2}" \
  --result-json "${RESULTS}/gen_inject_shard_0_of_1_tier2-transfer.json" \
  --result-json "${RESULTS}/gen_inject_shard_0_of_1_tier3-isomer.json" \
  --out "${D2}/injection_summary.json"
python -u scripts/plot_diatomic_pes.py \
  --target-h5 "${D1}/target.h5" --manifest "${M1}" \
  --result-json "${RESULTS}/gen_inject_shard_0_of_1_n2-target-pes.json" \
  --result-json "${RESULTS}/gen_inject_shard_0_of_1_tier1-transfer-pes.json" \
  --out "${D1}/tier1_diatomic_true_vs_inject.png"
echo "=== all-tier pipeline complete $(date) ==="
