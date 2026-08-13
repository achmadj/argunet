#!/usr/bin/env bash
# Continue the all-tier pipeline after the single HF repair.
# Generation is resumable: valid existing groups are preserved and only
# failed/missing keys are retried with conservative SCF settings.
#SBATCH --job-name=continue-all-tiers
#SBATCH --partition=long
#SBATCH --nodelist=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=23:00:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/%x-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/%x-%j.err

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
RESULTS="${ROOT}/models/experiments/${EXP}/results/gen-inject"
mkdir -p logs "${D2}" "${K1}" "${K2}" "${R}" "${RESULTS}"

echo "=== continue all-tier pipeline on compute node $(hostname) ==="
echo "GPAW=$(python -c 'import gpaw; print(gpaw.__version__)')"

echo "=== verify repaired Tier-1 HDF5 ==="
python - "${M1}" "${D1}" <<'PY'
import sys, json, h5py
manifest, data_dir = sys.argv[1:]
keys = {e["key"] for e in json.load(open(manifest))["entries"]}
missing = []
for name in ("raw.h5", "target.h5", "sad.h5"):
    with h5py.File(f"{data_dir}/{name}", "r") as h5:
        present = set(h5.keys())
    absent = sorted(keys - present)
    extra = sorted(present - keys)
    print(name, "groups", len(present), "missing", len(absent), "extra", len(extra))
    if absent or extra:
        missing.extend([f"{name}:{key}" for key in absent])
if missing:
    raise SystemExit("Tier-1 HDF5 audit failed: " + ", ".join(missing[:10]))
PY

echo "=== generate Tier-2/3 reference data ==="
set +e
python -u scripts/generate_small_molecule_gpaw_dataset.py \
  --manifest "${M2}" --out-dir "${D2}" --txt-dir "${D2}/scf_logs" \
  --shard-idx 0 --shard-total 1
GEN_RC=$?
set -e
if [[ "${GEN_RC}" -ne 0 ]]; then
  cp "${D2}/generation_report.json" "${D2}/generation_report_initial.json"
  mapfile -t RETRY_KEYS < <(python - "${D2}/generation_report.json" <<'PY'
import sys, json
for item in json.load(open(sys.argv[1])).get("errors", []):
    print(item["key"])
PY
)
  if [[ "${#RETRY_KEYS[@]}" -gt 0 ]]; then
    RETRY_ARGS=()
    for key in "${RETRY_KEYS[@]}"; do RETRY_ARGS+=(--only-key "${key}"); done
    set +e
    python -u scripts/generate_small_molecule_gpaw_dataset.py \
      --manifest "${M2}" --out-dir "${D2}" --txt-dir "${D2}/scf_logs" \
      --append "${RETRY_ARGS[@]}" --maxiter 1000 --mixer-beta 0.02 --occupation-width 0.01
    RETRY_RC=$?
    set -e
    if [[ "${RETRY_RC}" -ne 0 ]]; then
      echo "=== retry remaining keys with wider smearing ==="
      mapfile -t RETRY_KEYS < <(python - "${D2}/generation_report.json" <<'PY'
import sys, json
for item in json.load(open(sys.argv[1])).get("errors", []):
    print(item["key"])
PY
)
      RETRY_ARGS=()
      for key in "${RETRY_KEYS[@]}"; do RETRY_ARGS+=(--only-key "${key}"); done
      if [[ "${#RETRY_KEYS[@]}" -gt 0 ]]; then
        python -u scripts/generate_small_molecule_gpaw_dataset.py \
          --manifest "${M2}" --out-dir "${D2}" --txt-dir "${D2}/scf_logs" \
          --append "${RETRY_ARGS[@]}" --maxiter 1500 --mixer-beta 0.01 --occupation-width 0.05
      fi
    fi
  fi
fi

echo "=== audit Tier-2/3 HDF5 groups ==="
python - "${M2}" "${D2}" <<'PY'
import sys, json, h5py
manifest, data_dir = sys.argv[1:]
keys = {e["key"] for e in json.load(open(manifest))["entries"]}
for name in ("raw.h5", "target.h5", "sad.h5"):
    with h5py.File(f"{data_dir}/{name}", "r") as h5:
        present = set(h5.keys())
    missing = sorted(keys - present)
    extra = sorted(present - keys)
    print(name, "groups", len(present), "missing", len(missing), "extra", len(extra))
    if missing or extra:
        raise SystemExit(f"Tier-2/3 HDF5 audit failed for {name}: missing={missing[:5]} extra={extra[:5]}")
PY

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
echo "=== all-tier continuation complete $(date) ==="
