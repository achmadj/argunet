#!/usr/bin/env bash
# Repair the Tier-1 transferability PES for HF and CO.
# Root cause: HF/F2 HOMO-LUMO gap collapses at stretched geometries, and the
# Fermi-Dirac smearing (width 0.01 eV) collapses to a fractional-occupation
# metallic solution, producing a non-monotonic reference PES.
# Fix: HF is restricted to R in [1.2, 1.9] where the closed-shell singlet is
# the ground state (gap > 1.9 eV, monotonic PES); beyond R=1.9 the SCF hops
# to a lower broken-symmetry state that is not the closed-shell reference the
# QM9-trained model was trained on. CO is re-run with tighter SCF (its gap
# stays open throughout; only mild mixer noise at R=2.7). F2 is dropped
# (diradical at stretch, gap=0, no closed-shell PES exists).
#SBATCH --job-name=repair-tier1-pes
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
M1="${ROOT}/.tmp/tier1_diatomic_pes_manifest.json"
K1="${ROOT}/.tmp/tier1_diatomic_pes_keys"
R="${ROOT}/models/experiments/${EXP}/results/tier1-small-density"
RESULTS="${ROOT}/models/experiments/${EXP}/results/gen-inject"

echo "=== repair Tier-1 PES (HF fixed-occ, CO tight-SCF) on $(hostname) ==="
echo "GPAW=$(python -c 'import gpaw; print(gpaw.__version__)')"

# --- 1. Delete old HF and CO groups so --append regenerates them ---
echo "=== deleting old HF/CO groups from raw/target/sad H5 ==="
python - "${D1}" <<'PY'
import sys, h5py
d = sys.argv[1]
for name in ("raw.h5", "target.h5", "sad.h5"):
    path = f"{d}/{name}"
    with h5py.File(path, "a") as h5:
        gone = [k for k in h5.keys() if k.startswith("tier1_transferability_pes_hf_") or k.startswith("tier1_transferability_pes_co_") or k.startswith("tier1_transferability_pes_f2_")]
        for k in gone:
            del h5[k]
        print(f"  {name}: deleted {len(gone)} groups, {len(h5.keys())} remain")
PY

# --- 2. Re-run HF (R 1.2-1.9 only) with tight SCF ---
echo "=== regenerating HF R[1.2,1.9] (maxiter=1000, beta=0.02) ==="
python -u scripts/generate_small_molecule_gpaw_dataset.py \
  --manifest "${M1}" --out-dir "${D1}" --txt-dir "${D1}/scf_logs" \
  --append --maxiter 1000 --mixer-beta 0.02 \
  $(python -c "
import json
m=json.load(open('${M1}'))
for e in m['entries']:
    if e['molecule']=='HF' and e['coordinate'] <= 1.9: print('--only-key', e['key'])
")

# --- 3. Re-run CO with tight SCF (Fermi-Dirac kept, gap always open) ---
echo "=== regenerating CO (maxiter=1000, beta=0.02) ==="
python -u scripts/generate_small_molecule_gpaw_dataset.py \
  --manifest "${M1}" --out-dir "${D1}" --txt-dir "${D1}/scf_logs" \
  --append --maxiter 1000 --mixer-beta 0.02 \
  $(python -c "
import json
m=json.load(open('${M1}'))
for e in m['entries']:
    if e['molecule']=='CO': print('--only-key', e['key'])
")

# --- 4. Audit: check gaps and monotonicity of repaired HF/CO ---
echo "=== audit repaired HF/CO gaps ==="
python - "${D1}" <<'PY'
import sys, h5py, re
d = sys.argv[1]
for mol in ("hf", "co"):
    with h5py.File(f"{d}/target.h5", "r") as h5:
        keys = sorted([k for k in h5 if mol in k.lower()],
                      key=lambda k: float(re.search(r"_r(\d+)p(\d+)_bohr", k).group(1)) + float(re.search(r"_r(\d+)p(\d+)_bohr", k).group(2))/10)
        print(f"  {mol.upper()}: {len(keys)} groups")
        prev = None
        for k in keys:
            a = h5[k].attrs
            r = float(re.search(r"_r(\d+)p(\d+)_bohr", k).group(1)) + float(re.search(r"_r(\d+)p(\d+)_bohr", k).group(2))/10
            e = a["total_energy_hartree"]; g = a["gap_eV"]
            flag = ""
            if prev is not None and e < prev - 0.001 and r > 2.0:
                flag = "  <-- non-monotonic?"
            print(f"    R={r:.1f}  E={e:.6f} Ha  gap={g:.3f} eV{flag}")
            prev = e
PY

# --- 5. Re-run target-free density inference for HF and CO ---
echo "=== re-running density inference for HF and CO ==="
python -u scripts/split_manifest_keys.py --manifest "${M1}" --out-dir "${K1}"

run_eval() {
  local label="$1" data="$2" keys="$3" out="$4"
  python -u scripts/eval_val_attn_resunet.py \
    --mode custom --exp-name "${EXP}" \
    --training-h5 "${data}/target.h5" --raw-h5 "${data}/raw.h5" \
    --custom-keys-json "${keys}" --custom-sad-h5 "${data}/sad.h5" \
    --device cuda --num-threads 16 --normalize-electrons-from-attrs \
    --save-pred-h5 "${out}.h5" --out-suffix "_${label}"
}

# Build HF-only and CO-only key lists
python - "${M1}" "${K1}/hf_only.json" <<'PY'
import sys, json
m = json.load(open(sys.argv[1]))
keys = [{"key": e["key"]} for e in m["entries"] if e["molecule"] == "HF" and e["coordinate"] <= 1.9]
json.dump({"molecules": keys}, open(sys.argv[2], "w"))
print(f"  HF keys: {len(keys)}")
PY
python - "${M1}" "${K1}/co_only.json" <<'PY'
import sys, json
m = json.load(open(sys.argv[1]))
keys = [{"key": e["key"]} for e in m["entries"] if e["molecule"] == "CO"]
json.dump({"molecules": keys}, open(sys.argv[2], "w"))
print(f"  CO keys: {len(keys)}")
PY

run_eval hf-repair "${D1}" "${K1}/hf_only.json" "${R}/hf_repair_pred"
run_eval co-repair "${D1}" "${K1}/co_only.json" "${R}/co_repair_pred"

# --- 6. Re-run injection for HF and CO ---
echo "=== re-running injection for HF and CO ==="
run_inject() {
  local label="$1" data="$2" keys="$3" pred="$4"
  python -u scripts/eval_inject_attn_resunet.py \
    --mode custom --exp-name "${EXP}" \
    --training-h5 "${data}/target.h5" --raw-h5 "${data}/raw.h5" \
    --custom-keys-json "${keys}" --from-h5 "${pred}.h5" \
    --shard-idx 0 --shard-total 1 --num-threads 16 \
    --eigensolver-max-iters 50 --out-suffix "_${label}"
}

run_inject hf-repair "${D1}" "${K1}/hf_only.json" "${R}/hf_repair_pred"
run_inject co-repair "${D1}" "${K1}/co_only.json" "${R}/co_repair_pred"

# --- 7. Re-aggregate (drop F2, keep N2 + repaired HF + repaired CO) ---
echo "=== re-aggregating Tier-1 injection summary ==="
# Remove old N2/HF/CO/F2 inject JSONs and jsonl for the transfer set; keep N2
rm -f "${RESULTS}/gen_inject_shard_0_of_1_tier1-transfer-pes.json" \
      "${RESULTS}/gen_inject_shard_0_of_1_tier1-transfer-pes.json.jsonl" \
      "${RESULTS}/gen_inject_shard_0_of_1_tier1-transfer-pes.json" 2>/dev/null
# The new per-molecule inject JSONs are named with _hf-repair / _co-repair suffix
python -u scripts/aggregate_small_transfer_results.py \
  --manifest "${M1}" \
  --result-json "${RESULTS}/gen_inject_shard_0_of_1_hf-repair.json" \
  --result-json "${RESULTS}/gen_inject_shard_0_of_1_co-repair.json" \
  --out "${D1}/injection_summary.json"

# --- 8. Re-plot (N2 + HF + CO; F2 excluded) ---
echo "=== re-plotting Tier-1 PES ==="
python -u scripts/plot_diatomic_pes.py \
  --target-h5 "${D1}/target.h5" --manifest "${M1}" \
  --result-json "${RESULTS}/gen_inject_shard_0_of_1_n2-target-pes.json" \
  --result-json "${RESULTS}/gen_inject_shard_0_of_1_hf-repair.json" \
  --result-json "${RESULTS}/gen_inject_shard_0_of_1_co-repair.json" \
  --out "${D1}/tier1_diatomic_true_vs_inject.png"

echo "=== repair complete $(date) ==="
