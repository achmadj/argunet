#!/bin/bash
#SBATCH --job-name=gauss-verify
#SBATCH --partition=interactive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/gauss-verify-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/gauss-verify-%j.err

# Option-B Gaussian ablation (chain head, mahoni): the relayed store file was
# transferred with per-file md5 verification (cluster-ui -> local -> mahoni).
# Here we re-check the md5 against the cluster-computed reference, then run the
# full validation: membership over all 133,885 keys (train+val+test present in
# store and target H5), and a sampled data check (shapes, bg=1, reference
# identity, residual finiteness, on-the-fly bit-identity).
set -euo pipefail
ENV=/home/jaelani/miniconda3/envs/3d-unet-qm9
export PATH="$ENV/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
cd /home/jaelani/3d-unet-qm9-jctc
mkdir -p logs .tmp

AB="ablation-gaussian"
OUT="$AB/.tmp/gaussian_trainval.h5"
MD5_REF="$AB/.tmp/gaussian_trainval.h5.md5"

[[ -f "$OUT" ]] || { echo "FATAL: missing relayed store $OUT" >&2; exit 1; }

echo "== 1/2 md5 check against cluster reference"
python - <<'EOF'
import hashlib, sys
ref = open("ablation-gaussian/.tmp/gaussian_trainval.h5.md5").read().split()[0]
h = hashlib.md5(open("ablation-gaussian/.tmp/gaussian_trainval.h5", "rb").read()).hexdigest()
print(f"cluster md5 {ref}\nlocal   md5 {h}")
assert h == ref, "md5 mismatch - relay corrupted"
print("md5 OK")
EOF

echo "== 2/2 full validation (membership 133885 + sample 512 + on-the-fly 64)"
python -u "$AB/scripts/validate_gaussian_representation.py" \
  --training-h5 /home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5 \
  --raw-h5 /home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5 \
  --keys-json .tmp/paper_qm9_train_keys.json \
  --keys-json .tmp/paper_qm9_val_keys.json \
  --keys-json .tmp/paper_qm9_test_keys.json \
  --gaussian-h5 "$OUT" \
  --sample-size 512 --onthefly-size 64
echo "GAUSS-VERIFY-DONE"