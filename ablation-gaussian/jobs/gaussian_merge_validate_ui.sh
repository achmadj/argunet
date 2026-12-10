#!/usr/bin/env bash
#SBATCH --job-name=gauss-merge-ui
#SBATCH --partition=8C32GB_ryzen7
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=12:00:00
#SBATCH --output=/home/achmadjae/3d-unet-qm9-jctc/logs/gauss-merge-ui-%j.out
#SBATCH --error=/home/achmadjae/3d-unet-qm9-jctc/logs/gauss-merge-ui-%j.err

# Option-B Gaussian ablation (cluster-ui): merge the 24 generated parts into the
# single store, then run the FULL validation (all train+val+test membership,
# data sample, on-the-fly bit-identity).  Submit with --dependency on the gen array.
ROOT=/home/achmadjae/3d-unet-qm9-jctc
source /home/achmadjae/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
set -euo pipefail
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
cd "$ROOT"
mkdir -p logs

N_PARTS=24
OUT=$ROOT/.tmp/gaussian_trainval.h5
PARTS_DIR=$ROOT/.tmp/gauss_parts

echo "== integrity: 24 parts present, ~133885 keys total"
python - <<'EOF'
import glob, h5py
parts = sorted(glob.glob("/home/achmadjae/3d-unet-qm9-jctc/.tmp/gauss_parts/part_*.h5"))
assert len(parts) == 24, f"expected 24 parts, got {len(parts)}"
total = 0
for p in parts:
    with h5py.File(p, "r") as f:
        n = len(f.keys()); total += n
        assert n > 0, f"empty part {p}"
print(f"parts=24 total_keys={total} (expect 133885)")
assert total == 133885, f"key total mismatch {total}"
EOF

echo "== merging 24 parts -> $OUT"
python -u ablation-gaussian/scripts/merge_gaussian_parts.py \
  --parts "$PARTS_DIR/part_%03d.h5" --n-parts "$N_PARTS" --out-h5 "$OUT"

echo "== full validation (train+val+test, sample=512, on-the-fly=64)"
python -u ablation-gaussian/scripts/validate_gaussian_representation.py \
  --training-h5 /home/achmadjae/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5 \
  --raw-h5 /home/achmadjae/gpaw-qm9/dataset/raw/qm9_full.h5 \
  --keys-json .tmp/paper_qm9_train_keys.json \
  --keys-json .tmp/paper_qm9_val_keys.json \
  --keys-json .tmp/paper_qm9_test_keys.json \
  --gaussian-h5 "$OUT" \
  --sample-size 512 --onthefly-size 64

md5sum "$OUT"
echo "GAUSS-MERGE-UI-DONE"