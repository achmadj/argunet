#!/usr/bin/env bash
#SBATCH --job-name=gauss-gen
#SBATCH --partition=8C32GB_ryzen7
#SBATCH --cpus-per-task=16
#SBATCH --mem=30G
#SBATCH --time=04:00:00
#SBATCH --output=/home/achmadjae/3d-unet-qm9-jctc/logs/gauss-gen-full-%j.out
#SBATCH --error=/home/achmadjae/3d-unet-qm9-jctc/logs/gauss-gen-full-%j.err

# Option-B Gaussian ablation: build the FULL element-resolved Gaussian
# representation store (train+val+test = 133,885 paper-split keys) with one
# process (measured ~150 mol/s -> ~15 min), then immediately run the FULL
# validation (all membership + data sample + on-the-fly bit-identity).
# Output: /home/achmadjae/3d-unet-qm9-jctc/.tmp/gaussian_trainval.h5
ROOT=/home/achmadjae/3d-unet-qm9-jctc
source /home/achmadjae/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
set -euo pipefail
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
cd "$ROOT"
mkdir -p logs .tmp

OUT=$ROOT/.tmp/gaussian_trainval.h5

python -u ablation-gaussian/scripts/build_gaussian_representation.py \
  --training-h5 /home/achmadjae/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5 \
  --raw-h5 /home/achmadjae/gpaw-qm9/dataset/raw/qm9_full.h5 \
  --keys-json .tmp/paper_qm9_train_keys.json \
  --keys-json .tmp/paper_qm9_val_keys.json \
  --keys-json .tmp/paper_qm9_test_keys.json \
  --out-h5 "$OUT"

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
echo "GAUSS-GEN-FULL-DONE"