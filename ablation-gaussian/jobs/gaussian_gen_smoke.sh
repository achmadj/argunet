#!/usr/bin/env bash
#SBATCH --job-name=gauss-gen-smoke
#SBATCH --partition=8C32GB_ryzen7
#SBATCH --cpus-per-task=8
#SBATCH --mem=28G
#SBATCH --time=02:00:00
#SBATCH --output=/home/achmadjae/3d-unet-qm9-jctc/logs/gauss-gen-smoke-%j.out
#SBATCH --error=/home/achmadjae/3d-unet-qm9-jctc/logs/gauss-gen-smoke-%j.err

# Option-B Gaussian ablation: precompute 16 Gaussian representations and
# validate the store (bit-identity vs on-the-fly, bg=1, shape, integrals).
ROOT=/home/achmadjae/3d-unet-qm9-jctc
source /home/achmadjae/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
set -euo pipefail
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
cd "$ROOT"
mkdir -p logs

TRAINING_H5=/home/achmadjae/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5
RAW_H5=/home/achmadjae/gpaw-qm9/dataset/raw/qm9_full.h5
TRAIN_KEYS=$ROOT/.tmp/paper_qm9_train_keys.json
OUT=$ROOT/.tmp/gaussian_smoke16.h5

rm -f "$OUT"
python -u ablation-gaussian/scripts/build_gaussian_representation.py \
  --training-h5 "$TRAINING_H5" --raw-h5 "$RAW_H5" \
  --keys-json "$TRAIN_KEYS" --out-h5 "$OUT" --max-mols 16

python -u ablation-gaussian/scripts/validate_gaussian_representation.py \
  --training-h5 "$TRAINING_H5" --raw-h5 "$RAW_H5" \
  --keys-json "$TRAIN_KEYS" --gaussian-h5 "$OUT" \
  --sample-size 16 --onthefly-size 16
echo "GAUSS-SMOKE-DONE"