#!/usr/bin/env bash
#SBATCH --job-name=ks20-smoke-eig300
#SBATCH --partition=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/ks20-smoke-eig300-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/ks20-smoke-eig300-%j.err

# KS20 smoke rerun: 3-mol frame-backed density inject with LOOSE eigensolver.
# Goal: verify converged=True + dE collapses from eV-order (solver artifact)
#        to tens-of-meV and stable across frames. Gate for full 520 batch.
# Artefacts (md5-verified both ends): ks20i_flat.h5 + ks20i_keys.json + ks20i_keymap.json
set -u

ROOT="/home/jaelani/3d-unet-qm9-jctc"
ROTDIR="models/experiments/ks20c_rot"

source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONUNBUFFERED=1

cd "${ROOT}"
mkdir -p logs

echo "=== KS20 smoke eig300 start: $(date) ==="
python -u scripts/eval_inject_attn_resunet.py \
  --mode custom \
  --training-h5 /mgpfs/home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5 \
  --raw-h5 /mgpfs/home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5 \
  --custom-keys-json "${ROTDIR}/ks20i_keys.json" \
  --from-h5 "${ROTDIR}/ks20i_flat.h5" \
  --key-map-json "${ROTDIR}/ks20i_keymap.json" \
  --exp-name ks20c_rot \
  --shard-idx 0 \
  --shard-total 1 \
  --max-mols 3 \
  --out-suffix _ks20j \
  --num-threads 16 \
  --eigensolver-max-iters 300

echo "=== KS20 smoke eig300 done: $(date) ==="
