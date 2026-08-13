#!/usr/bin/env bash
#SBATCH --job-name=eval-cl2-pes-cpu
#SBATCH --partition=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/eval-cl2-pes-cpu-%j.out
#SBATCH --error=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/eval-cl2-pes-cpu-%j.err

set -euo pipefail
ROOT="/mgpfs/home/jaelani/3d-unet-qm9-jctc"
EXP="attn-resunet-paper-botk5-v2-a100"
DATA="${ROOT}/.tmp/cl2_pes_dataset"
RESULTS="${ROOT}/models/experiments/${EXP}/results/cl2-pes"
source /mgpfs/home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export PYTHONUNBUFFERED=1
cd "${ROOT}"
mkdir -p logs "${RESULTS}"
echo "=== Cl2 PES density eval on CPU (mahameru, non-disruptive) ==="
echo "date=$(date) host=$(hostname)"
python -u scripts/eval_val_attn_resunet.py \
  --mode custom \
  --exp-name "${EXP}" \
  --training-h5 "${DATA}/target.h5" \
  --raw-h5 "${DATA}/raw.h5" \
  --custom-keys-json "${DATA}/keys.json" \
  --custom-sad-h5 "${DATA}/sad.h5" \
  --device cpu \
  --num-threads 16 \
  --normalize-electrons-from-attrs \
  --save-pred-h5 "${RESULTS}/cl2_pes_pred_targetfree.h5" \
  --out-suffix "_cl2_targetfree"
echo "=== complete $(date) ==="
