#!/usr/bin/env bash
#SBATCH --job-name=inject-cl2-pes
#SBATCH --partition=short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/inject-cl2-pes-%j.out
#SBATCH --error=/mgpfs/home/jaelani/3d-unet-qm9-jctc/logs/inject-cl2-pes-%j.err

set -euo pipefail
ROOT="/mgpfs/home/jaelani/3d-unet-qm9-jctc"
EXP="attn-resunet-paper-botk5-v2-a100"
DATA="${ROOT}/.tmp/cl2_pes_dataset"
PRED="${ROOT}/models/experiments/${EXP}/results/cl2-pes/cl2_pes_pred_targetfree.h5"
source /mgpfs/home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export PYTHONUNBUFFERED=1
cd "${ROOT}"
mkdir -p logs "models/experiments/${EXP}/results/gen-inject"
python -u scripts/eval_inject_attn_resunet.py \
  --mode custom \
  --exp-name "${EXP}" \
  --training-h5 "${DATA}/target.h5" \
  --raw-h5 "${DATA}/raw.h5" \
  --custom-keys-json "${DATA}/keys.json" \
  --from-h5 "${PRED}" \
  --shard-idx 0 \
  --shard-total 1 \
  --eigensolver-max-iters 1000 \
  --out-suffix "_cl2_targetfree"
echo "=== complete $(date) ==="
