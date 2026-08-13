#!/usr/bin/env bash
#SBATCH --job-name=eval-cl2-pes-a100
#SBATCH --partition=short
#SBATCH --nodelist=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --qos=gpumaxjob4
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/eval-cl2-pes-a100-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/eval-cl2-pes-a100-%j.err

set -euo pipefail
ROOT="/home/jaelani/3d-unet-qm9-jctc"
EXP="attn-resunet-paper-botk5-v2-a100"
DATA="${ROOT}/.tmp/cl2_pes_dataset"
RESULTS="${ROOT}/models/experiments/${EXP}/results/cl2-pes"
source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export PYTHONUNBUFFERED=1
cd "${ROOT}"
mkdir -p logs "${RESULTS}"
echo "=== Cl2 PES Attention Res-U-Net inference on A100 ==="
echo "date=$(date) host=$(hostname)"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
python -u scripts/eval_val_attn_resunet.py \
  --mode custom \
  --exp-name "${EXP}" \
  --training-h5 "${DATA}/target.h5" \
  --raw-h5 "${DATA}/raw.h5" \
  --custom-keys-json "${DATA}/keys.json" \
  --custom-sad-h5 "${DATA}/sad.h5" \
  --device cuda \
  --num-threads 8 \
  --normalize-electrons-from-attrs \
  --save-pred-h5 "${RESULTS}/cl2_pes_pred_targetfree.h5" \
  --out-suffix "_cl2_targetfree"
echo "=== complete $(date) ==="
