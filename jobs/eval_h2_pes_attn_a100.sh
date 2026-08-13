#!/usr/bin/env bash
#SBATCH --job-name=attn-h2-pes-a100
#SBATCH --partition=long
#SBATCH --nodelist=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/attn-h2-pes-a100-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/attn-h2-pes-a100-%j.err

set -euo pipefail

ROOT="/home/jaelani/3d-unet-qm9-jctc"
EXP="attn-resunet-paper-botk5-v2-a100"
DATA="${ROOT}/.tmp/h2_pes_r0p5_2p5_step0p1"
RESULTS="${ROOT}/models/experiments/${EXP}/results/h2-pes-r0p5-2p5"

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

echo "=== H2 PES Attention Res-U-Net inference on A100 ==="
echo "date=$(date) host=$(hostname)"
echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "geometry=H2 R=0.5..2.5 bohr step=0.1 bohr"

# Target-free inference: use only the known neutral H2 electron count.
python -u scripts/eval_val_attn_resunet.py \
  --mode custom \
  --exp-name "${EXP}" \
  --training-h5 "${DATA}/h2_pes_target.h5" \
  --raw-h5 "${DATA}/h2_pes_raw.h5" \
  --custom-keys-json "${DATA}/h2_pes_keys.json" \
  --custom-sad-h5 "${DATA}/h2_pes_sad.h5" \
  --device cuda \
  --num-threads 8 \
  --normalize-electrons 2 \
  --save-pred-h5 "${RESULTS}/h2_pes_pred_targetfree.h5" \
  --out-suffix "_h2_pes_targetfree"

# Historical target-integral normalization as a diagnostic control.
python -u scripts/eval_val_attn_resunet.py \
  --mode custom \
  --exp-name "${EXP}" \
  --training-h5 "${DATA}/h2_pes_target.h5" \
  --raw-h5 "${DATA}/h2_pes_raw.h5" \
  --custom-keys-json "${DATA}/h2_pes_keys.json" \
  --custom-sad-h5 "${DATA}/h2_pes_sad.h5" \
  --device cuda \
  --num-threads 8 \
  --save-pred-h5 "${RESULTS}/h2_pes_pred_reference_norm.h5" \
  --out-suffix "_h2_pes_reference_norm"

echo "=== complete $(date) ==="
