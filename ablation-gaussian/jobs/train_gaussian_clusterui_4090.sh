#!/usr/bin/env bash
#SBATCH --job-name=gauss-train-4090
#SBATCH --partition=12C128GB_dual_4090
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=3-00:00:00
#SBATCH --output=/home/achmadjae/3d-unet-qm9-jctc/logs/gauss-train-4090-%j.out
#SBATCH --error=/home/achmadjae/3d-unet-qm9-jctc/logs/gauss-train-4090-%j.err

# Cluster-ui variant of the matched Gaussian control.  It deliberately uses
# one GPU and batch size 4 because train.py is single-device; the job waits
# for the current dual-4090 job before reserving node19.
ROOT=/home/achmadjae/3d-unet-qm9-jctc
source /home/achmadjae/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
set -euo pipefail
export HDF5_USE_FILE_LOCKING=FALSE
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
cd "$ROOT"
mkdir -p logs ablation-gaussian/models/experiments

EXPERIMENT="attn-resunet-paper-botk5-gaussian-v1-clusterui-4090"
TRAINING_H5="/home/achmadjae/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5"
RAW_H5="/home/achmadjae/gpaw-qm9/dataset/raw/qm9_full.h5"
GAUSSIAN_H5="$ROOT/.tmp/gaussian_trainval.h5"
AB="ablation-gaussian"

for path in "$TRAINING_H5" "$RAW_H5" "$GAUSSIAN_H5" \
  "$ROOT/.tmp/paper_qm9_train_keys.json" \
  "$ROOT/.tmp/paper_qm9_val_keys.json" \
  "$ROOT/.tmp/paper_qm9_test_keys.json"; do
  [[ -f "$path" ]] || { echo "FATAL: missing $path" >&2; exit 1; }
done

EXP_DIR="$AB/models/experiments/$EXPERIMENT"
mkdir -p "$EXP_DIR"

if [[ ! -f "$EXP_DIR/global_stats.pt" ]]; then
  python -u "$AB/scripts/compute_global_stats.py" \
    --experiment-name "$EXPERIMENT" \
    --training-h5 "$TRAINING_H5" \
    --raw-h5 "$RAW_H5" \
    --input-mode gaussian \
    --gaussian-h5 "$GAUSSIAN_H5" \
    --train-keys-json "$ROOT/.tmp/paper_qm9_train_keys.json"
fi

python -u "$AB/models/train.py" \
  --experiment-name "$EXPERIMENT" \
  --training-h5 "$TRAINING_H5" \
  --raw-h5 "$RAW_H5" \
  --train-keys-json "$ROOT/.tmp/paper_qm9_train_keys.json" \
  --val-keys-json "$ROOT/.tmp/paper_qm9_val_keys.json" \
  --test-keys-json "$ROOT/.tmp/paper_qm9_test_keys.json" \
  --max-samples 0 \
  --input-mode gaussian \
  --gaussian-h5 "$GAUSSIAN_H5" \
  --gaussian-sigma-scale 1.0 \
  --gaussian-z-weight \
  --gaussian-background \
  --residual \
  --output-act identity \
  --norm-mode scale_only \
  --loss l1 \
  --grad-loss-weight 0.0 \
  --norm-valence \
  --valence-act relu \
  --weight-decay 0.0 \
  --base-channels 64 \
  --n-bottleneck-blocks 4 \
  --res-block-type bottleneck \
  --kernel-size 5 \
  --bottleneck-ratio 4 \
  --film-dim 0 \
  --epochs 50 \
  --batch-size 4 \
  --num-workers 4 \
  --lr 1e-3 \
  --eta-min 1e-5 \
  --warmup-epochs 5 \
  --grad-clip 1.0 \
  --seed 42 \
  --device cuda

echo "GAUSS-TRAIN-CLUSTERUI-DONE"
