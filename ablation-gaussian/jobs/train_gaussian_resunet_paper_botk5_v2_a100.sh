#!/bin/bash
#SBATCH --job-name=gauss-train-a100
#SBATCH --partition=long
#SBATCH --nodelist=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=72:00:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/gauss-train-a100-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/gauss-train-a100-%j.err

# Option-B Gaussian ablation: full 50-epoch A100 training, matched 1:1 to
# jobs/train_attention_resunet_paper_botk5_v2_a100.sh (SAD baseline) except
# input reference: 6-channel Gaussian + rho_G residual.
set -euo pipefail
ENV=/home/jaelani/miniconda3/envs/3d-unet-qm9
export PATH="$ENV/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
export HDF5_USE_FILE_LOCKING=FALSE
cd /home/jaelani/3d-unet-qm9-jctc
mkdir -p logs .tmp logs

EXPERIMENT="attn-resunet-paper-botk5-gaussian-v1-a100"
TRAINING_H5="/home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5"
RAW_H5="/home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5"
SAD_H5="/home/jaelani/gpaw-qm9/dataset/gpaw_qm9_sad_grids_hgh_133k.h5"
GAUSSIAN_H5="/home/jaelani/3d-unet-qm9-jctc/ablation-gaussian/.tmp/gaussian_trainval.h5"
AB="ablation-gaussian"
EXPERIMENT_DIR="$AB/models/experiments/${EXPERIMENT}"

for f in paper_qm9_train_keys.json paper_qm9_val_keys.json paper_qm9_test_keys.json; do
  [[ -f ".tmp/$f" ]] || { echo "FATAL: missing .tmp/$f" >&2; exit 1; }
done
[[ -f "$GAUSSIAN_H5" ]] || { echo "FATAL: missing gaussian store $GAUSSIAN_H5" >&2; exit 1; }

mkdir -p "$EXPERIMENT_DIR"

# Fresh 6-channel stats for this experiment (train membership only).
if [[ -f "$EXPERIMENT_DIR/global_stats.pt" ]]; then
  echo "Reusing existing Gaussian global_stats.pt"
else
  python -u "$AB/scripts/compute_global_stats.py" \
    --experiment-name "$EXPERIMENT" \
    --training-h5 "$TRAINING_H5" \
    --raw-h5 "$RAW_H5" \
    --input-mode gaussian \
    --gaussian-h5 "$GAUSSIAN_H5" \
    --train-keys-json .tmp/paper_qm9_train_keys.json
fi

python -u "$AB/models/train.py" \
  --experiment-name "$EXPERIMENT" \
  --training-h5 "$TRAINING_H5" \
  --raw-h5 "$RAW_H5" \
  --train-keys-json .tmp/paper_qm9_train_keys.json \
  --val-keys-json .tmp/paper_qm9_val_keys.json \
  --test-keys-json .tmp/paper_qm9_test_keys.json \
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
  --batch-size 8 \
  --num-workers 4 \
  --lr 1e-3 \
  --eta-min 1e-5 \
  --warmup-epochs 5 \
  --grad-clip 1.0 \
  --seed 42 \
  --device cuda