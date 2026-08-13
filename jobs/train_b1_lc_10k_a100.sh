#!/usr/bin/env bash
#SBATCH --job-name=b1-lc10k-a100
#SBATCH --partition=long
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/b1-lc10k-a100-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/b1-lc10k-a100-%j.err

# B1 Learning curve 10k.
set -euo pipefail
ENV=/home/jaelani/miniconda3/envs/3d-unet-qm9
export PATH="$ENV/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
cd /home/jaelani/3d-unet-qm9-jctc
mkdir -p logs

# Auto-chain the B1 sweep under gpumaxjob1 (MaxSubmit=2): queue the 50k point to
# start only after this 10k job finishes, without holding a submit slot now.
sbatch --dependency=afterany:${SLURM_JOB_ID} /home/jaelani/3d-unet-qm9-jctc/jobs/train_b1_lc_50k_a100.sh || echo "WARN: b1-lc50k chain submit failed"

EXPERIMENT="attn-resunet-paper-botk5-v2-lc10k-a100"
EXPERIMENT_DIR="models/experiments/${EXPERIMENT}"
SOURCE_STATS_EXP="models/experiments/attn-resunet-paper-hgh-a100"
TRAINING_H5="/home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5"
RAW_H5="/home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5"
SAD_H5="/home/jaelani/gpaw-qm9/dataset/gpaw_qm9_sad_grids_hgh_133k.h5"
TRAIN_KEYS=".tmp/paper_qm9_train_keys.json"
VAL_KEYS=".tmp/paper_qm9_val_keys.json"
TEST_KEYS=".tmp/paper_qm9_test_keys.json"

if [[ ! -f "$TRAIN_KEYS" || ! -f "$VAL_KEYS" || ! -f "$TEST_KEYS" ]]; then
  python -u scripts/prepare_paper_splits.py --datasplits-json .tmp/datasplits.json --training-h5 "$TRAINING_H5" --raw-h5 "$RAW_H5" --sad-h5 "$SAD_H5" --out-dir .tmp
fi

mkdir -p "$EXPERIMENT_DIR"
if [[ -f "$EXPERIMENT_DIR/global_stats.pt" ]]; then
  echo "Reusing existing global_stats.pt"
elif [[ -f "$SOURCE_STATS_EXP/global_stats.pt" ]]; then
  ln -s "$(realpath "$SOURCE_STATS_EXP/global_stats.pt")" "$EXPERIMENT_DIR/global_stats.pt"
  if [[ -f "$SOURCE_STATS_EXP/global_stats.json" && ! -e "$EXPERIMENT_DIR/global_stats.json" ]]; then
    ln -s "$(realpath "$SOURCE_STATS_EXP/global_stats.json")" "$EXPERIMENT_DIR/global_stats.json" || true
  fi
else
  python -u scripts/compute_global_stats.py --experiment-name "$EXPERIMENT" --training-h5 "$TRAINING_H5" --raw-h5 "$RAW_H5" --sad-h5 "$SAD_H5" --train-keys-json "$TRAIN_KEYS"
fi

python -u models/train.py \
  --experiment-name "$EXPERIMENT" \
  --training-h5 "$TRAINING_H5" --raw-h5 "$RAW_H5" --sad-h5 "$SAD_H5" \
  --train-keys-json "$TRAIN_KEYS" --val-keys-json "$VAL_KEYS" --test-keys-json "$TEST_KEYS" \
  --max-samples 10000 --allow-max-samples-override \
  --epochs 50 --batch-size 8 --num-workers 4 \
  --base-channels 64 --n-bottleneck-blocks 4 --res-block-type bottleneck --kernel-size 5 --bottleneck-ratio 4 \
  --film-dim 0 --residual --output-act identity --norm-mode scale_only --loss l1 --grad-loss-weight 0.0 \
  --norm-valence --valence-act relu --weight-decay 0.0 --lr 1e-3 --eta-min 1e-5 --warmup-epochs 5 --grad-clip 1.0 --seed 42
