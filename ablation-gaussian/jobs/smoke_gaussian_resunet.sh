#!/bin/bash
#SBATCH --job-name=gauss-smoke-a100
#SBATCH --partition=long
#SBATCH --nodelist=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/attn-resunet-gauss-smoke-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/attn-resunet-gauss-smoke-%j.err

# Option-B Gaussian ablation smoke: verify the precomputed store against the
# paper split (train+val+test membership, on-the-fly bit-identity on a sample),
# compute 6-channel global stats from train keys only, then run 1 training
# epoch on a 300-key subsample (paper train prefix + 50 val) on 1x A100.
set -euo pipefail
ENV=/home/jaelani/miniconda3/envs/3d-unet-qm9
export PATH="$ENV/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"
export HDF5_USE_FILE_LOCKING=FALSE
cd /home/jaelani/3d-unet-qm9-jctc
mkdir -p logs .tmp

EXPERIMENT="attn-resunet-paper-botk5-gaussian-v1-a100-smoke"
TRAINING_H5="/home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5"
RAW_H5="/home/jaelani/gpaw-qm9/dataset/raw/qm9_full.h5"
SAD_H5="/home/jaelani/gpaw-qm9/dataset/gpaw_qm9_sad_grids_hgh_133k.h5"
GAUSSIAN_H5="/home/jaelani/3d-unet-qm9-jctc/ablation-gaussian/.tmp/gaussian_trainval.h5"
AB="ablation-gaussian"

if [[ ! -f "$GAUSSIAN_H5" ]]; then
  echo "FATAL: precomputed gaussian store missing at $GAUSSIAN_H5 (relay from cluster-ui first)" >&2
  exit 1
fi

# Paper key lists (same as the SAD baseline) must already exist in .tmp/.
for f in paper_qm9_train_keys.json paper_qm9_val_keys.json paper_qm9_test_keys.json; do
  if [[ ! -f ".tmp/$f" ]]; then
    echo "FATAL: missing .tmp/$f (relay from canonical project dir first)" >&2
    exit 1
  fi
done

echo "== 1/3 validate store vs paper membership (train+val, sample=512, onfly=64)"
python -u "$AB/scripts/validate_gaussian_representation.py" \
  --training-h5 "$TRAINING_H5" --raw-h5 "$RAW_H5" \
  --keys-json .tmp/paper_qm9_train_keys.json \
  --keys-json .tmp/paper_qm9_val_keys.json \
  --gaussian-h5 "$GAUSSIAN_H5" \
  --sample-size 512 --onthefly-size 64

echo "== 1b test-key sampling check (first 20 test keys present in store)"
python - <<'EOF'
import sys, h5py
sys.path.insert(0, "/home/jaelani/3d-unet-qm9-jctc/ablation-gaussian")
from models.splits import load_molecule_keys
keys = load_molecule_keys("/home/jaelani/3d-unet-qm9-jctc/.tmp/paper_qm9_test_keys.json")
with h5py.File("/home/jaelani/3d-unet-qm9-jctc/ablation-gaussian/.tmp/gaussian_trainval.h5", "r") as fg, \
     h5py.File("/home/jaelani/gpaw-qm9/dataset/gpaw_pseudo_hgh_pbe_full.h5", "r") as ft:
    missing_store = [k for k in keys[:20] if k not in fg]
    missing_tgt = [k for k in keys[:20] if k not in ft]
    print(f"test[0:20] missing_store={len(missing_store)} missing_target={len(missing_tgt)}")
    assert not missing_store and not missing_tgt
EOF

echo "== 2/3 global stats (6ch, train keys only)"
python -u "$AB/scripts/compute_global_stats.py" \
  --experiment-name "$EXPERIMENT" \
  --training-h5 "$TRAINING_H5" --raw-h5 "$RAW_H5" \
  --input-mode gaussian --gaussian-h5 "$GAUSSIAN_H5" \
  --train-keys-json .tmp/paper_qm9_train_keys.json

echo "== 3/3 1-epoch smoke train (300 train keys, 50 val keys)"
mkdir -p "$AB/.tmp/smoke"
python - <<'EOF'
import sys, json
sys.path.insert(0, "/home/jaelani/3d-unet-qm9-jctc/ablation-gaussian")
from models.splits import load_molecule_keys
keys = load_molecule_keys("/home/jaelani/3d-unet-qm9-jctc/.tmp/paper_qm9_train_keys.json")[:300]
val = load_molecule_keys("/home/jaelani/3d-unet-qm9-jctc/.tmp/paper_qm9_val_keys.json")
json.dump(keys, open("/home/jaelani/3d-unet-qm9-jctc/ablation-gaussian/.tmp/smoke/train300.json", "w"))
json.dump(val, open("/home/jaelani/3d-unet-qm9-jctc/ablation-gaussian/.tmp/smoke/val50.json", "w"))
print(f"smoke membership: train={len(keys)} val={len(val)}")
EOF

python -u "$AB/models/train.py" \
  --experiment-name "$EXPERIMENT" \
  --training-h5 "$TRAINING_H5" --raw-h5 "$RAW_H5" \
  --train-keys-json "$AB/.tmp/smoke/train300.json" \
  --val-keys-json "$AB/.tmp/smoke/val50.json" \
  --max-samples 0 \
  --input-mode gaussian \
  --gaussian-h5 "$GAUSSIAN_H5" \
  --gaussian-sigma-scale 1.0 \
  --gaussian-z-weight --gaussian-background \
  --residual --output-act identity \
  --norm-mode scale_only \
  --loss l1 --grad-loss-weight 0.0 \
  --norm-valence --valence-act relu \
  --weight-decay 0.0 \
  --base-channels 64 --n-bottleneck-blocks 4 \
  --res-block-type bottleneck --kernel-size 5 --bottleneck-ratio 4 \
  --film-dim 0 \
  --epochs 1 --batch-size 8 --num-workers 4 \
  --lr 1e-3 --eta-min 1e-5 --warmup-epochs 5 --grad-clip 1.0 --seed 42 \
  --device cuda

echo "== run_config sanity"
python - <<'EOF'
import json
cfg = json.load(open("ablation-gaussian/models/experiments/attn-resunet-paper-botk5-gaussian-v1-a100-smoke/logs/run_config.json"))
required = {"input_mode": "gaussian", "input_channels": 6, "reference_mode": "gaussian_species_sum",
            "residual": True, "norm_valence": True, "valence_act": "relu", "loss": "l1",
            "norm_mode": "scale_only", "train_samples": 300, "val_samples": 50}
for k, v in required.items():
    got = cfg.get(k)
    status = "ok" if got == v else f"MISMATCH (got {got!r})"
    print(f"  {k}={got!r} {status}")
    assert got == v, f"run_config {k}"
print("run_config OK")
EOF
echo "GAUSS-SMOKE-A100-DONE"