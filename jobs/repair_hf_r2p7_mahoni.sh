#!/usr/bin/env bash
# Repair the single HF PES point whose default GPAW SCF did not converge.
# This job appends only the missing key; it never truncates the 91 valid groups.
#SBATCH --job-name=repair-hf-r2p7
#SBATCH --partition=short
#SBATCH --nodelist=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --qos=gpumaxjob1
#SBATCH --output=/home/jaelani/3d-unet-qm9-jctc/logs/%x-%j.out
#SBATCH --error=/home/jaelani/3d-unet-qm9-jctc/logs/%x-%j.err

set -euo pipefail
ROOT="/home/jaelani/3d-unet-qm9-jctc"
source /home/jaelani/miniconda3/etc/profile.d/conda.sh
conda activate 3d-unet-qm9
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export PYTHONUNBUFFERED=1
export OMPI_MCA_pml=ob1
export OMPI_MCA_btl=self,vader,tcp
export OMPI_MCA_mtl=^ofi
export UCX_TLS=self,sm,tcp
cd "${ROOT}"

python -u scripts/generate_small_molecule_gpaw_dataset.py \
  --manifest "${ROOT}/.tmp/tier1_diatomic_pes_manifest.json" \
  --out-dir "${ROOT}/.tmp/tier1_diatomic_pes_dataset" \
  --txt-dir "${ROOT}/.tmp/tier1_diatomic_pes_dataset/scf_logs" \
  --append \
  --only-key tier1_transferability_pes_hf_r2p7_bohr \
  --maxiter 1000 \
  --occupation-width 0.01 \
  --mixer-beta 0.02
