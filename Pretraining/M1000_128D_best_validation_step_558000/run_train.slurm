#!/bin/bash
#SBATCH --job-name=m1000-128d-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --signal=B:USR1@180
#SBATCH --output=m1000_train_%j.log
# Add the destination account and partition as required.
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
cd "${SLURM_SUBMIT_DIR:?}"
python -B train.py "$@"
