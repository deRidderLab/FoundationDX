#!/bin/bash
#SBATCH --job-name=m1000-128d-encode
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=m1000_encode_%j.log
# Add your destination HPC's account and GPU partition directives above.
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
cd "${SLURM_SUBMIT_DIR:?}"
# Activate your destination Python environment before sbatch, or add its
# activation here. No paths or account names from the source HPC are needed.
python -B extract_embeddings.py "$@"
