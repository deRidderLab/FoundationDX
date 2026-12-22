#!/usr/bin/env bash
#SBATCH --job-name=fdx-probe-score
#SBATCH --partition=gpu
#SBATCH --gres=gpu:7g.79gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: sbatch --array=0-N worker.sbatch RUN_OUTPUT" >&2
    exit 2
fi

cd -- "${SLURM_SUBMIT_DIR:?Submit from the workspace root}"
run_output=$1
if [[ ! -f "$run_output/plan.json" ]]; then
    echo "Scoring plan missing: $run_output/plan.json" >&2
    exit 2
fi

export MPLCONFIGDIR="$run_output/.cache/matplotlib"
export XDG_CACHE_HOME="$run_output/.cache/xdg"
export PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export JOBLIB_MULTIPROCESSING=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4

echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset}"
exec "${SCORING_PYTHON:-python}" -B probes/score.py score \
    --output "$run_output" --index "${SLURM_ARRAY_TASK_ID:?An array index is required}" --device cuda
