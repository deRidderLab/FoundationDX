#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT="$(pwd -P)"
STAGE="${1:?Missing mutation stage}"
shift
test -f "$RUN_ROOT/config/run_config.json"
JOB_TAG="${SLURM_JOB_ID:?Run the benchmark on Slurm}/${SLURM_ARRAY_TASK_ID:-0}"

export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 FIG2_TORCH_THREADS=1
export MPLBACKEND=Agg
export XDG_CACHE_HOME="$RUN_ROOT/cache/runtime/$JOB_TAG"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" TORCH_HOME="$XDG_CACHE_HOME/torch"
export TMPDIR="$XDG_CACHE_HOME/tmp" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"
mkdir -p "$MPLCONFIGDIR" "$TORCH_HOME" "$TMPDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
unset PYTHONPATH
PYTHON_BIN="${M1000_MUTATION_PYTHON:-python}"

echo "stage=$STAGE job=$JOB_TAG CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
case "$STAGE" in
  prepare) exec "$PYTHON_BIN" -B scripts/prepare.py "$@" ;;
  smoke)
    "$PYTHON_BIN" -B scripts/smoke_gpu.py
    "$PYTHON_BIN" -B assets/m1000_558000/smoke_test.py --device cuda
    exec "$PYTHON_BIN" -B tests/test_regression.py
    ;;
  embed) exec "$PYTHON_BIN" -B scripts/embed_m1000.py --index "${SLURM_ARRAY_TASK_ID:?Missing cancer array index}" ;;
  fit) exec "$PYTHON_BIN" -B scripts/fit_m1000.py --index "${SLURM_ARRAY_TASK_ID:?Missing task array index}" ;;
  collect) exec "$PYTHON_BIN" -B scripts/release.py ;;
  verify) exec "$PYTHON_BIN" -B scripts/release.py --verify-only ;;
  reproduce) exec "$PYTHON_BIN" -B scripts/reproduce_baseline.py "$@" ;;
  *) echo "Unknown mutation stage $STAGE" >&2; exit 2 ;;
esac
