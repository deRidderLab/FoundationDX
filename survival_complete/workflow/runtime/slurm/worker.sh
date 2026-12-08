#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="${M1000_COMPLETE_ROOT:?Use workflow/benchmark.py}"
STAGE="${1:?Missing stage}"
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export SURVIVAL_EXTENDED_TORCH_THREADS=1 FIG2_TORCH_THREADS=1 FIG3_TORCH_THREADS=1 BRCA_EXTERNAL_TORCH_THREADS=1
export MPLBACKEND=Agg TOKENIZERS_PARALLELISM=false XLA_PYTHON_CLIENT_PREALLOCATE=false
export XDG_CACHE_HOME="$TASK_ROOT/cache/${SLURM_JOB_ID:?}/${SLURM_ARRAY_TASK_ID:-0}"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" TORCH_HOME="$XDG_CACHE_HOME/torch"
export HF_HOME="$XDG_CACHE_HOME/huggingface" HUGGINGFACE_HUB_CACHE="$XDG_CACHE_HOME/huggingface/hub"
export TMPDIR="$XDG_CACHE_HOME/tmp" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" JAX_COMPILATION_CACHE_DIR="$XDG_CACHE_HOME/jax"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"
export CUPY_CACHE_DIR="$XDG_CACHE_HOME/cupy"
mkdir -p "$MPLCONFIGDIR" "$TORCH_HOME" "$HF_HOME" "$TMPDIR" "$CUDA_CACHE_PATH" "$NUMBA_CACHE_DIR"
mkdir -p "$JAX_COMPILATION_CACHE_DIR" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$CUPY_CACHE_DIR"
export PYTHONPATH="$TASK_ROOT${PYTHONPATH:+:$PYTHONPATH}"
PYTHON_BIN="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["python"])' "$TASK_ROOT/config/run.json")"
cd "$TASK_ROOT"
echo "stage=$STAGE profile=${M1000_GPU_PROFILE:-cpu} job=$SLURM_JOB_ID array=${SLURM_ARRAY_TASK_ID:-none} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
case "$STAGE" in
  prepare) exec "$PYTHON_BIN" -B scripts/prepare.py ;;
  combat) exec "$PYTHON_BIN" -B scripts/prepare_combat.py --index "${SLURM_ARRAY_TASK_ID:?}" ;;
  smoke) exec "$PYTHON_BIN" -B scripts/smoke.py --profile "${M1000_GPU_PROFILE:?Missing GPU resource profile}" ;;
  gpu) exec "$PYTHON_BIN" -B scripts/run_job.py --index "${SLURM_ARRAY_TASK_ID:?}" ;;
  raw) exec "$PYTHON_BIN" -B scripts/run_glmnet_job.py --index "${SLURM_ARRAY_TASK_ID:?}" ;;
  collect) exec "$PYTHON_BIN" -B scripts/collect.py ;;
  coxnet_prepare) exec "$PYTHON_BIN" -B scripts/run_coxnet.py prepare ;;
  coxnet_fit) exec "$PYTHON_BIN" -B scripts/run_coxnet.py fit --index "${SLURM_ARRAY_TASK_ID:?}" ;;
  coxnet_collect) exec "$PYTHON_BIN" -B scripts/collect_coxnet.py ;;
  projection_prepare) exec "$PYTHON_BIN" -B scripts/run_random_projection.py prepare ;;
  projection_fit) exec "$PYTHON_BIN" -B scripts/run_random_projection.py fit --index "${SLURM_ARRAY_TASK_ID:?}" ;;
  projection_collect) exec "$PYTHON_BIN" -B scripts/collect_random_projection.py ;;
  *) echo "Unknown stage: $STAGE" >&2; exit 2 ;;
esac
