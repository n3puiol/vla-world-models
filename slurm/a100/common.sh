#!/bin/bash
# Shared setup for the A100 pipeline (sourced by every job in slurm/a100/).
# Every variable below can be overridden from the environment, e.g.
#   CKPT=checkpoints/other.pt sbatch slurm/a100/03_harness_eval_baseline.sh
# Cluster-specific SBATCH options (partition, account, GPU syntax) are best
# set once with sbatch's own input variables, e.g.
#   export SBATCH_PARTITION=gpu SBATCH_ACCOUNT=myproject
# or on the command line: sbatch --gres=gpu:a100:1 ...

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(git rev-parse --show-toplevel)}"

# Environment: uv project venv (.venv), synced once by 00_setup.sh.
# Set ENV_SETUP to replace this (e.g. "module load cuda/12.8").
if [[ -n "${ENV_SETUP:-}" ]]; then eval "$ENV_SETUP"; fi
export UV_FROZEN=1              # never re-resolve on a compute node
RUN="${RUN:-uv run --frozen}"

export TQDM_DISABLE=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export HF_HUB_DISABLE_TELEMETRY=1
# Put the Hugging Face cache on a shared filesystem with room for ~30 GB
# (pi0.5 ~7.5 GB, Robometer-4B ~9 GB, datasets).
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"

# Experiment inputs (PushT, 384/32 world model, as in slurm/closed_loop_eval.sh)
CKPT="${CKPT:-checkpoints/predictor_pusht_384_32_2026-06-11/checkpoint_50000.pt}"
# raw = the weights the existing reward calibration (EMB) was computed with.
# Keep raw everywhere unless you recalibrate with --weights auto.
WEIGHTS="${WEIGHTS:-raw}"
EMB="${EMB:-embeddings/pusht_env_384_32}"
HARNESS="${HARNESS:-eval_output/branching/pusht_384_32}"
HEADS="${HEADS:-outputs/value_head/pusht_384_32}"
CLOSED="${CLOSED:-eval_output/closed_loop/value_head_384_32}"

# SMOKE=1: a tiny end-to-end run (minutes, not hours) into separate *_smoke
# directories, to catch cluster problems (driver, EGL, quotas, paths) before
# the full submission. Its numbers mean nothing.
if [[ "${SMOKE:-0}" == 1 ]]; then
    HARNESS="${HARNESS}_smoke"; HEADS="${HEADS}_smoke"; CLOSED="${CLOSED}_smoke"
    export NUM_EPISODES="${NUM_EPISODES:-6}" NUM_ANCHORS="${NUM_ANCHORS:-6}" PROBES="${PROBES:-1}"
    export CL_EPISODES="${CL_EPISODES:-3}"
    export HEAD_OVERRIDES="${HEAD_OVERRIDES:-ensemble.size=2}"
    echo "[a100] SMOKE run: $NUM_EPISODES episodes, $NUM_ANCHORS anchors, $CL_EPISODES closed-loop episodes"
fi

case "$WEIGHTS" in raw) USE_EMA=false ;; ema) USE_EMA=true ;; *) USE_EMA=null ;; esac

mkdir -p slurm/outputs
echo "[a100] $(hostname) job=${SLURM_JOB_ID:-local} task=${SLURM_ARRAY_TASK_ID:-} git=$(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true
