#!/bin/bash
# Shared setup for the A100 pipeline (sourced by every job in slurm/a100/).
# Every variable below can be overridden from the environment, e.g.
#   WEIGHTS=raw sbatch slurm/a100/03_harness_eval_baseline.sh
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
# HF_HOME also moves the login token to $HF_HOME/token. Without one there, use
# the usual `hf auth login` token, or gated repos (pi0.5's PaliGemma tokenizer) fail with 401.
if [[ -z "${HF_TOKEN:-}" && -z "${HF_TOKEN_PATH:-}" && ! -f "$HF_HOME/token" \
      && -f "$HOME/.cache/huggingface/token" ]]; then
    export HF_TOKEN_PATH="$HOME/.cache/huggingface/token"
fi

# SMOKE=1: a tiny end-to-end run (minutes, not hours) into separate *_smoke
# directories, to catch cluster problems (driver, EGL, quotas, paths) before
# the full submission. Its numbers mean nothing.
SFX=""
if [[ "${SMOKE:-0}" == 1 ]]; then
    SFX="_smoke"
    export NUM_EPISODES="${NUM_EPISODES:-6}" NUM_ANCHORS="${NUM_ANCHORS:-6}" PROBES="${PROBES:-1}"
    export CL_EPISODES="${CL_EPISODES:-3}"
    export HEAD_OVERRIDES="${HEAD_OVERRIDES:-ensemble.size=2}"
    export CALIB_ARGS="${CALIB_ARGS:---episodes 6 --holdout 2 --goal_threshold 0.2}"
    echo "[a100] SMOKE run: $NUM_EPISODES episodes, $NUM_ANCHORS anchors, $CL_EPISODES closed-loop episodes"
fi

# World model: the PushT v2 model (configs/pusht_v2.yaml at the 384/8 size),
# trained by 00b_train_world_model.sh. CKPT defaults to the checkpoint with the
# best validation loss (best.json, written by scripts/train.py).
WM_EXP="${WM_EXP:-predictor_pusht_v2_384}${SFX}"
WM_DIR="${WM_DIR:-checkpoints/$WM_EXP}"
if [[ -z "${CKPT:-}" ]]; then
    if [[ -f "$WM_DIR/best.json" ]]; then
        CKPT="$WM_DIR/$(sed -n 's/.*"checkpoint": *"\([^"]*\)".*/\1/p' "$WM_DIR/best.json")"
    else
        CKPT="$WM_DIR/checkpoint_latest.pt"
    fi
fi
# EMA weights by default. Every stage (calibration, harness, value head,
# closed loop) must use the same weights: a value head or a calibration
# refuses to load against other weights.
WEIGHTS="${WEIGHTS:-ema}"
TAG="${TAG:-pusht_v2_384}${SFX}"
EMB="${EMB:-embeddings/${TAG}}"                 # GlobalLatentReward calibration (02c)
HARNESS="${HARNESS:-eval_output/branching/${TAG}}"
HEADS="${HEADS:-outputs/value_head/${TAG}}"
CLOSED="${CLOSED:-eval_output/closed_loop/value_head_${TAG}}"

case "$WEIGHTS" in raw) USE_EMA=false ;; ema) USE_EMA=true ;; *) USE_EMA=null ;; esac

mkdir -p slurm/outputs
echo "[a100] $(hostname) job=${SLURM_JOB_ID:-local} task=${SLURM_ARRAY_TASK_ID:-} git=$(git rev-parse --short HEAD)"
echo "[a100] CKPT=$CKPT WEIGHTS=$WEIGHTS"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true
