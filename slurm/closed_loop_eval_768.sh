#!/bin/bash

#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --job-name=hal_cl_768
#SBATCH --output=slurm/outputs/%j_%x.out
#SBATCH --gpus-per-node=1

# Usage: CKPT_STEP=<step> sbatch [--dependency=afterok:<recal_job>] \
#            slurm/closed_loop_eval_768.sh <condition> [extra args...]
#   condition: baseline | refine | best_of_n | null_refine | random_perturb |
#              resample | policy_best_of_n | oracle_best_of_n
#
# The reward embeddings are produced by a separate job
# (slurm/recalibrate_reward_768.sh); slurm/submit_closed_loop_768.sh submits
# it and makes every evaluation job depend on it with --dependency=afterok.
# This script never recalibrates, so concurrent jobs cannot race on
# calibration.json.

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hal

cd "${SLURM_SUBMIT_DIR:-.}" || exit

CONDITION="${1:?usage: CKPT_STEP=<step> sbatch slurm/closed_loop_eval_768.sh <condition> [extra args]}"
shift

# Pinned checkpoint: checkpoint_latest.pt is a symlink that moves while the
# resumable training continues
CKPT_STEP="${CKPT_STEP:?set CKPT_STEP to the pinned checkpoint step (never checkpoint_latest.pt)}"
CHECKPOINT="checkpoints/predictor_pusht_768_best/checkpoint_${CKPT_STEP}.pt"
EMBEDDINGS_DIR="${EMBEDDINGS_DIR:-embeddings/pusht_env_768_step${CKPT_STEP}}"
WEIGHTS="${WEIGHTS:-auto}"
SEED_BASE="${SEED_BASE:-1000}"
OUT_ROOT="${OUT_ROOT:-eval_output/closed_loop/768_step${CKPT_STEP}}"

if [ "$CONDITION" != "baseline" ] && [ ! -f "$EMBEDDINGS_DIR/calibration.json" ]; then
    echo "[error] $EMBEDDINGS_DIR/calibration.json missing; run slurm/recalibrate_reward_768.sh first" >&2
    exit 1
fi

export TQDM_DISABLE=1

python scripts/closed_loop_eval.py \
    --condition "$CONDITION" \
    --num_episodes 300 \
    --seed_base "$SEED_BASE" \
    --checkpoint "$CHECKPOINT" \
    --weights "$WEIGHTS" \
    --embeddings_dir "$EMBEDDINGS_DIR" \
    --accept_margin 0.09 \
    --cooldown_chunks 4 \
    --output_dir "$OUT_ROOT/$CONDITION" \
    "$@"
