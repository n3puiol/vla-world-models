#!/bin/bash

#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --job-name=hal_recal_768
#SBATCH --output=slurm/outputs/%j_%x.out
#SBATCH --gpus-per-node=1

# Recalibrate the reward anchors for the pinned 768 checkpoint. Runs as its own
# job; the evaluation jobs depend on it (see slurm/submit_closed_loop_768.sh).
# recalibrate_reward_env.py writes every file atomically and calibration.json
# last, with provenance (checkpoint, weights, state-dict hash).
#
# Usage: CKPT_STEP=<step> sbatch slurm/recalibrate_reward_768.sh [extra args...]

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hal

cd "${SLURM_SUBMIT_DIR:-.}" || exit

CKPT_STEP="${CKPT_STEP:?set CKPT_STEP to the pinned checkpoint step (never checkpoint_latest.pt)}"
CHECKPOINT="checkpoints/predictor_pusht_768_best/checkpoint_${CKPT_STEP}.pt"
EMBEDDINGS_DIR="${EMBEDDINGS_DIR:-embeddings/pusht_env_768_step${CKPT_STEP}}"
WEIGHTS="${WEIGHTS:-auto}"

export TQDM_DISABLE=1

python scripts/recalibrate_reward_env.py \
    --checkpoint "$CHECKPOINT" \
    --weights "$WEIGHTS" \
    --output_dir "$EMBEDDINGS_DIR" \
    --episodes 50 \
    --holdout 10 \
    "$@"
