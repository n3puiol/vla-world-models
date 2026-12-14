#!/bin/bash
#SBATCH --job-name=hal_calib
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=slurm/outputs/%j_%x.out
# Calibrate the old reward (GlobalLatentReward) for the v2 world model: goal
# and start embeddings from 50 baseline rollouts (seeds disjoint from every
# evaluation), then an affine fit to coverage. Only the baseline gate table
# (03) uses it; the value head does not. "GATE FAILED" in the log means the old
# reward correlates poorly with coverage under this model, which is a result,
# not an error.
source slurm/a100/common.sh
# shellcheck disable=SC2086
$RUN python scripts/recalibrate_reward_env.py --checkpoint "$CKPT" --weights "$WEIGHTS" \
    --output_dir "$EMB" --device cuda ${CALIB_ARGS:-}
