#!/bin/bash
#SBATCH --job-name=hal_libero_roll
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=slurm/outputs/%j_%x.out
# LIBERO branching harness, stage 1: pi0.5 baseline episodes (seeds 9400+,
# cycling through the suite's tasks, init states from 25 on) and phase-
# stratified anchors, split train / val / test within each task.
source slurm/a100/common_libero.sh
$RUN python scripts/branching_validation.py generate --env libero --stage rollouts \
    --out_dir "$HARNESS" --checkpoint "$CKPT" --weights "$WEIGHTS" --policy_id "$POLICY_ID" \
    --num_episodes "${NUM_EPISODES:-100}" --num_anchors "${NUM_ANCHORS:-100}" \
    --init_state_offset "$HARNESS_INIT_OFFSET" "${LIBERO_ARGS[@]}" --device cuda
