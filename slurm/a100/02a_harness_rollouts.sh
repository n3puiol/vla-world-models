#!/bin/bash
#SBATCH --job-name=hal_harness_roll
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=slurm/outputs/%j_%x.out
# Branching harness, stage 1: 80 baseline episodes (seeds 9400-9479) and 200
# anchors. Writes meta.json with the generation fingerprint. CONTINUATIONS
# (default 3) sets the policy continuations per candidate behind G_out; set the
# same value for 02b, and use a new HARNESS directory when changing it.
source slurm/a100/common.sh
$RUN python scripts/branching_validation.py generate --stage rollouts \
    --out_dir "$HARNESS" --checkpoint "$CKPT" --weights "$WEIGHTS" \
    --num_episodes "${NUM_EPISODES:-80}" --num_anchors "${NUM_ANCHORS:-200}" \
    --continuations "${CONTINUATIONS:-3}" --device cuda
