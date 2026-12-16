#!/bin/bash
#SBATCH --job-name=hal_harness_branch
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH --array=0-3
#SBATCH --output=slurm/outputs/%A_%a_%x.out
# Branching harness, stage 2: branch every anchor (16 candidates, simulator
# outcomes, 4 dream draws), sharded over the array. Resumable: rerun any task.
# The task that finds every anchor done writes candidates.parquet; if it is
# missing after all tasks finish, resubmit one task (sbatch --array=0 ...).
source slurm/a100/common.sh
NUM_SHARDS="${NUM_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-4}}"
$RUN python scripts/branching_validation.py generate --stage branch \
    --out_dir "$HARNESS" --checkpoint "$CKPT" --weights "$WEIGHTS" \
    --num_episodes "${NUM_EPISODES:-80}" --num_anchors "${NUM_ANCHORS:-200}" \
    --continuations "${CONTINUATIONS:-3}" \
    --shard_index "${SLURM_ARRAY_TASK_ID:-0}" --num_shards "$NUM_SHARDS" --device cuda
