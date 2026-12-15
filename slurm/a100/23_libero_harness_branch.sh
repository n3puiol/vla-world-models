#!/bin/bash
#SBATCH --job-name=hal_libero_branch
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100:1
#SBATCH --array=0-3
#SBATCH --output=slurm/outputs/%A_%a_%x.out
# LIBERO branching harness, stage 2: at every anchor, 16 candidate chunks (pi0.5
# samples, knot perturbations, hold, reverse) run in the simulator, each
# continued 3 times by pi0.5 to the end of the episode, and dreamed 4 times by
# the world model (with V-JEPA features). Sharded over the array, anchors of
# one task together (one pool of LIBERO envs per task). Resumable. The task that
# finds every anchor done writes candidates.parquet; resubmit one task
# (sbatch --array=0 ...) if it is missing after all tasks finish.
source slurm/a100/common_libero.sh
NUM_SHARDS="${NUM_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-4}}"
$RUN python scripts/branching_validation.py generate --env libero --stage branch \
    --out_dir "$HARNESS" --checkpoint "$CKPT" --weights "$WEIGHTS" --policy_id "$POLICY_ID" \
    --num_episodes "${NUM_EPISODES:-100}" --num_anchors "${NUM_ANCHORS:-100}" \
    --init_state_offset "$HARNESS_INIT_OFFSET" "${LIBERO_ARGS[@]}" \
    --shard_index "${SLURM_ARRAY_TASK_ID:-0}" --num_shards "$NUM_SHARDS" --device cuda
