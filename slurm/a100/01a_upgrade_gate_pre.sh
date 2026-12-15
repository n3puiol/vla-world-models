#!/bin/bash
#SBATCH --job-name=hal_gate_pre
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=slurm/outputs/%j_%x.out
# Phase 0.2: diffusion_pusht baseline on seeds 5000-5099 with the PRE-upgrade
# code (lerobot 0.4.3, torch 2.7), in its own worktree and environment.
# Skip if eval_output/upgrade_gate/pre_upgrade/results.json already exists.
source slurm/a100/common.sh

PRE_SHA="${PRE_SHA:-e829f44}"           # integration branch just before PR #1 (lerobot upgrade)
REPO="$PWD"
WT="${PRE_WORKTREE:-$REPO/../hal-pre-upgrade}"
if [[ ! -d "$WT" ]]; then
    git worktree add --detach "$WT" "$PRE_SHA"
    git clone --depth 1 --branch v0.4.3 https://github.com/huggingface/lerobot.git "$WT/lerobot"
fi
cd "$WT"
# The pre-upgrade lock is stale (it has no gym-pusht), so re-resolve: common.sh's
# UV_FROZEN=1 would install the stale lock as is.
env -u UV_FROZEN uv sync
uv run --no-sync python scripts/closed_loop_eval.py --condition baseline --seed_base 5000 --num_episodes 100 \
    --label pre_upgrade --output_dir "$REPO/eval_output/upgrade_gate/pre_upgrade"
