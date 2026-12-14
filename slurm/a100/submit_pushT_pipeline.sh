#!/bin/bash
# Submit the PushT reward pipeline as one dependency chain:
#   world model v2 -> reward calibration -------------------------------\
#                  -> harness rollouts -> harness branch (4 shards) -> baseline gate table
#                                                   \-> head sweep (14) -> select + test gates -> closed loop (tune)
# Usage (from the repo root, after 00_setup.sh):  bash slurm/a100/submit_pushT_pipeline.sh
# Extra sbatch options (partition, account, GPU syntax) go in SBATCH_* variables or SB_OPTS.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
SB="sbatch --parsable ${SB_OPTS:-}"
# SMOKE=1 bash slurm/a100/submit_pushT_pipeline.sh: one shard, 2 sweep configs, 3 closed-loop conditions
if [[ "${SMOKE:-0}" == 1 ]]; then
    export SMOKE
    BRANCH_ARR="--array=0"; SWEEP_ARR="--array=4,13"; CL_ARR="--array=0-2"; TIME="--time=01:00:00"
else
    BRANCH_ARR=""; SWEEP_ARR=""; CL_ARR=""; TIME=""
fi
# The world model first, unless it is already trained (SKIP_WM=1, or best.json
# exists and RETRAIN_WM is unset)
source slurm/a100/common.sh >/dev/null
dep=""
w="(skipped)"
if [[ "${SKIP_WM:-0}" != 1 && ( ! -f "$WM_DIR/best.json" || -n "${RETRAIN_WM:-}" ) ]]; then
    w=$($SB $TIME slurm/a100/00b_train_world_model.sh)
    dep="--dependency=afterok:$w"
fi
r=$($SB $TIME $dep slurm/a100/02a_harness_rollouts.sh)
k=$($SB $TIME $dep slurm/a100/02c_reward_calibration.sh)
b=$($SB $TIME $BRANCH_ARR --dependency=afterok:$r slurm/a100/02b_harness_branch.sh)
e=$($SB $TIME --dependency=afterok:$b:$k slurm/a100/03_harness_eval_baseline.sh)
s=$($SB $TIME $SWEEP_ARR --dependency=afterok:$b slurm/a100/04_head_sweep.sh)
h=$($SB $TIME --dependency=afterok:$s slurm/a100/05_head_select.sh)
c=$($SB $TIME $CL_ARR --dependency=afterok:$h slurm/a100/06_closed_loop.sh)
a=$($SB --dependency=afterany:$c slurm/a100/07_closed_loop_analyze.sh)
echo "world_model=$w calibration=$k rollouts=$r branch=$b baseline_gates=$e sweep=$s select=$h closed_loop=$c analyze=$a"
