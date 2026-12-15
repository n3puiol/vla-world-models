#!/bin/bash
# Submit the LIBERO reward pipeline as one dependency chain:
#   world model v2 -> harness rollouts -> harness branch (4 shards) -> head sweep (6) -> select + test gates
#                                                       \-> Robometer T1 (if IMAGE_FLIP is set)       -> closed loop (tune) -> analyze
# Usage (from the repo root, after 00_setup.sh):  bash slurm/a100/submit_libero_pipeline.sh
# REGEN_FAILURES=1 also submits the failure-dataset regeneration (independent of the chain).
# Extra sbatch options (partition, account, GPU syntax) go in SBATCH_* variables or SB_OPTS.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
SB="sbatch --parsable ${SB_OPTS:-}"
# SMOKE=1: 2 tasks, short episodes, one shard, 2 sweep configs, 3 closed-loop conditions
if [[ "${SMOKE:-0}" == 1 ]]; then
    export SMOKE
    BRANCH_ARR="--array=0"; SWEEP_ARR="--array=0,3"; CL_ARR="--array=0-2"; TIME="--time=02:00:00"
else
    BRANCH_ARR=""; SWEEP_ARR=""; CL_ARR=""; TIME=""
fi
source slurm/a100/common_libero.sh >/dev/null
dep=""
w="(skipped)"
if [[ "${SKIP_WM:-0}" != 1 && ( ! -f "$WM_DIR/best.json" || -n "${RETRAIN_WM:-}" ) ]]; then
    w=$($SB $TIME slurm/a100/20_libero_train_world_model.sh)
    dep="--dependency=afterok:$w"
fi
f="(skipped)"
if [[ "${REGEN_FAILURES:-0}" == 1 ]]; then f=$($SB $TIME slurm/a100/21_libero_failure_dataset.sh); fi
r=$($SB $TIME $dep slurm/a100/22_libero_harness_rollouts.sh)
b=$($SB $TIME $BRANCH_ARR --dependency=afterok:$r slurm/a100/23_libero_harness_branch.sh)
t="(skipped: set IMAGE_FLIP)"
if [[ -n "${IMAGE_FLIP:-}" ]]; then t=$($SB $TIME --dependency=afterok:$b slurm/a100/24_libero_robometer_t1.sh); fi
s=$($SB $TIME $SWEEP_ARR --dependency=afterok:$b slurm/a100/25_libero_head_sweep.sh)
h=$($SB $TIME --dependency=afterok:$s slurm/a100/26_libero_head_select.sh)
c=$($SB $TIME $CL_ARR --dependency=afterok:$h slurm/a100/27_libero_closed_loop.sh)
a=$($SB --dependency=afterany:$c slurm/a100/28_libero_closed_loop_analyze.sh)
echo "world_model=$w failures=$f rollouts=$r branch=$b robometer_t1=$t sweep=$s select=$h closed_loop=$c analyze=$a"
