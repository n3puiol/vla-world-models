#!/bin/bash
# Submit the PushT reward pipeline as one dependency chain:
#   harness rollouts -> harness branch (4 shards) -> baseline gate table
#                                              \-> head sweep (14) -> select + test gates -> closed loop (tune)
# Usage (from the repo root, after 00_setup.sh):  bash slurm/a100/submit_pushT_pipeline.sh
# Extra sbatch options (partition, account, GPU syntax) go in SBATCH_* variables or SB_OPTS.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
SB="sbatch --parsable ${SB_OPTS:-}"
r=$($SB slurm/a100/02a_harness_rollouts.sh)
b=$($SB --dependency=afterok:$r slurm/a100/02b_harness_branch.sh)
e=$($SB --dependency=afterok:$b slurm/a100/03_harness_eval_baseline.sh)
s=$($SB --dependency=afterok:$b slurm/a100/04_head_sweep.sh)
h=$($SB --dependency=afterok:$s slurm/a100/05_head_select.sh)
c=$($SB --dependency=afterok:$h slurm/a100/06_closed_loop.sh)
a=$($SB --dependency=afterany:$c slurm/a100/07_closed_loop_analyze.sh)
echo "rollouts=$r branch=$b baseline_gates=$e sweep=$s select=$h closed_loop=$c analyze=$a"
