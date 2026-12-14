#!/bin/bash
# Submit recalibration, then every closed-loop condition as dependent jobs.
#
# Usage: CKPT_STEP=<step> bash slurm/submit_closed_loop_768.sh [condition ...]
# Default conditions: the main comparison plus the controls.
set -euo pipefail

: "${CKPT_STEP:?set CKPT_STEP to the pinned checkpoint step}"
export CKPT_STEP

CONDITIONS=("$@")
if [ ${#CONDITIONS[@]} -eq 0 ]; then
    CONDITIONS=(baseline refine best_of_n null_refine random_perturb resample policy_best_of_n oracle_best_of_n)
fi

RECAL=$(sbatch --parsable slurm/recalibrate_reward_768.sh)
echo "recalibration job: $RECAL"
for c in "${CONDITIONS[@]}"; do
    EXTRA=()
    if [ "$c" = "refine" ] || [ "$c" = "oracle_best_of_n" ]; then
        EXTRA=(--log_realized)
    fi
    JOB=$(sbatch --parsable --dependency=afterok:"$RECAL" slurm/closed_loop_eval_768.sh "$c" ${EXTRA[@]+"${EXTRA[@]}"})
    echo "$c: $JOB"
done
