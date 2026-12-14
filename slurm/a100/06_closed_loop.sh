#!/bin/bash
#SBATCH --job-name=hal_cl_head
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH --array=0-6
#SBATCH --output=slurm/outputs/%A_%a_%x.out
# Closed-loop PushT with the selected value head, one condition per task.
# PHASE=tune (default): seeds 5000-5199, for setting theta / accept_margin.
# PHASE=final: seeds 1000-1299, run ONCE after every hyperparameter is frozen.
# Extra args for every task go in CL_ARGS, e.g. CL_ARGS="--theta 0.6 --accept_margin 0.02".
source slurm/a100/common.sh
CONDS=(baseline null_refine refine policy_best_of_n random_perturb resample oracle_best_of_n)
COND="${CONDS[${SLURM_ARRAY_TASK_ID:?run as an array job}]}"
case "${PHASE:-tune}" in
    tune)  SEED_BASE=5000; N=200 ;;
    final) SEED_BASE=1000; N=300 ;;
    *) echo "PHASE must be tune or final"; exit 1 ;;
esac
N="${CL_EPISODES:-$N}"
REWARD_ARGS=(--reward value_head --value_head "$HEADS/selected/value_head.pt")
$RUN python scripts/closed_loop_eval.py --condition "$COND" \
    --num_episodes "$N" --seed_base "$SEED_BASE" \
    --checkpoint "$CKPT" --weights "$WEIGHTS" "${REWARD_ARGS[@]}" \
    --label "${COND}_${PHASE:-tune}" \
    --output_dir "$CLOSED/${PHASE:-tune}/$COND" ${CL_ARGS:-}
