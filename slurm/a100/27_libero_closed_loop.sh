#!/bin/bash
#SBATCH --job-name=hal_libero_cl
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:a100:1
#SBATCH --array=0-6
#SBATCH --output=slurm/outputs/%A_%a_%x.out
# Closed-loop LIBERO with pi0.5 and the selected value head, one condition per task.
# PHASE=tune (default): seeds 5000+, init states 25..49 (25 per task on 10 tasks).
# PHASE=final: seeds 1000+, init states 0..24, run ONCE after every setting is frozen.
# Extra args for every task go in CL_ARGS, e.g. CL_ARGS="--theta 0.6 --accept_margin 0.02".
source slurm/a100/common_libero.sh
CONDS=(baseline null_refine refine policy_best_of_n random_perturb resample oracle_best_of_n)
COND="${CONDS[${SLURM_ARRAY_TASK_ID:?run as an array job}]}"
case "${PHASE:-tune}" in
    tune)  SEED_BASE=5000; OFFSET=25 ;;
    final) SEED_BASE=1000; OFFSET=0 ;;
    *) echo "PHASE must be tune or final"; exit 1 ;;
esac
N="${CL_EPISODES:-250}"
# shellcheck disable=SC2086
$RUN python scripts/libero_closed_loop.py --condition "$COND" \
    --num_episodes "$N" --seed_base "$SEED_BASE" --init_state_offset "$OFFSET" "${LIBERO_ARGS[@]}" \
    --policy_id "$POLICY_ID" --checkpoint "$CKPT" --weights "$WEIGHTS" \
    --reward value_head --value_head "$HEADS/selected/value_head.pt" \
    --label "${COND}_${PHASE:-tune}" --device cuda \
    --output_dir "$CLOSED/${PHASE:-tune}/$COND" ${CL_ARGS:-}
