#!/bin/bash
#SBATCH --job-name=hal_libero_fail
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=slurm/outputs/%j_%x.out
# Regenerate the LIBERO failure dataset with the init-state fix (PR #4): every
# task's episodes cycle through its init states, starting at 25 so the final
# closed-loop scenes (init states 0..24) stay unseen, and each frame records
# its init_state_id. The policy (xVLA by default) runs with random action
# perturbations, as the original n3puiol/libero_failures_lerobot did.
# Writes the dataset to $HF_HOME/lerobot/$FAILURE_REPO (the repo id must not
# exist there yet). PUSH=1 uploads it to the Hub. Point gate T0 and the teacher
# labels at it with FAILURE_REPO=<repo id> (10_robometer_t0.sh, 11_teacher_labels.sh).
source slurm/a100/common_libero.sh
FAILURE_REPO="${FAILURE_REPO:-local/libero_failures_v2}${SFX}"
N="${FAILURE_EPISODES:-400}"; SUITES="${FAILURE_SUITES:-libero_10,libero_spatial,libero_object,libero_goal}"
if [[ "${SMOKE:-0}" == 1 ]]; then N=4; SUITES=libero_10; fi
PUSH_ARGS=(); if [[ "${PUSH:-0}" == 1 ]]; then PUSH_ARGS=(--push_to_hub); fi
$RUN python data/libero/vla/construct_perturbed_lerobot_dataset.py \
    --repo_id "$FAILURE_REPO" --policy_path "${FAILURE_POLICY:-lerobot/xvla-libero}" \
    --n_episodes "$N" --suites "$SUITES" --init_state_offset "${FAILURE_INIT_OFFSET:-25}" \
    --device cuda "${PUSH_ARGS[@]}"
