#!/bin/bash
#SBATCH --job-name=hal_teacher
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH --array=0-1
#SBATCH --output=slurm/outputs/%A_%a_%x.out
# LIBERO: Robometer teacher labels for the value head (resumable: resubmit to
# continue). Set IMAGE_FLIP to the orientation chosen in gate T0.
# Regenerate the failure dataset first if it was built before the init-state fix (PR #4).
source slurm/a100/common.sh
: "${IMAGE_FLIP:?set IMAGE_FLIP=none or 180 from gate T0}"
REPOS=(lerobot/libero_plus n3puiol/libero_failures_lerobot)
NAMES=(libero_plus libero_failures)
i="${SLURM_ARRAY_TASK_ID:?run as an array job}"
$RUN python scripts/label_with_teacher.py dataset --repo-id "${REPOS[$i]}" \
    --image-flip "$IMAGE_FLIP" --out "labels/robometer_${NAMES[$i]}.parquet"
