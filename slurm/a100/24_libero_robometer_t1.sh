#!/bin/bash
#SBATCH --job-name=hal_robometer_t1
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=slurm/outputs/%j_%x.out
# Robometer gate T1: within-anchor ranking of the real branched LIBERO futures
# (the harness's real_frames) against G_out, on the test anchors. Set
# IMAGE_FLIP to the orientation gate T0 chose (10_robometer_t0.sh). The harness
# frames use lerobot's orientation (rotated 180 degrees from the raw render),
# the same as the LIBERO datasets gate T0 reads.
source slurm/a100/common_libero.sh
: "${IMAGE_FLIP:?set IMAGE_FLIP=none or 180 from gate T0}"
test -f "$HARNESS/candidates.parquet" || { echo "missing $HARNESS/candidates.parquet: rerun 23 with --array=0"; exit 1; }
$RUN python scripts/robometer_real_frame_gate.py t1 --branching-dir "$HARNESS" --split test \
    --image-flip "$IMAGE_FLIP" --out "outputs/robometer_gate/t1_${TAG}"
