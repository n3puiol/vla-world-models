#!/bin/bash
#SBATCH --job-name=hal_robometer_t0
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=slurm/outputs/%j_%x.out
# LIBERO: Robometer-4B gate T0 on real episodes (successes vs failures, both
# image orientations). Downloads Robometer-4B (~9 GB) on first use.
# Choose the orientation with the higher AUROC for every later Robometer run.
# FAILURE_REPO=<repo id> reads a regenerated failure dataset (21_libero_failure_dataset.sh).
source slurm/a100/common.sh
$RUN python scripts/robometer_real_frame_gate.py t0 \
    --success-repo lerobot/libero_10_image --failure-repo "${FAILURE_REPO:-n3puiol/libero_failures_lerobot}" \
    --n-episodes "${N_EPISODES:-100}" --image-flip both --out outputs/robometer_gate/t0
