#!/bin/bash

#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --job-name=hal_full_eval_droid
#SBATCH --output=slurm/outputs/%j_%x.out
#SBATCH --partition=gpumedium
#SBATCH --gpus-per-node=1

# Usage: sbatch slurm/full_eval_droid.sh [extra args...]

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hal

cd "${SLURM_SUBMIT_DIR:-.}" || exit

export TQDM_DISABLE=1
export PYTHONUNBUFFERED=1

python scripts/full_eval.py \
    --checkpoint checkpoints/predictor_droid_1024_16_2026-07-01/checkpoint_latest.pt \
    --repo_id lerobot/droid_1.0.1 \
    --image_key observation.images.exterior_1_left \
    --action_key action \
    --num_eval_samples 100 \
    --num_rollouts 5 \
    --horizon 15 \
    --horizon_skip 3 \
    --output_dir eval_output/full_eval/predictor_droid_1024_16_2026-07-01 \
    "$@"
