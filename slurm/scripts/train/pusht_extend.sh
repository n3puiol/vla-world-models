#!/bin/bash

#SBATCH --time=10:00:00
#SBATCH --cpus-per-task=16
#SBATCH --ntasks=1
#SBATCH --mem=256G
#SBATCH --job-name=hal_pusht_ext
#SBATCH --output=slurm/outputs/%j_%x.out
#SBATCH --gpus-per-node=rtx_pro_6000:1

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hal

# Navigate to project root
cd "${SLURM_SUBMIT_DIR:-.}" || exit

export TQDM_DISABLE=1

# Extend the 100k PushT run to 200k steps. resume=true + reset_step=false keeps
# the step/optimizer/EMA/scheduler state, so the cosine scheduler resumes from
# its restored state (LR ramps back up from min_lr as a cosine warm-restart).
accelerate launch --num_processes=1 --mixed_precision=bf16 scripts/train.py --config-name=pusht \
    training.num_train_steps=200000 \
    training.resume=true \
    training.reset_step=false \
    training.resume_checkpoint="./checkpoints/predictor_pusht_384_32_2026-06-14/checkpoint_100000.pt"
