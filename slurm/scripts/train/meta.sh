#!/bin/bash

#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=32
#SBATCH --ntasks=1
#SBATCH --mem=512G
#SBATCH --job-name=hal_meta
#SBATCH --output=slurm/outputs/%j_%x.out
#SBATCH --gpus-per-node=rtx_pro_6000:2

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hal

# Navigate to project root
cd "${SLURM_SUBMIT_DIR:-.}" || exit

export TQDM_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Effective batch = 16/GPU x 2 GPUs = 32, matching the libero/pusht single-GPU
# config (batch_size 32, lr 1e-4, 100k steps). Same sample budget and training
# dynamics as the baseline, but ~2x faster wall-clock. num_workers is per
# process: 2 procs x (14 workers + main) fits within 32 cpus-per-task.
accelerate launch --num_processes=2 --mixed_precision=bf16 scripts/train.py --config-name=metaworld \
    training.batch_size=16 \
    training.num_workers=14
