#!/bin/bash

#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=20
#SBATCH --ntasks=1
#SBATCH --mem=256G
#SBATCH --job-name=hal_libero
#SBATCH --output=slurm/outputs/%j_%x.out
#SBATCH --gpus-per-node=rtx_pro_6000:1

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hal

# Navigate to project root
cd "${SLURM_SUBMIT_DIR:-.}" || exit

export TQDM_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

accelerate launch --num_processes=1 --mixed_precision=bf16 scripts/train.py --config-name=libero training.batch_size=32
# accelerate launch --num_processes=1 --mixed_precision=bf16 scripts/train.py --config-name=libero training.batch_size=16 training.resume=true training.reset_step=false training.resume_checkpoint="./checkpoints/predictor_libero_finetune_1024_16_2026-04-17/checkpoint_latest.pt"