#!/bin/bash

#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=16
#SBATCH --ntasks=1
#SBATCH --mem=128G
#SBATCH --job-name=hallucinator_finetune
#SBATCH --output=slurm/outputs/%j_%x.out
#SBATCH --gpus-per-node=a100:4

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hallucinator

# Navigate to project root
cd "${SLURM_SUBMIT_DIR:-.}" || exit

# python scripts/train.py --config-name=libero training.resume_checkpoint="./checkpoints/predictor_pretrain_1024_2_2025-12-30_02-33-09/checkpoint_100000.pt"
accelerate launch --num_processes=4 --mixed_precision=bf16 scripts/train.py --config-name=libero training=default model=default
