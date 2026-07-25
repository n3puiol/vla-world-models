#!/bin/bash

#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --ntasks=1
#SBATCH --mem=256G
#SBATCH --job-name=hallucinator_pretrain
#SBATCH --output=slurm/outputs/%j_%x.out
#SBATCH --gpus-per-node=a100:2

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
module load CUDA/12.8.0
conda activate hallucinator

# Navigate to project root
cd "${SLURM_SUBMIT_DIR:-.}" || exit

accelerate launch --num_processes=2 --mixed_precision=bf16 scripts/train.py --config-name=pretrain
