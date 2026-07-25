#!/bin/bash

#SBATCH --time=36:00:00
#SBATCH --cpus-per-task=16
#SBATCH --ntasks=1
#SBATCH --mem=256G
#SBATCH --job-name=hallucinator
#SBATCH --output=slurm/outputs/%j_%x.out
#SBATCH --gpus-per-node=a100:1

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hallucinator

# Navigate to project root
cd "${SLURM_SUBMIT_DIR:-.}" || exit

export TQDM_DISABLE=1

accelerate launch --num_processes=1 --mixed_precision=bf16 scripts/train.py --config-name=config training.resume=true training.reset_step=true training.resume_checkpoint="./checkpoints/predictor_experiment_1024_1_2026-02-24/checkpoint_140000.pt"
