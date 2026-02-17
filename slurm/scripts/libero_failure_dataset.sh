#!/bin/bash

#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=16
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --job-name=libero_failure_dataset
#SBATCH --output=slurm/outputs/%j_%x.out
#SBATCH --gpus-per-node=a100:1

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hallucinator

# Navigate to project root
cd "${SLURM_SUBMIT_DIR:-.}" || exit

python data/libero/vla/construct_perturbed_lerobot_dataset.py --repo_id n3puiol/libero_failures_lerobot --n_episodes 10000 --push_to_hub
