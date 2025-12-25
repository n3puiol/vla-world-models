#!/bin/bash

#SBATCH --time=20:00:00
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --job-name=hallucinator
#SBATCH --output=slurm/outputs/%j_%x.out
#SBATCH --gpus-per-node=a100:1

# Exit on error
set -e

# Print job info
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"

# Load modules
module load Miniconda3/22.11.1-1

# Activate virtual environment
conda activate hallucinator

# Navigate to project root
cd "${SLURM_SUBMIT_DIR:-.}"

# Run training
python scripts/train.py

echo "End time: $(date)"