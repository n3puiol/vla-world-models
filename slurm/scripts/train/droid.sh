#!/bin/bash

#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=48
#SBATCH --ntasks=1
#SBATCH --mem=512G
#SBATCH --job-name=hal_droid
#SBATCH --output=slurm/outputs/%j_%x.out
#SBATCH --gpus-per-node=rtx_pro_6000:3

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hal

# Navigate to project root
cd "${SLURM_SUBMIT_DIR:-.}" || exit

export TQDM_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Effective batch = 16/GPU x 3 GPUs = 48 (1.5x the single-GPU 32), so the
# sample budget of 100k steps @ 32 is reached in ~67k steps. LR scaled by
# sqrt(1.5) from 1e-4. num_workers is per process: 3 procs x (4 workers + main)
# = 15 of 48 cpus-per-task. Reduced from 8 to fix host-RAM OOM (job 29610498);
# prefetch_factor/pin_memory/persistent_workers are set in configs/training/droid.yaml.
accelerate launch --num_processes=3 --mixed_precision=bf16 scripts/train.py --config-name=droid \
    training.batch_size=16 \
    training.num_train_steps=67000 \
    training.learning_rate=1.22e-4 \
    training.warmup_steps=1000 \
    training.num_workers=4
