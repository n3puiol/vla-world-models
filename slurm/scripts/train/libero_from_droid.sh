#!/bin/bash

#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=20
#SBATCH --ntasks=1
#SBATCH --mem=256G
#SBATCH --job-name=hal_libero_ft_droid
#SBATCH --output=slurm/outputs/%j_%x.out
#SBATCH --gpus-per-node=rtx_pro_6000:1

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hal

# Navigate to project root
cd "${SLURM_SUBMIT_DIR:-.}" || exit

export TQDM_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Fine-tune LIBERO on top of the DROID-pretrained predictor (same architecture:
# hidden_size=1024, num_heads=16, single image key, disable_secondary_images).
# reset_step=true so step counter/optimizer/scheduler restart fresh for fine-tuning;
# only model weights are loaded from the DROID checkpoint.
accelerate launch --num_processes=1 --mixed_precision=bf16 scripts/train.py --config-name=libero \
    description="_from_droid" \
    training.batch_size=32 \
    training.resume=true \
    training.reset_step=true \
    training.resume_checkpoint="./checkpoints/predictor_droid_1024_16_2026-07-01/checkpoint_latest.pt"
