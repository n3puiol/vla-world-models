#!/bin/bash

#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=32
#SBATCH --ntasks=1
#SBATCH --mem=512G
#SBATCH --job-name=hal_meta_novideo
#SBATCH --output=slurm/outputs/%j_%x.out
#SBATCH --gpus-per-node=rtx_pro_6000:2

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hal

# Navigate to project root
cd "${SLURM_SUBMIT_DIR:-.}" || exit

export TQDM_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Ablation of train_meta.sh: identical recipe (VAE encoder, batch 16/GPU x 2,
# lr 1e-4, 100k steps) but with VJEPA2 video conditioning DISABLED. Tests whether
# the video branch is the reason the video-conditioned MW checkpoint ignores
# action content (see scripts/diag_action_conditioning.py). With video off the
# only forward-looking signal is the action token. `description=_novideo` keeps
# the checkpoint dir / wandb run separate from the baseline.
accelerate launch --num_processes=2 --mixed_precision=bf16 scripts/train.py --config-name=metaworld \
    +model.use_video_conditioning=false \
    description=_novideo \
    training.batch_size=16 \
    training.num_workers=14
