#!/bin/bash

#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=16
#SBATCH --ntasks=1
#SBATCH --mem=256G
#SBATCH --job-name=hal_pusht_v2
#SBATCH --output=slurm/outputs/%j_%x.out
#SBATCH --gpus-per-node=rtx_pro_6000:1

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hal

# Navigate to project root
cd "${SLURM_SUBMIT_DIR:-.}" || exit

export TQDM_DISABLE=1

# PushT world model v2 (configs/pusht_v2.yaml): dimension-aware tokens, history
# ending at the current frame with causal action conditioning, shared [0, 512]
# normalization stored in the checkpoint, episode-level val split with
# fixed-noise val-loss checkpoint selection, padded-future masking, seeding.
#
# exp_name is pinned (date-free) so chained resume jobs share one checkpoint dir.
# Usage:
#   sbatch slurm/scripts/train/pusht_v2.sh            # first job
#   RESUME=1 sbatch slurm/scripts/train/pusht_v2.sh   # continue toward 200k steps
EXP=predictor_pusht_v2_768
# Absolute checkpoint root (Hydra may change the working directory)
CKPT_ROOT="${CKPT_ROOT:-$PWD/checkpoints}"
CKPT_DIR="${CKPT_ROOT}/${EXP}"

if [ "${RESUME:-0}" = "1" ]; then
    accelerate launch --num_processes=1 --mixed_precision=bf16 scripts/train.py \
        --config-name=pusht_v2 \
        exp_name=${EXP} \
        training.checkpoint_dir="${CKPT_ROOT}" \
        training.resume=true \
        training.reset_step=false \
        training.resume_checkpoint="${CKPT_DIR}/checkpoint_latest.pt"
else
    accelerate launch --num_processes=1 --mixed_precision=bf16 scripts/train.py \
        --config-name=pusht_v2 \
        exp_name=${EXP} \
        training.checkpoint_dir="${CKPT_ROOT}"
fi
