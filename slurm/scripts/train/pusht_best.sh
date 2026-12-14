#!/bin/bash

#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=16
#SBATCH --ntasks=1
#SBATCH --mem=256G
#SBATCH --job-name=hal_pusht_best
#SBATCH --output=slurm/outputs/%j_%x.out
#SBATCH --gpus-per-node=rtx_pro_6000:1

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hal

# Navigate to project root
cd "${SLURM_SUBMIT_DIR:-.}" || exit

export TQDM_DISABLE=1

# Scaled PushT world model aimed at max prediction quality (768-d / 16-layer DiT,
# CNN encoder, synthetic-10k + real lerobot/pusht). 200k steps, resumable.
#
# exp_name is pinned (date-free) so chained resume jobs share one checkpoint dir
# and one wandb run. Checkpoints go to training.checkpoint_dir (see
# configs/training/default.yaml); the old top-level checkpoint_dir key was never
# read and has been removed.
EXP=predictor_pusht_768_best
CKPT_DIR=/scratch/s5649552/HALlucinator/checkpoints/${EXP}

# ---- Initial run (start from scratch) ----
# accelerate launch --num_processes=1 --mixed_precision=bf16 scripts/train.py \
#     --config-name=pusht_best \
#     exp_name=${EXP}

# ---- Resume to continue toward 200k after a prior job stops ----
# resume=true + reset_step=false restores step/optimizer/EMA/cosine-scheduler
# state; the cosine LR continues from where it left off (no warm restart).
accelerate launch --num_processes=1 --mixed_precision=bf16 scripts/train.py \
    --config-name=pusht_best \
    exp_name=${EXP} \
    training.resume=true \
    training.reset_step=false \
    training.resume_checkpoint="${CKPT_DIR}/checkpoint_latest.pt"
