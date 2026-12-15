#!/bin/bash
#SBATCH --job-name=hal_wm_v2
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=slurm/outputs/%j_%x.out
# Train the PushT v2 world model (configs/pusht_v2.yaml with the 384-wide,
# 8-layer model): dimension-aware action tokens, history ending at the current
# frame, causal action conditioning, one [0, 512] normalization stored in the
# checkpoint, an episode-level val split and best-checkpoint selection on the
# fixed-noise val loss (checkpoints/<WM_EXP>/best.json).
# Data: n3puiol/pusht_synthetic_10k_lerobotv3 and lerobot/pusht (Hugging Face Hub).
# Resumable: if the job hits its time limit, submit it again and it continues
# from checkpoint_latest.pt. Extra Hydra overrides go in WM_OVERRIDES, e.g.
#   WM_OVERRIDES="training.num_train_steps=150000" sbatch slurm/a100/00b_train_world_model.sh
source slurm/a100/common.sh

ARGS=(--config-name=pusht_v2 model=pusht_cnn training=pusht
      exp_name="$WM_EXP" training.checkpoint_dir="$PWD/checkpoints"
      training.num_workers="${SLURM_CPUS_PER_TASK:-8}"
      training.wandb_enabled="${WANDB_ENABLED:-false}"
      training.tensorboard_enabled="${TENSORBOARD_ENABLED:-false}"
      hydra.run.dir="outputs/hydra/$WM_EXP/${SLURM_JOB_ID:-local}")
if [[ "${SMOKE:-0}" == 1 ]]; then
    ARGS+=(training.num_train_steps=200 training.save_interval=100 training.val_batches=2)
fi
if [[ -e "$WM_DIR/checkpoint_latest.pt" ]]; then
    echo "[wm] resuming from $WM_DIR/checkpoint_latest.pt"
    ARGS+=(training.resume=true training.reset_step=false
           training.resume_checkpoint="$PWD/$WM_DIR/checkpoint_latest.pt")
fi
# shellcheck disable=SC2086
$RUN accelerate launch --num_processes=1 --mixed_precision=bf16 scripts/train.py "${ARGS[@]}" ${WM_OVERRIDES:-}
test -f "$WM_DIR/best.json" && cat "$WM_DIR/best.json"
