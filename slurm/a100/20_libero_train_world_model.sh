#!/bin/bash
#SBATCH --job-name=hal_libero_wm
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100:1
#SBATCH --output=slurm/outputs/%j_%x.out
# Train the LIBERO v2 world model (configs/libero_v2.yaml): SD-VAE latents,
# V-JEPA 2 video conditioning, 1024-wide 24-layer DiT, with the review fixes
# that apply to LIBERO (dimension-aware tokens, causal action conditioning, a
# history ending at the current frame, the [-1, 1] action normalization stored
# in the checkpoint, an episode-level val split, best checkpoint in best.json).
# Data: lerobot/libero_plus (Hugging Face Hub); SD-VAE and V-JEPA 2 download on first use.
# Resumable: submit again after a time-out and it continues from checkpoint_latest.pt.
# Extra Hydra overrides go in WM_OVERRIDES, e.g. WM_OVERRIDES="model.use_video_conditioning=false".
source slurm/a100/common_libero.sh

ARGS=(--config-name=libero_v2
      exp_name="$WM_EXP" training.checkpoint_dir="$PWD/checkpoints"
      training.num_workers="${SLURM_CPUS_PER_TASK:-8}"
      training.wandb_enabled="${WANDB_ENABLED:-false}"
      training.tensorboard_enabled="${TENSORBOARD_ENABLED:-false}"
      hydra.run.dir="outputs/hydra/$WM_EXP/${SLURM_JOB_ID:-local}")
if [[ "${SMOKE:-0}" == 1 ]]; then
    ARGS+=(training.num_train_steps=200 training.save_interval=100 training.val_batches=2 training.batch_size=8)
fi
if [[ -e "$WM_DIR/checkpoint_latest.pt" ]]; then
    echo "[wm] resuming from $WM_DIR/checkpoint_latest.pt"
    ARGS+=(training.resume=true training.reset_step=false
           training.resume_checkpoint="$PWD/$WM_DIR/checkpoint_latest.pt")
fi
# shellcheck disable=SC2086
$RUN accelerate launch --num_processes=1 --mixed_precision=bf16 scripts/train.py "${ARGS[@]}" ${WM_OVERRIDES:-}
test -f "$WM_DIR/best.json" && cat "$WM_DIR/best.json"
