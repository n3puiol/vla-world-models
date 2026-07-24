#!/bin/bash

#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --job-name=hal_cl_768
#SBATCH --output=slurm/outputs/%j_%x.out
#SBATCH --gpus-per-node=1

# Usage: sbatch slurm/closed_loop_eval_768.sh <condition> [extra args...]
#   condition: baseline | refine | best_of_n
#
# First run (any condition) also recalibrates the reward embeddings for the
# 768 model if embeddings/pusht_env_768 does not yet exist.

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hal

cd "${SLURM_SUBMIT_DIR:-.}" || exit

CONDITION="${1:?usage: sbatch slurm/closed_loop_eval_768.sh <baseline|refine|best_of_n> [extra args]}"
shift

CHECKPOINT="checkpoints/predictor_pusht_768_best/checkpoint_latest.pt"
EMBEDDINGS_DIR="embeddings/pusht_env_768"

export TQDM_DISABLE=1

if [ ! -f "$EMBEDDINGS_DIR/calibration.json" ]; then
    echo "[recalibrate] generating reward embeddings for 768 model -> $EMBEDDINGS_DIR"
    python scripts/recalibrate_reward_env.py \
        --checkpoint "$CHECKPOINT" \
        --output_dir "$EMBEDDINGS_DIR" \
        --episodes 50 \
        --holdout 10
fi

python scripts/closed_loop_eval.py \
    --condition "$CONDITION" \
    --num_episodes 300 \
    --seed_base 1000 \
    --checkpoint "$CHECKPOINT" \
    --embeddings_dir "$EMBEDDINGS_DIR" \
    --accept_margin 0.09 \
    --cooldown_chunks 4 \
    --output_dir "eval_output/closed_loop/768_best/$CONDITION" \
    "$@"
