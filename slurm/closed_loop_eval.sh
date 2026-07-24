#!/bin/bash

#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --job-name=hal_closed_loop
#SBATCH --output=slurm/outputs/%j_%x.out
#SBATCH --gpus-per-node=1

# Usage: sbatch slurm/closed_loop_eval.sh <condition> [extra args...]
#   condition: baseline | refine | best_of_n

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hal

cd "${SLURM_SUBMIT_DIR:-.}" || exit

CONDITION="${1:?usage: sbatch slurm/closed_loop_eval.sh <baseline|refine|best_of_n> [extra args]}"
shift

export TQDM_DISABLE=1

python scripts/closed_loop_eval.py \
    --condition "$CONDITION" \
    --num_episodes 300 \
    --seed_base 1000 \
    --checkpoint checkpoints/predictor_pusht_384_32_2026-06-11/checkpoint_50000.pt \
    --embeddings_dir embeddings/pusht_env_384_32 \
    --accept_margin 0.09 \
    --cooldown_chunks 4 \
    --output_dir "eval_output/closed_loop/full_384_32/$CONDITION" \
    "$@"
