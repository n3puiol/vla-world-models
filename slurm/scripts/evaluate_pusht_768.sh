#!/bin/bash

#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --ntasks=1
#SBATCH --mem=32G
#SBATCH --job-name=hal_eval_pusht_768
#SBATCH --output=slurm/outputs/%j_%x.out
#SBATCH --gpus-per-node=1
#SBATCH --array=0-9

# Fan-out evaluate.py across 10 episodes (5 synthetic + 5 real PushT).
# Submit with: sbatch slurm/scripts/evaluate_pusht_768.sh

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hal

cd "${SLURM_SUBMIT_DIR:-.}" || exit

CHECKPOINT="checkpoints/predictor_pusht_768_best/checkpoint_latest.pt"

# Array tasks 0-4: synthetic dataset; 5-9: real lerobot/pusht
SYNTHETIC_EPISODES=(5 20 50 100 200)
REAL_EPISODES=(0 10 25 50 75)

IDX=${SLURM_ARRAY_TASK_ID}

if [ "$IDX" -lt 5 ]; then
    REPO="n3puiol/pusht_synthetic_10k_lerobotv3"
    EP=${SYNTHETIC_EPISODES[$IDX]}
    SPLIT="synthetic"
else
    REPO="lerobot/pusht"
    EP=${REAL_EPISODES[$((IDX - 5))]}
    SPLIT="real"
fi

OUTPUT_DIR="eval_output/evaluate/pusht_768_best/${SPLIT}/ep${EP}"

python scripts/evaluate.py \
    --checkpoint "$CHECKPOINT" \
    --repo_id "$REPO" \
    --image_key observation.image \
    --episode_idx "$EP" \
    --frame_in_episode 0 \
    --horizon 15 \
    --horizon_skip 3 \
    --denoise_steps 16 \
    --output_dir "$OUTPUT_DIR"
