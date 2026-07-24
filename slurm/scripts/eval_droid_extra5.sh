#!/bin/bash

#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=1
#SBATCH --mem=64G
#SBATCH --job-name=hal_eval_droid_extra5
#SBATCH --output=slurm/outputs/%j_%x.out
#SBATCH --gpus-per-node=1

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hal

cd "${SLURM_SUBMIT_DIR:-.}" || exit

IDXS="10866024 5061658 13248078 21841736 1620223"
i=1
for idx in $IDXS; do
  OUT="/tmp/eval_droid_extra/s${i}_idx${idx}"
  if [ -f "$OUT/frames_comparison.png" ]; then
    echo "=== [$i/5] idx=$idx (already done) ==="
    i=$((i+1)); continue
  fi
  echo "=== [$i/5] idx=$idx ==="
  python scripts/evaluate.py \
      --checkpoint checkpoints/predictor_droid_1024_16_2026-07-01/checkpoint_latest.pt \
      --repo_id lerobot/droid_1.0.1 \
      --image_key observation.images.exterior_1_left \
      --sample_idx "$idx" \
      --horizon 15 \
      --horizon_skip 3 \
      --denoise_steps 20 \
      --output_dir "$OUT"
  i=$((i+1))
done
echo "ALL_DONE"
