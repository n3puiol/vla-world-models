#!/bin/bash

#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --ntasks=1
#SBATCH --job-name=resolve_datasets
#SBATCH --output=slurm/outputs/%j_%x.out

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1

# Navigate to project root
cd "${SLURM_SUBMIT_DIR:-.}" || exit

DATASETS=(
    "IPEC-COMMUNITY/taco_play_lerobot"
    "IPEC-COMMUNITY/bc_z_lerobot"
    "IPEC-COMMUNITY/berkeley_autolab_ur5_lerobot"
    "IPEC-COMMUNITY/berkeley_mvp_lerobot"
    "IPEC-COMMUNITY/austin_buds_dataset_lerobot"
    "IPEC-COMMUNITY/toto_lerobot"
    "IPEC-COMMUNITY/nyu_franka_play_dataset_lerobot"
    "IPEC-COMMUNITY/austin_sirius_dataset_lerobot"
    "IPEC-COMMUNITY/austin_sailor_dataset_lerobot"
    "IPEC-COMMUNITY/jaco_play_lerobot"
    "IPEC-COMMUNITY/fractal20220817_data_lerobot"
    "IPEC-COMMUNITY/kuka_lerobot"
)

for repo_id in "${DATASETS[@]}"; do
    echo "Processing dataset: $repo_id"
    conda activate pipredictor
    python scripts/download_datasets.py --repo-id="$repo_id"
    conda activate hallucinator
    python -m lerobot.datasets.v30.convert_dataset_v21_to_v30 --repo-id="$repo_id" --push-to-hub=false
    python scripts/compute_norm_stats.py --repo-id="$repo_id" --output-dir="./assets/$repo_id"
done
