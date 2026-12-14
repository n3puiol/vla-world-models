#!/bin/bash
#SBATCH --job-name=hal_cl_analyze
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=slurm/outputs/%j_%x.out
# Paired analysis (McNemar on refine vs baseline as the primary comparison,
# Holm on the rest). CPU only.
source slurm/a100/common.sh
P="$CLOSED/${PHASE:-tune}"
$RUN python scripts/analyze_closed_loop.py "$P"/*/results.json \
    --primary "baseline_${PHASE:-tune}" "refine_${PHASE:-tune}" --output_dir "$P/analysis"
