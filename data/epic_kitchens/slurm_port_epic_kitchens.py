#!/usr/bin/env python
"""SLURM job submission script for distributed EPIC-KITCHENS conversion.

Submits multiple SLURM jobs to convert EPIC-KITCHENS in parallel shards.

Usage:
    python slurm_port_epic_kitchens.py \
        --data_dir /path/to/epic-kitchens \
        --repo_id user/epic_kitchens_lerobot \
        --num_shards 20
"""

import argparse
import subprocess
from pathlib import Path

SLURM_TEMPLATE = """#!/bin/bash
#SBATCH --job-name=epic_{shard_index}
#SBATCH --output=slurm/outputs/epic_%j_%x.out
#SBATCH --error=slurm/outputs/epic_%j_%x.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --ntasks=1

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hallucinator

cd {project_dir}

python data/epic_kitchens/epic_kitchens_to_lerobot.py \\
    --data_dir {data_dir} \\
    --repo_id {repo_id}_shard_{shard_index} \\
    --split {split} \\
    --num_shards {num_shards} \\
    --shard_index {shard_index} \\
    --min_clip_seconds {min_clip_seconds} \\
    --max_clip_seconds {max_clip_seconds}
"""


def main():
    parser = argparse.ArgumentParser(description="Submit SLURM jobs for EPIC-KITCHENS conversion")
    parser.add_argument("--data_dir", type=Path, required=True, help="Path to EPIC-KITCHENS data")
    parser.add_argument("--repo_id", type=str, required=True, help="Base repo ID (shards will be suffixed)")
    parser.add_argument("--num_shards", type=int, default=20, help="Number of parallel shards")
    parser.add_argument("--split", type=str, default="train", choices=["train", "validation"])
    parser.add_argument("--min_clip_seconds", type=float, default=1.0)
    parser.add_argument("--max_clip_seconds", type=float, default=15.0)
    parser.add_argument("--dry_run", action="store_true", help="Print commands without submitting")

    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent.parent.parent
    slurm_dir = project_dir / "slurm" / "scripts" / "epic_kitchens"
    slurm_dir.mkdir(parents=True, exist_ok=True)

    job_ids = []

    for shard_index in range(args.num_shards):
        script_content = SLURM_TEMPLATE.format(
            shard_index=shard_index,
            project_dir=project_dir,
            data_dir=args.data_dir,
            repo_id=args.repo_id,
            split=args.split,
            num_shards=args.num_shards,
            min_clip_seconds=args.min_clip_seconds,
            max_clip_seconds=args.max_clip_seconds,
        )

        script_path = slurm_dir / f"shard_{shard_index}.sh"
        script_path.write_text(script_content)

        if args.dry_run:
            print(f"Would submit: {script_path}")
        else:
            result = subprocess.run(
                ["sbatch", str(script_path)],
                capture_output=True,
                text=True,
            )
            if result.returncode == 0:
                job_id = result.stdout.strip().split()[-1]
                job_ids.append(job_id)
                print(f"Submitted shard {shard_index}: job {job_id}")
            else:
                print(f"Failed to submit shard {shard_index}: {result.stderr}")

    if not args.dry_run and job_ids:
        print(f"\nSubmitted {len(job_ids)} jobs")
        print(f"Monitor with: squeue -u $USER")
        print(f"\nAfter completion, aggregate shards with:")
        print(f"  python data/epic_kitchens/aggregate_shards.py \\")
        print(f"      --repo_id {args.repo_id} \\")
        print(f"      --num_shards {args.num_shards} \\")
        print(f"      --output_repo_id {args.repo_id}")


if __name__ == "__main__":
    main()