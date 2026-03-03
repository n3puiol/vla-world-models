#!/usr/bin/env python
"""SLURM job submission script for distributed Ego-Exo4D conversion.

Submits multiple SLURM jobs to convert Ego-Exo4D in parallel shards.

Usage:
    python slurm_port_ego_exo.py \
        --data_dir /path/to/ego_exo \
        --repo_id user/ego_exo_lerobot \
        --num_shards 20
"""

import argparse
import subprocess
from pathlib import Path

SLURM_TEMPLATE = """#!/bin/bash
#SBATCH --job-name=ego_exo_{shard_index}
#SBATCH --output=slurm/outputs/ego_exo_%j_%x.out
#SBATCH --error=slurm/outputs/ego_exo_%j_%x.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --ntasks=1

source "$HOME"/.bashrc
module load Miniconda3/22.11.1-1
conda activate hallucinator

cd {project_dir}

python data/ego_exo/ego_exo_to_lerobot.py \\
    --data_dir {data_dir} \\
    --annotations_path {annotations_path} \\
    --repo_id {repo_id}_shard_{shard_index} \\
    --num_shards {num_shards} \\
    --shard_index {shard_index}
"""


def main():
    parser = argparse.ArgumentParser(description="Submit SLURM jobs for Ego-Exo4D conversion")
    parser.add_argument("--data_dir", type=Path, required=True, help="Root takes directory (e.g., .cache/data/takes)")
    parser.add_argument("--annotations_path", type=Path, required=True, help="Path to procedure_understanding JSON")
    parser.add_argument("--repo_id", type=str, required=True, help="Base repo ID (shards will be suffixed)")
    parser.add_argument("--num_shards", type=int, default=20, help="Number of parallel shards")
    parser.add_argument("--dry_run", action="store_true", help="Print commands without submitting")

    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent.parent.parent
    slurm_dir = project_dir / "slurm" / "scripts" / "ego_exo"
    slurm_dir.mkdir(parents=True, exist_ok=True)

    job_ids = []

    for shard_index in range(args.num_shards):
        script_content = SLURM_TEMPLATE.format(
            shard_index=shard_index,
            project_dir=project_dir,
            data_dir=args.data_dir,
            annotations_path=args.annotations_path,
            repo_id=args.repo_id,
            num_shards=args.num_shards,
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
        print(f"  python data/ego_exo/aggregate_shards.py \\")
        print(f"      --repo_id {args.repo_id} \\")
        print(f"      --num_shards {args.num_shards} \\")
        print(f"      --output_repo_id {args.repo_id}")


if __name__ == "__main__":
    main()
