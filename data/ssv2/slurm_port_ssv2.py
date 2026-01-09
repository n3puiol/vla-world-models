"""Slurm-based script for porting Something-Something V2 to LeRobot format.

This script uses datatrove executors to parallelize SSV2 conversion across
multiple Slurm workers. Each worker processes a shard of the dataset.

Usage:
    python slurm_port_ssv2.py \
        --data-dir /path/to/ssv2 \
        --repo-id user/ssv2_lerobot \
        --logs-dir /path/to/logs \
        --partition cpu_partition \
        --workers 64
"""

import argparse
from pathlib import Path

from datatrove.executor import LocalPipelineExecutor
from datatrove.executor.slurm import SlurmPipelineExecutor
from datatrove.pipeline.base import PipelineStep


class PortSSV2Shards(PipelineStep):
    def __init__(
            self,
            data_dir: Path | str,
            repo_id: str,
            split_filter: str | None = None,
    ):
        super().__init__()
        self.data_dir = Path(data_dir)
        self.repo_id = repo_id
        self.split_filter = split_filter

    def run(self, data=None, rank: int = 0, world_size: int = 1):
        from datasets.utils.tqdm import disable_progress_bars

        from lerobot.utils.utils import init_logging
        from data.ssv2.ssv2_to_lerobot import port_ssv2, validate_dataset

        init_logging()
        disable_progress_bars()

        shard_repo_id = f"{self.repo_id}_world_{world_size}_rank_{rank}"

        try:
            validate_dataset(shard_repo_id)
            return
        except Exception:
            pass  # nosec B110 - Dataset doesn't exist yet, continue with porting

        port_ssv2(
            data_dir=self.data_dir,
            repo_id=shard_repo_id,
            push_to_hub=False,
            split_filter=self.split_filter,
            num_shards=world_size,
            shard_index=rank,
        )

        validate_dataset(shard_repo_id)


def get_num_videos(data_dir: Path, split_filter: str | None = None) -> int:
    """Get total number of videos to determine task count."""
    import json
    import tarfile
    import zipfile

    labels_zip_path = data_dir / "labels.zip"
    videos_tar_path = data_dir / "20bn-something-something-v2.tar.gz"

    # Load annotations
    labels_extract_dir = data_dir / "labels_extracted"
    if not labels_extract_dir.exists():
        labels_extract_dir.mkdir(exist_ok=True)
        with zipfile.ZipFile(labels_zip_path, "r") as zip_ref:
            zip_ref.extractall(labels_extract_dir)

    annotations = {}
    for split in ["train", "validation", "test"]:
        json_path = labels_extract_dir / "labels" / f"{split}.json"
        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for item in data:
                    video_id = item["id"]
                    annotations[video_id] = {"split": split}

    if split_filter:
        annotations = {k: v for k, v in annotations.items() if v["split"] == split_filter}

    # Count videos in tar that are in annotations
    count = 0
    with tarfile.open(videos_tar_path, "r:gz") as tar:
        for member in tar.getmembers():
            if member.isfile():
                import os

                video_id = os.path.splitext(os.path.basename(member.name))[0]
                if video_id in annotations:
                    count += 1

    return count


def make_port_executor(
        data_dir,
        repo_id,
        job_name,
        logs_dir,
        workers,
        partition,
        cpus_per_task,
        mem_per_cpu,
        split_filter,
        tasks,
        slurm=True,
):
    kwargs = {
        "pipeline": [
            PortSSV2Shards(data_dir, repo_id, split_filter),
        ],
        "logging_dir": str(logs_dir / job_name),
    }

    if slurm:
        kwargs.update(
            {
                "job_name": job_name,
                "tasks": tasks,
                "workers": workers,
                "time": "02:00:00",
                "partition": partition,
                "cpus_per_task": cpus_per_task,
                "sbatch_args": {"mem-per-cpu": mem_per_cpu},
            }
        )
        executor = SlurmPipelineExecutor(**kwargs)
    else:
        kwargs.update(
            {
                "tasks": 1,
                "workers": 1,
            }
        )
        executor = LocalPipelineExecutor(**kwargs)

    return executor


def main():
    parser = argparse.ArgumentParser(
        description="Port Something-Something V2 to LeRobot format using Slurm"
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory containing labels.zip and 20bn-something-something-v2.tar.gz",
    )
    parser.add_argument(
        "--repo-id",
        type=str,
        required=True,
        help="Repository identifier on Hugging Face: user/dataset_name",
    )
    parser.add_argument(
        "--logs-dir",
        type=Path,
        required=True,
        help="Path to logs directory for datatrove.",
    )
    parser.add_argument(
        "--job-name",
        type=str,
        default="port_ssv2",
        help="Job name used in slurm, and name of the directory created inside logs directory.",
    )
    parser.add_argument(
        "--slurm",
        type=int,
        default=1,
        help="Launch over slurm. Use --slurm 0 to launch sequentially (useful to debug).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=64,
        help="Number of slurm workers.",
    )
    parser.add_argument(
        "--tasks",
        type=int,
        default=None,
        help="Number of tasks (shards). If not specified, will be computed from dataset size.",
    )
    parser.add_argument(
        "--partition",
        type=str,
        required=True,
        help="Slurm partition. Ideally a CPU partition.",
    )
    parser.add_argument(
        "--cpus-per-task",
        type=int,
        default=4,
        help="Number of cpus that each slurm worker will use.",
    )
    parser.add_argument(
        "--mem-per-cpu",
        type=str,
        default="4G",
        help="Memory per cpu that each worker will use.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        choices=["train", "validation", "test"],
        help="Only convert a specific split.",
    )

    args = parser.parse_args()

    # Determine number of tasks
    if args.tasks is None:
        print("Counting videos to determine number of tasks...")
        num_videos = get_num_videos(args.data_dir, args.split)
        # Use a reasonable number of tasks (e.g., ~1000 videos per task)
        args.tasks = max(1, num_videos // 1000)
        print(f"Found {num_videos} videos, using {args.tasks} tasks")

    kwargs = {
        "data_dir": args.data_dir,
        "repo_id": args.repo_id,
        "job_name": args.job_name,
        "logs_dir": args.logs_dir,
        "workers": args.workers,
        "partition": args.partition,
        "cpus_per_task": args.cpus_per_task,
        "mem_per_cpu": args.mem_per_cpu,
        "split_filter": args.split,
        "tasks": args.tasks,
        "slurm": args.slurm == 1,
    }

    port_executor = make_port_executor(**kwargs)
    port_executor.run()


if __name__ == "__main__":
    main()
