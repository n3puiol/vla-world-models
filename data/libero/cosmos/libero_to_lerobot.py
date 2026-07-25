"""Convert LIBERO-Cosmos-Policy all_episodes dataset to LeRobot format.

This script converts the LIBERO-Cosmos-Policy dataset (HDF5 episodes with JPEG-compressed
images, actions, and proprioception) into the LeRobot format using the official LeRobot API
(LeRobotDataset.create, add_frame, save_episode, finalize).

Dataset structure expected:
    all_episodes/
    ├── episode_data--suite=libero_10--...--task=0--ep=0--success=True--regen_demo.hdf5
    ├── episode_data--suite=libero_10--...--task=0--ep=1--success=False--regen_demo.hdf5
    └── ...

Each HDF5 file contains:
    - primary_images_jpeg: (T,) object array of JPEG bytes -> 256x256 RGB
    - wrist_images_jpeg:   (T,) object array of JPEG bytes -> 256x256 RGB
    - actions:             (T, 7) float64 - end-effector control + gripper
    - proprio:             (T, 9) float64 - gripper joints + EEF pos + EEF quat
    - Attributes: task_description (str), success (bool)

Usage:
    python libero_to_lerobot.py \
        --data_dir /path/to/all_episodes \
        --repo_id user/libero_cosmos_policy
"""

import argparse
import glob
import logging
import os
import re
import time
from pathlib import Path

# Suppress FFmpeg logs
os.environ["FFREPORT"] = ""
os.environ["AV_LOG_FORCE_NOCOLOR"] = "1"
os.environ["LIBAV_LOG_LEVEL"] = "quiet"

import av

av.logging.set_level(av.logging.PANIC)

import cv2
import h5py
import numpy as np
from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# LIBERO constants
LIBERO_FPS = 10
LIBERO_ROBOT_TYPE = "franka"
LIBERO_IMAGE_HEIGHT = 256
LIBERO_IMAGE_WIDTH = 256

SUITES = ["libero_10", "libero_goal", "libero_object", "libero_spatial"]


def get_features() -> dict:
    """Get feature definitions for LeRobot dataset."""
    return {
        "observation.images.primary": {
            "dtype": "video",
            "shape": (LIBERO_IMAGE_HEIGHT, LIBERO_IMAGE_WIDTH, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.images.wrist": {
            "dtype": "video",
            "shape": (LIBERO_IMAGE_HEIGHT, LIBERO_IMAGE_WIDTH, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (9,),
            "names": {
                "axes": [
                    "gripper_0",
                    "gripper_1",
                    "eef_x",
                    "eef_y",
                    "eef_z",
                    "eef_qx",
                    "eef_qy",
                    "eef_qz",
                    "eef_qw",
                ],
            },
        },
        "action": {
            "dtype": "float32",
            "shape": (7,),
            "names": {
                "axes": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
            },
        },
    }


def parse_episode_filename(filename: str) -> dict | None:
    """Parse metadata from LIBERO episode filename.

    Expected format:
        episode_data--suite={suite}--{timestamp}--task={task_id}--ep={ep_num}--success={True/False}--regen_demo.hdf5

    Returns:
        Dict with keys: suite, task_id, episode_num, success, or None if parsing fails.
    """
    match = re.match(
        r"episode_data--suite=(\w+)--[\w_\-]+--task=(\d+)--ep=(\d+)--success=(True|False)--regen_demo\.hdf5",
        filename,
    )
    if match is None:
        return None
    return {
        "suite": match.group(1),
        "task_id": int(match.group(2)),
        "episode_num": int(match.group(3)),
        "success": match.group(4) == "True",
    }


def decode_jpeg(jpeg_bytes: bytes) -> np.ndarray:
    """Decode JPEG bytes to RGB numpy array."""
    buf = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def validate_dataset(repo_id: str):
    """Validate the created dataset."""
    meta = LeRobotDatasetMetadata(repo_id)

    if meta.total_episodes == 0:
        raise ValueError("Number of episodes is 0.")

    for ep_idx in range(min(10, meta.total_episodes)):
        data_path = meta.root / meta.get_data_file_path(ep_idx)
        if not data_path.exists():
            raise ValueError(f"Parquet file is missing: {data_path}")

        for vid_key in meta.video_keys:
            vid_path = meta.root / meta.get_video_file_path(ep_idx, vid_key)
            if not vid_path.exists():
                raise ValueError(f"Video file is missing: {vid_path}")


def port_libero(
    data_dir: Path,
    repo_id: str,
    fps: int = LIBERO_FPS,
    push_to_hub: bool = False,
    max_episodes: int | None = None,
    num_shards: int | None = None,
    shard_index: int | None = None,
    suites: list[str] | None = None,
    success_only: bool = False,
):
    """Convert LIBERO-Cosmos-Policy dataset to LeRobot format.

    Args:
        data_dir: Path to the all_episodes directory
        repo_id: Repository identifier (e.g., user/libero_cosmos_policy)
        fps: Frames per second for the output dataset
        push_to_hub: Whether to upload to HuggingFace Hub
        max_episodes: Maximum number of episodes to convert
        num_shards: Number of shards for distributed processing
        shard_index: Index of this shard (0 to num_shards-1)
        suites: List of suite names to include (default: all)
        success_only: If True, only convert successful episodes
    """
    # Collect episode files
    hdf5_files = sorted(glob.glob(str(data_dir / "*.hdf5")))
    logging.info(f"Found {len(hdf5_files)} HDF5 files in {data_dir}")

    if len(hdf5_files) == 0:
        raise FileNotFoundError(f"No HDF5 files found in {data_dir}")

    # Parse and filter episodes
    episodes = []
    for filepath in hdf5_files:
        filename = os.path.basename(filepath)
        meta = parse_episode_filename(filename)
        if meta is None:
            logging.warning(f"Could not parse filename: {filename}")
            continue
        meta["filepath"] = filepath
        episodes.append(meta)

    logging.info(f"Parsed {len(episodes)} episodes")

    # Filter by suite
    if suites is not None:
        episodes = [ep for ep in episodes if ep["suite"] in suites]
        logging.info(f"Filtered to {len(episodes)} episodes for suites: {suites}")

    # Filter by success
    if success_only:
        episodes = [ep for ep in episodes if ep["success"]]
        logging.info(f"Filtered to {len(episodes)} successful episodes")

    # Sort for deterministic ordering
    episodes.sort(key=lambda ep: (ep["suite"], ep["task_id"], ep["episode_num"]))

    # Apply sharding
    if num_shards is not None and shard_index is not None:
        if shard_index >= num_shards:
            raise ValueError(f"Shard index {shard_index} >= num_shards {num_shards}")
        episodes = episodes[shard_index::num_shards]
        logging.info(f"Shard {shard_index}/{num_shards}: processing {len(episodes)} episodes")

    # Apply max_episodes limit
    if max_episodes is not None:
        episodes = episodes[:max_episodes]
        logging.info(f"Limited to {len(episodes)} episodes")

    # Create LeRobot dataset
    features = get_features()
    lerobot_dataset = LeRobotDataset.create(
        repo_id=repo_id,
        robot_type=LIBERO_ROBOT_TYPE,
        fps=fps,
        features=features,
    )

    # Process episodes
    start_time = time.time()
    episode_count = 0
    skipped_count = 0

    for ep in tqdm(episodes, desc="Converting episodes"):
        try:
            with h5py.File(ep["filepath"], "r") as f:
                task_description = f.attrs["task_description"]
                if isinstance(task_description, bytes):
                    task_description = task_description.decode("utf-8")

                actions = f["actions"][:].astype(np.float32)
                proprio = f["proprio"][:].astype(np.float32)
                primary_jpegs = f["primary_images_jpeg"]
                wrist_jpegs = f["wrist_images_jpeg"]

                num_frames = len(actions)

                for i in range(num_frames):
                    primary_img = decode_jpeg(primary_jpegs[i])
                    wrist_img = decode_jpeg(wrist_jpegs[i])

                    lerobot_dataset.add_frame(
                        {
                            "observation.images.primary": primary_img,
                            "observation.images.wrist": wrist_img,
                            "observation.state": proprio[i],
                            "action": actions[i],
                            "task": task_description,
                        }
                    )

                lerobot_dataset.save_episode()
                episode_count += 1

        except Exception as e:
            logging.warning(f"Error processing {ep['filepath']}: {e}")
            skipped_count += 1
            continue

    # Finalize
    logging.info("Finalizing dataset...")
    lerobot_dataset.finalize()

    elapsed = time.time() - start_time
    logging.info(f"Conversion complete!")
    logging.info(f"  Total episodes: {episode_count}")
    logging.info(f"  Skipped: {skipped_count}")
    logging.info(f"  Time elapsed: {elapsed:.1f}s")
    if elapsed > 0:
        logging.info(f"  Speed: {episode_count / elapsed:.2f} episodes/s")

    # Validate
    logging.info("Validating dataset...")
    validate_dataset(repo_id)
    logging.info("Dataset validation complete.")

    if push_to_hub:
        logging.info("Pushing to HuggingFace Hub...")
        lerobot_dataset.push_to_hub(
            tags=["libero", "libero-cosmos-policy", "manipulation", "simulation"],
            private=False,
        )


def main():
    parser = argparse.ArgumentParser(description="Convert LIBERO-Cosmos-Policy to LeRobot format")
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help="Path to the all_episodes directory containing HDF5 files",
    )
    parser.add_argument(
        "--repo_id",
        type=str,
        required=True,
        help="Repository identifier (e.g., user/libero_cosmos_policy)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=LIBERO_FPS,
        help=f"Output FPS (default: {LIBERO_FPS})",
    )
    parser.add_argument(
        "--push_to_hub",
        action="store_true",
        help="Upload to HuggingFace Hub after conversion",
    )
    parser.add_argument(
        "--max_episodes",
        type=int,
        default=None,
        help="Maximum number of episodes to convert (for testing)",
    )
    parser.add_argument(
        "--num_shards",
        type=int,
        default=None,
        help="Number of shards for distributed processing",
    )
    parser.add_argument(
        "--shard_index",
        type=int,
        default=None,
        help="Index of this shard (0 to num_shards-1)",
    )
    parser.add_argument(
        "--suites",
        type=str,
        default=None,
        help="Comma-separated list of suites to include (e.g., libero_10,libero_goal)",
    )
    parser.add_argument(
        "--success_only",
        action="store_true",
        help="Only convert successful episodes",
    )

    args = parser.parse_args()

    suites = args.suites.split(",") if args.suites else None

    port_libero(
        data_dir=args.data_dir,
        repo_id=args.repo_id,
        fps=args.fps,
        push_to_hub=args.push_to_hub,
        max_episodes=args.max_episodes,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
        suites=suites,
        success_only=args.success_only,
    )


if __name__ == "__main__":
    main()
