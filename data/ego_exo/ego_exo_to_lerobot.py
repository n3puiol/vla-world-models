"""Convert Ego-Exo4D dataset to LeRobot format.

This script converts the Ego-Exo4D dataset into the LeRobot format using the
official LeRobot API (LeRobotDataset.create, add_frame, save_episode, finalize).

Dataset structure expected:
    data_dir/
    ├── train/
    │   ├── <uuid-episode>/
    │   │   ├── aria01_214-1/    (egocentric camera - primary)
    │   │   │   ├── 0.jpg
    │   │   │   ├── 30.jpg
    │   │   │   ├── 60.jpg
    │   │   │   └── ...
    │   │   └── cam01/           (exocentric camera - secondary)
    │   │       ├── 0.jpg
    │   │       ├── 30.jpg
    │   │       └── ...
    │   └── ...
    └── val/
        └── ...

Frames are numbered with a step of 30 (0, 30, 60, 90, ...).
Only frames present in both cameras are included.

Usage:
    python ego_exo_to_lerobot.py \
        --data_dir /path/to/ego_exo \
        --repo_id user/ego_exo_lerobot
"""

import argparse
import logging
import time
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Ego-Exo4D constants
TARGET_FPS = 10
IMAGE_HEIGHT = 224
IMAGE_WIDTH = 224
ROBOT_TYPE = "unknown"
ARIA_CAM = "aria01_214-1"
EXO_CAM = "cam01"
MIN_EPISODE_FRAMES = 10


def get_features() -> dict:
    """Get feature definitions for LeRobot dataset."""
    return {
        "observation.images.primary": {
            "dtype": "video",
            "shape": (IMAGE_HEIGHT, IMAGE_WIDTH, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.images.secondary": {
            "dtype": "video",
            "shape": (IMAGE_HEIGHT, IMAGE_WIDTH, 3),
            "names": ["height", "width", "channels"],
        },
    }


def discover_episodes(data_dir: Path, split: str = "train") -> list[Path]:
    """Discover episode directories within a split folder.

    Args:
        data_dir: Root dataset directory
        split: Which split to scan ("train" or "val")

    Returns:
        Sorted list of episode directory paths
    """
    split_dir = data_dir / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    episodes = sorted(
        p for p in split_dir.iterdir()
        if p.is_dir() and (p / ARIA_CAM).is_dir() and (p / EXO_CAM).is_dir()
    )

    logging.info(f"Discovered {len(episodes)} episodes in {split} split")
    return episodes


def get_frame_indices(episode_dir: Path) -> list[int]:
    """Get sorted frame indices present in both cameras.

    Args:
        episode_dir: Path to an episode directory

    Returns:
        Sorted list of frame indices common to both cameras
    """
    aria_frames = {int(p.stem) for p in (episode_dir / ARIA_CAM).glob("*.jpg")}
    exo_frames = {int(p.stem) for p in (episode_dir / EXO_CAM).glob("*.jpg")}
    common = sorted(aria_frames & exo_frames)
    return common


def preprocess_frame(
    frame: np.ndarray,
    target_height: int = IMAGE_HEIGHT,
    target_width: int = IMAGE_WIDTH,
) -> np.ndarray:
    """Preprocess a single frame: resize, center crop, convert to RGB.

    Args:
        frame: Input BGR frame from OpenCV
        target_height: Target height
        target_width: Target width

    Returns:
        Preprocessed RGB frame
    """
    h, w = frame.shape[:2]

    # Compute scale to make smallest dimension match target
    scale = max(target_height / h, target_width / w)
    new_h, new_w = int(h * scale), int(w * scale)

    # Resize
    frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Center crop
    start_y = (new_h - target_height) // 2
    start_x = (new_w - target_width) // 2
    frame = frame[start_y : start_y + target_height, start_x : start_x + target_width]

    # Convert BGR to RGB
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    return frame


def load_frame(frame_path: Path) -> np.ndarray | None:
    """Load and preprocess a single frame from disk.

    Args:
        frame_path: Path to JPG file

    Returns:
        Preprocessed RGB frame or None on error
    """
    frame = cv2.imread(str(frame_path))
    if frame is None:
        logging.warning(f"Could not read frame: {frame_path}")
        return None
    return preprocess_frame(frame)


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


def port_ego_exo(
    data_dir: Path,
    repo_id: str,
    push_to_hub: bool = False,
    split: str = "train",
    max_episodes: int | None = None,
    num_shards: int | None = None,
    shard_index: int | None = None,
):
    """Convert Ego-Exo4D dataset to LeRobot format.

    Args:
        data_dir: Root dataset directory
        repo_id: Repository identifier (e.g., user/ego_exo_lerobot)
        push_to_hub: Whether to upload to HuggingFace Hub
        split: Which split to convert ("train" or "val")
        max_episodes: Maximum number of episodes to convert
        num_shards: Number of shards for distributed processing
        shard_index: Index of this shard (0 to num_shards-1)
    """
    # Discover episodes
    episodes = discover_episodes(data_dir, split)

    # Apply sharding if specified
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
        robot_type=ROBOT_TYPE,
        fps=TARGET_FPS,
        features=features,
    )

    # Process episodes
    start_time = time.time()
    episode_count = 0
    skipped_count = 0

    for episode_dir in tqdm(episodes, desc="Converting episodes"):
        frame_indices = get_frame_indices(episode_dir)

        if len(frame_indices) < MIN_EPISODE_FRAMES:
            skipped_count += 1
            continue

        # Load all paired frames
        frames_valid = True
        frame_pairs = []

        for idx in frame_indices:
            aria_frame = load_frame(episode_dir / ARIA_CAM / f"{idx}.jpg")
            exo_frame = load_frame(episode_dir / EXO_CAM / f"{idx}.jpg")

            if aria_frame is None or exo_frame is None:
                frames_valid = False
                break

            frame_pairs.append((aria_frame, exo_frame))

        if not frames_valid or len(frame_pairs) < MIN_EPISODE_FRAMES:
            skipped_count += 1
            continue

        # Add frames to dataset
        for aria_frame, exo_frame in frame_pairs:
            lerobot_dataset.add_frame({
                "observation.images.primary": aria_frame,
                "observation.images.secondary": exo_frame,
                "task": "ego-exo manipulation",
            })

        lerobot_dataset.save_episode()
        episode_count += 1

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
            tags=["ego-exo4d", "egocentric", "exocentric", "multi-view"],
            private=False,
        )


def main():
    parser = argparse.ArgumentParser(description="Convert Ego-Exo4D to LeRobot format")
    parser.add_argument(
        "--data_dir",
        type=Path,
        required=True,
        help="Root directory containing train/ and val/ subdirectories",
    )
    parser.add_argument(
        "--repo_id",
        type=str,
        required=True,
        help="Repository identifier (e.g., user/ego_exo_lerobot)",
    )
    parser.add_argument(
        "--push_to_hub",
        action="store_true",
        help="Upload to HuggingFace Hub after conversion",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "val"],
        help="Which split to convert (default: train)",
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

    args = parser.parse_args()

    port_ego_exo(
        data_dir=args.data_dir,
        repo_id=args.repo_id,
        push_to_hub=args.push_to_hub,
        split=args.split,
        max_episodes=args.max_episodes,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )


if __name__ == "__main__":
    main()
