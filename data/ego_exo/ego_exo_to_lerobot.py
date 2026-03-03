"""Convert Ego-Exo4D dataset to LeRobot format.

This script converts the Ego-Exo4D dataset into the LeRobot format using the
official LeRobot API (LeRobotDataset.create, add_frame, save_episode, finalize).

Dataset structure expected:
    data_dir/                          (takes directory)
    ├── indiana_bike_06_3/
    │   └── frame_aligned_videos/downscaled/448/
    │       ├── aria01_214-1.mp4       (egocentric camera)
    │       └── cam01.mp4              (exocentric camera)
    └── ...

    annotations_path:                  (procedure_understanding JSON)
    └── procedure_understanding_val.json

The annotations JSON maps take_name -> scenario (task description).

Usage:
    python ego_exo_to_lerobot.py \
        --data_dir /path/to/takes \
        --annotations_path /path/to/procedure_understanding_val.json \
        --repo_id user/ego_exo_lerobot
"""

import argparse
import json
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
        "observation.images.ego": {
            "dtype": "video",
            "shape": (IMAGE_HEIGHT, IMAGE_WIDTH, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.images.exo": {
            "dtype": "video",
            "shape": (IMAGE_HEIGHT, IMAGE_WIDTH, 3),
            "names": ["height", "width", "channels"],
        },
    }


def discover_episodes(annotations_path: Path, data_dir: Path) -> list[dict]:
    """Discover episodes from annotations JSON, filtered to those with video files.

    Args:
        annotations_path: Path to procedure_understanding_{split}.json
        data_dir: Root takes directory (e.g., .cache/data/takes)

    Returns:
        Sorted list of episode info dicts with keys:
        take_uid, take_name, scenario, ego_video_path, exo_video_path
    """
    with open(annotations_path) as f:
        data = json.load(f)

    episodes = []
    skipped = 0
    for uid, ann in data["annotations"].items():
        take_name = ann["take_name"]
        scenario = ann["scenario"]

        video_base = data_dir / take_name / "frame_aligned_videos" / "downscaled" / "448"
        ego_path = video_base / f"{ARIA_CAM}.mp4"
        exo_path = video_base / f"{EXO_CAM}.mp4"

        if ego_path.exists() and exo_path.exists():
            episodes.append({
                "take_uid": uid,
                "take_name": take_name,
                "scenario": scenario,
                "ego_video_path": ego_path,
                "exo_video_path": exo_path,
            })
        else:
            skipped += 1

    episodes.sort(key=lambda e: e["take_name"])
    logging.info(f"Discovered {len(episodes)} episodes with videos ({skipped} skipped - missing video files)")
    return episodes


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


def extract_frames_from_video(video_path: Path, target_fps: int = TARGET_FPS) -> list[np.ndarray]:
    """Extract frames from a video file at the target FPS.

    Args:
        video_path: Path to MP4 file
        target_fps: Desired output frame rate

    Returns:
        List of preprocessed RGB frames (224x224x3 numpy arrays)
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        logging.warning(f"Could not open video: {video_path}")
        return []

    source_fps = cap.get(cv2.CAP_PROP_FPS)

    if source_fps <= 0:
        logging.warning(f"Invalid FPS for video: {video_path}")
        cap.release()
        return []

    # Calculate frame step: sample every N-th frame to achieve target_fps
    frame_step = source_fps / target_fps

    frames = []
    frame_idx = 0
    next_sample = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx >= int(next_sample):
            processed = preprocess_frame(frame)
            frames.append(processed)
            next_sample += frame_step

        frame_idx += 1

    cap.release()
    return frames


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
    annotations_path: Path,
    repo_id: str,
    push_to_hub: bool = False,
    max_episodes: int | None = None,
    num_shards: int | None = None,
    shard_index: int | None = None,
):
    """Convert Ego-Exo4D dataset to LeRobot format.

    Args:
        data_dir: Root takes directory
        annotations_path: Path to procedure_understanding JSON
        repo_id: Repository identifier (e.g., user/ego_exo_lerobot)
        push_to_hub: Whether to upload to HuggingFace Hub
        max_episodes: Maximum number of episodes to convert
        num_shards: Number of shards for distributed processing
        shard_index: Index of this shard (0 to num_shards-1)
    """
    # Discover episodes from annotations
    episodes = discover_episodes(annotations_path, data_dir)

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

    for episode_info in tqdm(episodes, desc="Converting episodes"):
        ego_frames = extract_frames_from_video(episode_info["ego_video_path"])
        exo_frames = extract_frames_from_video(episode_info["exo_video_path"])

        # Truncate to common length
        min_len = min(len(ego_frames), len(exo_frames))
        ego_frames = ego_frames[:min_len]
        exo_frames = exo_frames[:min_len]

        if min_len < MIN_EPISODE_FRAMES:
            skipped_count += 1
            logging.debug(f"Skipping {episode_info['take_name']}: only {min_len} frames")
            continue

        task = episode_info["scenario"]

        for ego_frame, exo_frame in zip(ego_frames, exo_frames):
            lerobot_dataset.add_frame({
                "observation.images.ego": ego_frame,
                "observation.images.exo": exo_frame,
                "task": task,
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
        help="Root takes directory (e.g., .cache/data/takes)",
    )
    parser.add_argument(
        "--annotations_path",
        type=Path,
        required=True,
        help="Path to procedure_understanding JSON (e.g., procedure_understanding_val.json)",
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
        annotations_path=args.annotations_path,
        repo_id=args.repo_id,
        push_to_hub=args.push_to_hub,
        max_episodes=args.max_episodes,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )


if __name__ == "__main__":
    main()
