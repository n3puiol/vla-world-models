#!/usr/bin/env python
"""
Convert saved episode observations to a video.

This script reads episode data saved by generate_episode.py and creates
a video from the image observations.

Usage:
    python data/libero/vla/episode_to_video.py --input_path samples/episode_data.pt --output_path samples/episode_video.mp4
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch


def extract_images_from_observations(
    observations: list, use_processed: bool = False, flip: bool = True
) -> list[np.ndarray]:
    """
    Extract images from observations list.

    Args:
        observations: List of observation dictionaries
        use_processed: If True, use processed observations (channel-first float),
                      otherwise use raw observations (channel-last uint8)
        flip: If True, flip images vertically and horizontally (for LIBERO env)

    Returns:
        List of image arrays in BGR format for OpenCV
    """
    images = []

    for obs in observations:
        frame_images = []

        if use_processed:
            # Processed observations have keys like "observation.images.image"
            for key, value in obs.items():
                if "images" in key and isinstance(value, (torch.Tensor, np.ndarray)):
                    if isinstance(value, torch.Tensor):
                        img = value.cpu().numpy()
                    else:
                        img = value
                    # Remove batch dimension
                    if img.ndim == 4:
                        img = img[0]
                    # CHW -> HWC
                    if img.ndim == 3 and img.shape[0] in [1, 3]:
                        img = np.transpose(img, (1, 2, 0))
                    # Convert to uint8 [0, 255] from any normalization range
                    if img.dtype != np.uint8:
                        img_min, img_max = img.min(), img.max()
                        if img_max - img_min > 1e-8:
                            img = (img - img_min) / (img_max - img_min) * 255
                        else:
                            img = np.zeros_like(img)
                        img = img.clip(0, 255).astype(np.uint8)
                    if img.shape[-1] == 3:
                        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                    frame_images.append(img)
        else:
            # Raw observations have "pixels" key with nested dict
            if "pixels" in obs:
                pixels = obs["pixels"]
                if isinstance(pixels, dict):
                    for cam_name, img in pixels.items():
                        if isinstance(img, np.ndarray):
                            # Raw images are (B, H, W, C) or (H, W, C) uint8
                            if img.ndim == 4:
                                img = img[0]  # Take first batch element
                            if flip:
                                img = np.ascontiguousarray(img[::-1, ::-1])  # Flip both H and W for LIBERO
                            if img.shape[-1] == 3:
                                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                            frame_images.append(img)
                elif isinstance(pixels, np.ndarray):
                    img = pixels
                    if img.ndim == 4:
                        img = img[0]
                    if flip:
                        img = np.ascontiguousarray(img[::-1, ::-1])  # Flip both H and W for LIBERO
                    if img.shape[-1] == 3:
                        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                    frame_images.append(img)

        if frame_images:
            # Concatenate multiple camera views horizontally
            if len(frame_images) > 1:
                # Ensure all images have the same height
                max_height = max(img.shape[0] for img in frame_images)
                resized = []
                for img in frame_images:
                    if img.shape[0] != max_height:
                        scale = max_height / img.shape[0]
                        new_width = int(img.shape[1] * scale)
                        img = cv2.resize(img, (new_width, max_height))
                    resized.append(img)
                combined = np.concatenate(resized, axis=1)
            else:
                combined = frame_images[0]
            images.append(combined)

    return images


def add_text_overlay(
    image: np.ndarray,
    step: int,
    total_steps: int,
    task_description: str = "",
    success: bool | None = None,
    reward: float | None = None,
) -> np.ndarray:
    """Add text overlay with episode information."""
    img = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    color = (255, 255, 255)  # White
    bg_color = (0, 0, 0)  # Black background

    # Prepare text lines
    lines = [f"Step: {step}/{total_steps}"]
    if task_description:
        # Truncate long descriptions
        max_len = 60
        if len(task_description) > max_len:
            task_description = task_description[:max_len] + "..."
        lines.insert(0, f"Task: {task_description}")
    if reward is not None:
        lines.append(f"Reward: {reward:.4f}")
    if success is not None and step == total_steps:
        status = "SUCCESS" if success else "FAILED"
        lines.append(f"Status: {status}")

    # Draw text with background
    y_offset = 20
    for line in lines:
        text_size = cv2.getTextSize(line, font, font_scale, thickness)[0]
        # Draw background rectangle
        cv2.rectangle(
            img,
            (5, y_offset - text_size[1] - 5),
            (10 + text_size[0], y_offset + 5),
            bg_color,
            -1,
        )
        # Draw text
        cv2.putText(img, line, (8, y_offset), font, font_scale, color, thickness)
        y_offset += text_size[1] + 15

    return img


def create_video(
    images: list[np.ndarray],
    output_path: str,
    fps: int = 30,
    task_description: str = "",
    rewards: np.ndarray | None = None,
    success: bool | None = None,
    add_overlay: bool = True,
) -> None:
    """
    Create a video from a list of images.

    Args:
        images: List of images (BGR format, HWC)
        output_path: Path to save the video
        fps: Frames per second
        task_description: Task description to display
        rewards: Array of rewards per step
        success: Whether the episode was successful
        add_overlay: Whether to add text overlay
    """
    if not images:
        raise ValueError("No images to create video from")

    # Get video dimensions from first image
    height, width = images[0].shape[:2]

    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    total_steps = len(images)

    for i, img in enumerate(images):
        # Ensure image has correct dimensions
        if img.shape[:2] != (height, width):
            img = cv2.resize(img, (width, height))

        # Add overlay
        if add_overlay:
            reward = rewards[i] if rewards is not None and i < len(rewards) else None
            img = add_text_overlay(
                img,
                step=i,
                total_steps=total_steps - 1,
                task_description=task_description,
                success=success if i == total_steps - 1 else None,
                reward=float(reward) if reward is not None else None,
            )

        out.write(img)

    out.release()
    print(f"Video saved to {output_path}")


def episode_to_video(
    input_path: str,
    output_path: str,
    fps: int = 30,
    use_processed: bool = False,
    add_overlay: bool = True,
    flip: bool = True,
) -> None:
    """
    Convert saved episode data to video.

    Args:
        input_path: Path to the saved episode data (.pt file)
        output_path: Path to save the video (.mp4 file)
        fps: Frames per second for the video
        use_processed: Use processed observations instead of raw
        add_overlay: Add text overlay with step info
        flip: Flip images vertically and horizontally (needed for LIBERO)
    """
    print(f"Loading episode data from {input_path}")
    episode_data = torch.load(input_path, weights_only=False)

    # Extract metadata
    suite = episode_data.get("suite", "unknown")
    task_id = episode_data.get("task_id", 0)
    task_description = episode_data.get("task_description", "")
    n_steps = episode_data.get("n_steps", 0)
    success = episode_data.get("success", None)

    print(f"Episode: suite={suite}, task_id={task_id}")
    print(f"Task: {task_description}")
    print(f"Steps: {n_steps}, Success: {success}")

    # Get observations (try multiple keys for compatibility)
    observations = episode_data.get("observations", [])
    if not observations:
        observations = episode_data.get("observations_processed", [])
    if not observations:
        observations = episode_data.get("observations_raw", [])

    if not observations:
        raise ValueError("No observations found in episode data")

    # Auto-detect format: check if observations have processed keys
    first_obs = observations[0]
    has_processed_keys = any(k.startswith("observation.images.") for k in first_obs.keys())
    if has_processed_keys:
        use_processed = True
        flip = False  # Already oriented by LeRobot preprocessing

    # Extract images
    print("Extracting images from observations...")
    images = extract_images_from_observations(observations, use_processed=use_processed, flip=flip)

    if not images:
        raise ValueError("Could not extract any images from observations")

    print(f"Extracted {len(images)} frames")

    # Get rewards if available
    rewards = episode_data.get("rewards", None)
    if rewards is not None:
        # Flatten rewards if needed (n_steps, batch) -> (n_steps,)
        if isinstance(rewards, np.ndarray) and rewards.ndim > 1:
            rewards = rewards[:, 0]

    # Create output directory
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Create video
    print(f"Creating video with {fps} FPS...")
    create_video(
        images=images,
        output_path=str(output_path),
        fps=fps,
        task_description=task_description,
        rewards=rewards,
        success=success,
        add_overlay=add_overlay,
    )

    print(f"\nVideo Summary:")
    print(f"  Input: {input_path}")
    print(f"  Output: {output_path}")
    print(f"  Frames: {len(images)}")
    print(f"  Duration: {len(images) / fps:.2f}s")


def main():
    parser = argparse.ArgumentParser(description="Convert saved episode observations to video")
    parser.add_argument(
        "--input_path",
        type=str,
        default="samples/episode_data.pt",
        help="Path to the saved episode data (.pt file)",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="samples/episode_video.mp4",
        help="Path to save the video (.mp4 file)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,
        help="Frames per second for the video",
    )
    parser.add_argument(
        "--use_processed",
        action="store_true",
        help="Use processed observations instead of raw (default: raw)",
    )
    parser.add_argument(
        "--no_overlay",
        action="store_true",
        help="Disable text overlay",
    )
    parser.add_argument(
        "--no_flip",
        action="store_true",
        help="Disable image flipping (LIBERO images are upside down by default)",
    )

    args = parser.parse_args()

    episode_to_video(
        input_path=args.input_path,
        output_path=args.output_path,
        fps=args.fps,
        use_processed=args.use_processed,
        add_overlay=not args.no_overlay,
        flip=not args.no_flip,
    )


if __name__ == "__main__":
    main()
