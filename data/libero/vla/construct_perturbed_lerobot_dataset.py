#!/usr/bin/env python
"""Construct a perturbed LeRobot dataset from LIBERO VLA episodes.

Generates episodes using the VLA policy with random perturbation parameters,
preprocesses observations (image extraction + normalization), and stores as a
LeRobot dataset.

Usage:
    python data/libero/vla/construct_perturbed_lerobot_dataset.py \
        --repo_id user/libero_perturbed \
        --policy_path lerobot/xvla-libero \
        --n_episodes 100 \
        --suites libero_10,libero_spatial,libero_object,libero_goal
"""

import argparse
import itertools
import logging
import os
import random
import time
from copy import deepcopy
from pathlib import Path

os.environ["FFREPORT"] = ""
os.environ["AV_LOG_FORCE_NOCOLOR"] = "1"
os.environ["LIBAV_LOG_LEVEL"] = "quiet"

import av

av.logging.set_level(av.logging.PANIC)

import cv2
import numpy as np
import torch
from tqdm import tqdm, trange

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.utils import add_envs_task, preprocess_observation
from lerobot.policies.factory import make_policy, make_pre_post_processors

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# Task counts per suite (from LIBERO benchmark)
SUITE_TASK_COUNTS = {
    "libero_10": 10,
    "libero_spatial": 10,
    "libero_object": 10,
    "libero_goal": 10,
}

FPS = 10
ROBOT_TYPE = "franka"
IMAGE_SIZE = (224, 224)


def get_features(image_height: int, image_width: int, state_dim: int) -> dict:
    """Get feature definitions for the LeRobot dataset."""
    return {
        "observation.images.primary": {
            "dtype": "video",
            "shape": (image_height, image_width, 3),
            "names": ["height", "width", "channels"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": None,
        },
        "action": {
            "dtype": "float32",
            "shape": (7,),
            "names": {
                "axes": ["x", "y", "z", "roll", "pitch", "yaw", "gripper"],
            },
        },
    }


def extract_frame_image(
    obs: dict,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray | None:
    """Extract a single image from a VLA observation dict.

    Follows the extraction logic from eval/predictor_inference.py:extract_all_images.

    Returns:
        uint8 HWC RGB numpy array of shape (H, W, 3), or None if no image found.
    """
    img = None

    # Try processed observation format (observation.images.*)
    for key in obs.keys():
        if key.startswith("observation.images."):
            img = obs[key]
            if isinstance(img, torch.Tensor):
                img = img.cpu().numpy()
            if img.ndim == 4:
                img = img[0]
            # CHW -> HWC
            if img.ndim == 3 and img.shape[0] in [1, 3]:
                img = np.transpose(img, (1, 2, 0))
            # Convert to uint8
            if img.dtype != np.uint8:
                img_min, img_max = img.min(), img.max()
                if img_max - img_min > 1e-8:
                    img = (img - img_min) / (img_max - img_min) * 255
                else:
                    img = np.zeros_like(img)
                img = img.clip(0, 255).astype(np.uint8)
            break

    # Try raw observation format (pixels dict)
    if img is None and "pixels" in obs:
        pixels = obs["pixels"]
        if isinstance(pixels, dict):
            for cam_name in ["image", "agentview_image"]:
                if cam_name in pixels:
                    img = pixels[cam_name]
                    break
            else:
                img = list(pixels.values())[0]
        else:
            img = pixels
        if isinstance(img, np.ndarray) and img.ndim == 4:
            img = img[0]

    if img is None:
        return None

    # Resize if needed
    if img.shape[:2] != image_size:
        img = cv2.resize(img, (image_size[1], image_size[0]))

    # Ensure uint8
    if img.dtype != np.uint8:
        img = img.clip(0, 255).astype(np.uint8)

    return img


def extract_state(obs: dict) -> np.ndarray | None:
    """Extract robot state from observation dict.

    Returns:
        float32 1D numpy array, or None.
    """
    if "observation.state" in obs:
        state = obs["observation.state"]
        if isinstance(state, torch.Tensor):
            state = state.cpu().numpy()
        return state.flatten().astype(np.float32)
    return None


def generate_single_episode(
    suite: str,
    task_id: int,
    policy,
    policy_cfg,
    policy_path: str,
    env_cfg: LiberoEnvConfig,
    device: str,
    seed: int,
    perturb_prob: float,
    perturb_scale: float,
    max_steps: int | None = None,
) -> dict | None:
    """Generate a single episode using the VLA policy.

    Returns:
        Dict with processed_observations, actions, robot_states, task_description,
        success, n_steps. Or None on failure.
    """
    try:
        envs = make_env(cfg=env_cfg, n_envs=1, use_async_envs=False)
        vec_env = envs[suite][task_id]
    except Exception as e:
        logging.warning(f"Failed to create env for {suite}/task {task_id}: {e}")
        return None

    try:
        # Create preprocessors
        preprocessor_overrides = {
            "device_processor": {"device": str(policy.config.device)},
        }
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy_cfg,
            pretrained_path=policy_path,
            preprocessor_overrides=preprocessor_overrides,
        )
        env_preprocessor, env_postprocessor = make_env_pre_post_processors(
            env_cfg=env_cfg,
            policy_cfg=policy_cfg,
        )

        # Run the episode
        policy.reset()
        observation, info = vec_env.reset(seed=[seed])

        all_processed_observations = []
        all_actions = []

        env_max_steps = vec_env.call("_max_episode_steps")[0]
        if max_steps is None:
            max_steps = env_max_steps

        done = np.array([False])
        step = 0

        while not np.all(done) and step < max_steps:
            # Preprocess observation for policy
            processed_obs = preprocess_observation(observation)
            processed_obs = add_envs_task(vec_env, processed_obs)
            processed_obs = env_preprocessor(processed_obs)
            processed_obs = preprocessor(processed_obs)

            all_processed_observations.append(deepcopy(processed_obs))

            # Get action from policy
            with torch.inference_mode():
                action = policy.select_action(processed_obs)
            action = postprocessor(action)

            # Apply environment postprocessor
            action_transition = {"action": action}
            action_transition = env_postprocessor(action_transition)
            action_env = action_transition["action"]

            # Randomly perturb action
            if perturb_prob > 0 and np.random.rand() < perturb_prob:
                action_env = action_env + torch.randn_like(action_env) * perturb_scale

            all_actions.append(action_env.cpu().numpy().flatten())

            # Step environment
            action_env_numpy = action_env.to("cpu").numpy()
            observation, reward, terminated, truncated, info = vec_env.step(action_env_numpy)

            done = terminated | truncated | done
            step += 1

        # Final observation
        processed_obs = preprocess_observation(observation)
        processed_obs = add_envs_task(vec_env, processed_obs)
        processed_obs = env_preprocessor(processed_obs)
        processed_obs = preprocessor(processed_obs)
        all_processed_observations.append(deepcopy(processed_obs))

        # Get task description
        task_description = ""
        if hasattr(vec_env.envs[0], "task_description"):
            task_description = vec_env.envs[0].task_description
        elif hasattr(vec_env.envs[0], "task"):
            task_description = vec_env.envs[0].task

        # Check success
        success = False
        if "final_info" in info:
            final_info = info["final_info"]
            if isinstance(final_info, dict) and "is_success" in final_info:
                success = bool(final_info["is_success"])

        vec_env.close()

        return {
            "observations": all_processed_observations,
            "actions": all_actions,
            "task_description": task_description,
            "success": success,
            "n_steps": step,
            "suite": suite,
            "task_id": task_id,
            "seed": seed,
            "perturb_prob": perturb_prob,
            "perturb_scale": perturb_scale,
        }
    except Exception as e:
        logging.warning(f"Error generating episode {suite}/task {task_id}: {e}")
        vec_env.close()
        return None


def construct_dataset(
    repo_id: str,
    policy_path: str,
    n_episodes: int,
    suites: list[str],
    device: str = "cuda",
    image_size: int = 224,
    max_steps: int | None = None,
    fps: int = FPS,
    push_to_hub: bool = False,
):
    """Generate perturbed episodes and store as a LeRobot dataset.

    Args:
        repo_id: LeRobot dataset repository ID.
        policy_path: Path to pretrained VLA policy.
        n_episodes: Total number of episodes to generate.
        suites: List of LIBERO suite names.
        device: Torch device.
        image_size: Output image size (square).
        max_steps: Max steps per episode (None = env default).
        fps: Frames per second for the dataset.
        push_to_hub: Whether to upload to HuggingFace Hub after conversion.
    """
    img_size = (image_size, image_size)

    # Build (suite, task_id) cycle
    suite_task_pairs = []
    for suite in suites:
        n_tasks = SUITE_TASK_COUNTS.get(suite, 10)
        for tid in range(n_tasks):
            suite_task_pairs.append((suite, tid))
    logging.info(f"Suite/task pairs: {len(suite_task_pairs)} combinations")

    pair_cycle = itertools.cycle(suite_task_pairs)

    # Load policy once
    logging.info(f"Loading policy from {policy_path}...")
    first_suite = suites[0]
    env_cfg = LiberoEnvConfig(task=first_suite, task_ids=[0], control_mode="absolute")

    policy_cfg = PreTrainedConfig.from_pretrained(policy_path)
    policy_cfg.pretrained_path = policy_path
    policy_cfg.device = device

    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg)
    policy.eval()

    # Determine state dim from a test observation
    logging.info("Running test episode to determine state dimension...")
    test_suite, test_tid = suite_task_pairs[0]
    test_env_cfg = LiberoEnvConfig(
        task=test_suite,
        task_ids=[test_tid],
        control_mode="absolute",
    )
    test_episode = generate_single_episode(
        suite=test_suite,
        task_id=test_tid,
        policy=policy,
        policy_cfg=policy_cfg,
        policy_path=policy_path,
        env_cfg=test_env_cfg,
        device=device,
        seed=0,
        perturb_prob=0.0,
        perturb_scale=0.0,
        max_steps=10,
    )

    if test_episode is None:
        raise RuntimeError("Failed to generate test episode for determining state dim.")

    # Determine state dim
    state_dim = None
    for obs in test_episode["observations"]:
        state = extract_state(obs)
        if state is not None:
            state_dim = len(state)
            break

    if state_dim is None:
        logging.warning("No state found in observations. Dataset will not include state.")

    logging.info(f"State dimension: {state_dim}")

    # Create LeRobot dataset
    features = get_features(image_size, image_size, state_dim or 1)
    if state_dim is None:
        del features["observation.state"]

    lerobot_dataset = LeRobotDataset.create(
        repo_id=repo_id,
        robot_type=ROBOT_TYPE,
        fps=fps,
        features=features,
    )

    # Generate episodes
    start_time = time.time()
    episode_count = 0
    skipped_count = 0

    for ep_idx in tqdm(range(n_episodes), desc="Generating episodes"):
        suite, task_id = next(pair_cycle)

        # Random perturbation parameters
        seed = random.randint(0, 10000)
        # perturb_prob = random.uniform(0, 0.05)
        # perturb_scale = random.uniform(0, 0.2)
        perturb_prob = 0
        perturb_scale = 0

        logging.info(
            f"Episode {ep_idx}: suite={suite}, task={task_id}, "
            f"seed={seed}, perturb_prob={perturb_prob:.3f}, perturb_scale={perturb_scale:.3f}"
        )

        # Create env config for this suite/task
        ep_env_cfg = LiberoEnvConfig(task=suite, task_ids=[task_id], control_mode="absolute")

        episode = generate_single_episode(
            suite=suite,
            task_id=task_id,
            policy=policy,
            policy_cfg=policy_cfg,
            policy_path=policy_path,
            env_cfg=ep_env_cfg,
            device=device,
            seed=seed,
            perturb_prob=perturb_prob,
            perturb_scale=perturb_scale,
            max_steps=max_steps,
        )

        if episode is None:
            skipped_count += 1
            continue

        # Extract and store frames
        observations = episode["observations"]
        actions = episode["actions"]
        task_description = episode["task_description"]
        n_steps = episode["n_steps"]

        for frame_idx in range(n_steps):
            obs = observations[frame_idx]
            img = extract_frame_image(obs, image_size=img_size)
            if img is None:
                logging.warning(f"No image at frame {frame_idx} of episode {ep_idx}, skipping frame.")
                continue

            frame_data = {
                "observation.images.primary": img,
                "action": np.array(actions[frame_idx], dtype=np.float32),
                "task": task_description,
            }

            # Add state if available
            if state_dim is not None:
                state = extract_state(obs)
                if state is not None:
                    frame_data["observation.state"] = state
                else:
                    frame_data["observation.state"] = np.zeros(state_dim, dtype=np.float32)

            lerobot_dataset.add_frame(frame_data)

        lerobot_dataset.save_episode()
        episode_count += 1

    # Finalize
    logging.info("Finalizing dataset...")
    lerobot_dataset.finalize()

    elapsed = time.time() - start_time
    logging.info(f"Dataset construction complete!")
    logging.info(f"  Total episodes: {episode_count}")
    logging.info(f"  Skipped: {skipped_count}")
    logging.info(f"  Time elapsed: {elapsed:.1f}s")

    # Validate
    logging.info("Validating dataset...")
    meta = LeRobotDatasetMetadata(repo_id)
    logging.info(f"  Total episodes in dataset: {meta.total_episodes}")
    logging.info("Validation complete.")

    if push_to_hub:
        logging.info("Pushing to HuggingFace Hub...")
        lerobot_dataset.push_to_hub(
            tags=["libero", "perturbed", "manipulation", "simulation"],
            private=False,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Construct a perturbed LeRobot dataset from LIBERO VLA episodes"
    )
    parser.add_argument(
        "--repo_id",
        type=str,
        required=True,
        help="LeRobot dataset repository ID (e.g., user/libero_perturbed)",
    )
    parser.add_argument(
        "--policy_path",
        type=str,
        default="lerobot/xvla-libero",
        help="Path to pretrained VLA policy (HuggingFace hub or local)",
    )
    parser.add_argument(
        "--n_episodes",
        type=int,
        default=100,
        help="Total number of episodes to generate",
    )
    parser.add_argument(
        "--suites",
        type=str,
        default="libero_10,libero_spatial,libero_object,libero_goal",
        help="Comma-separated list of LIBERO suites",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Torch device",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=224,
        help="Output image size (square)",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Max steps per episode (None = env default)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=FPS,
        help=f"Frames per second for the dataset (default: {FPS})",
    )
    parser.add_argument(
        "--push_to_hub",
        action="store_true",
        help="Upload to HuggingFace Hub after conversion",
    )

    args = parser.parse_args()

    suites = [s.strip() for s in args.suites.split(",") if s.strip()]

    construct_dataset(
        repo_id=args.repo_id,
        policy_path=args.policy_path,
        n_episodes=args.n_episodes,
        suites=suites,
        device=args.device,
        image_size=args.image_size,
        max_steps=args.max_steps,
        fps=args.fps,
        push_to_hub=args.push_to_hub,
    )


if __name__ == "__main__":
    main()
