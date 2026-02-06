#!/usr/bin/env python
"""
Inference script for the Predictor model.

This script loads episode data saved by generate_observation.py and uses
the Predictor model to predict future frames.

Usage:
    python eval/predictor_inference.py \
        --episode_path samples/episode_data.pt \
        --checkpoint_path checkpoints/predictor/checkpoint_latest.pt \
        --output_path samples/predictions.pt
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import trange

from models import PredictorConfig
from models.predictor import Predictor


def load_predictor(checkpoint_path: str, device: str = "cuda") -> Predictor:
    """
    Load the Predictor model from a checkpoint.

    Args:
        checkpoint_path: Path to the checkpoint file
        device: Device to load the model on

    Returns:
        Loaded Predictor model
    """
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Extract config from checkpoint
    config_dict = checkpoint.get("config", {})
    model_config_dict = config_dict.get("model_config", {})

    # Remove non-serializable fields
    model_config_dict.pop("dtype", None)

    # Create config
    config = PredictorConfig(**model_config_dict)
    config.device = device

    # Create model
    model = Predictor(config)

    # Load weights
    state_dict = checkpoint["model_state_dict"]

    # Handle compiled model state dict (remove _orig_mod. prefix)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("_orig_mod."):
            new_state_dict[k[len("_orig_mod.") :]] = v
        else:
            new_state_dict[k] = v

    model.load_state_dict(new_state_dict)
    model.to(device)
    model.eval()

    print(f"Loaded model with config: horizon={config.horizon}, horizon_skip={config.horizon_skip}")
    return model


def preprocess_observations(
    observations: list,
    horizon: int,
    horizon_skip: int,
    start_frame: int = 0,
    image_size: tuple[int, int] = (224, 224),
) -> dict[str, torch.Tensor]:
    """
    Preprocess observations from episode data for the Predictor model.

    Follows the delta_timestamps pattern from data/loader.py:
        image_key: [t / fps for t in range(-horizon, horizon, horizon_skip)]

    This means we select frames from (start_frame - horizon) to (start_frame + horizon)
    with step horizon_skip, giving us both history and future frames.

    Args:
        observations: List of raw observation dictionaries from episode data
        horizon: Number of frames in the horizon window
        horizon_skip: Frame skip interval
        start_frame: The "current" frame index (t=0 reference point)
        image_size: Target image size (H, W)

    Returns:
        Dictionary with preprocessed observation tensors
    """
    # Extract images from observations
    images = []
    is_processed_format = False

    # Debug: print keys of first observation
    if observations:
        print(f"Observation keys: {list(observations[0].keys())}")

    for i, obs in enumerate(observations):
        img = None

        # Try processed observation format (observation.images.*)
        for key in obs.keys():
            if key.startswith("observation.images."):
                img = obs[key]
                is_processed_format = True
                # Handle tensor format
                if isinstance(img, torch.Tensor):
                    img = img.cpu().numpy()
                # Handle batch dimension
                if img.ndim == 4:
                    img = img[0]  # Remove batch dim
                # Handle CHW format -> HWC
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
                break

        # Try raw observation format (pixels dict)
        if img is None and "pixels" in obs:
            pixels = obs["pixels"]
            if isinstance(pixels, dict):
                # Get the first camera view (typically 'image' or agentview)
                for cam_name in ["image", "agentview_image"]:
                    if cam_name in pixels:
                        img = pixels[cam_name]
                        break
                else:
                    # Use first available camera
                    img = list(pixels.values())[0]
            else:
                img = pixels

            # Handle batch dimension
            if isinstance(img, np.ndarray):
                if img.ndim == 4:
                    img = img[0]  # Remove batch dim

        if img is not None:
            if i == 0:
                print(f"First image - shape: {img.shape}, dtype: {img.dtype}, range: [{img.min()}, {img.max()}]")
            images.append(img)

    # Select frames following delta_timestamps pattern: range(-horizon, horizon, horizon_skip)
    # This gives frames relative to start_frame from -horizon to +horizon
    relative_indices = list(range(-horizon, horizon, horizon_skip))
    selected_indices = [start_frame + idx for idx in relative_indices]

    # Ensure indices are within bounds
    min_needed = min(selected_indices)
    max_needed = max(selected_indices)
    if min_needed < 0:
        print(f"Warning: Need frame {min_needed}, adjusting start_frame")
        # Shift all indices to be non-negative
        shift = -min_needed
        selected_indices = [idx + shift for idx in selected_indices]
    if max_needed >= len(images):
        print(f"Warning: Not enough frames. Need up to {max_needed}, have {len(images)}")
        # Clamp to available frames
        selected_indices = [min(max(0, idx), len(images) - 1) for idx in selected_indices]

    print(f"Image indices (relative to t=0): {relative_indices}")
    print(f"Image indices (absolute): {selected_indices}")

    selected_images = [images[i] for i in selected_indices]

    # Resize and normalize images
    processed_images = []
    for img in selected_images:
        # Flip for LIBERO (upside down) - skip if already processed by LeRobot
        if not is_processed_format:
            img = img[::-1, ::-1].copy()

        # Resize
        if img.shape[:2] != image_size:
            img = cv2.resize(img, (image_size[1], image_size[0]))

        # Normalize to [-1, 1]
        img = img.astype(np.float32) / 127.5 - 1.0

        processed_images.append(img)

    # Stack and convert to tensor [B, T, H, W, C]
    images_tensor = torch.from_numpy(np.stack(processed_images, axis=0))
    images_tensor = images_tensor.unsqueeze(0)  # Add batch dimension

    return {"image": images_tensor}


def preprocess_actions(
    actions: np.ndarray,
    horizon: int,
    horizon_skip: int,
    start_frame: int = 0,
) -> torch.Tensor:
    """
    Preprocess actions from episode data.

    Follows the delta_timestamps pattern from data/loader.py:
        action_key: [t / fps for t in range(0, horizon, horizon_skip)]

    This means we select actions from start_frame to start_frame + horizon
    with step horizon_skip (future actions only).

    Args:
        actions: Action array of shape (n_steps, batch, action_dim) or (n_steps, action_dim)
        horizon: Number of frames in the horizon window
        horizon_skip: Frame skip interval
        start_frame: The "current" frame index (t=0 reference point)

    Returns:
        Action tensor of shape [B, T, action_dim]
    """
    # Handle different shapes
    if actions.ndim == 3:
        actions = actions[:, 0, :]  # (n_steps, action_dim)

    # Select actions following delta_timestamps pattern: range(0, horizon, horizon_skip)
    # This gives future actions only, starting from start_frame
    relative_indices = list(range(0, horizon, horizon_skip))
    selected_indices = [start_frame + idx for idx in relative_indices]

    # Ensure indices are within bounds
    max_needed = max(selected_indices)
    if max_needed >= len(actions):
        print(f"Warning: Not enough actions. Need up to {max_needed}, have {len(actions)}")
        # Clamp to available actions
        selected_indices = [min(idx, len(actions) - 1) for idx in selected_indices]

    print(f"Action indices (relative to t=0): {relative_indices}")
    print(f"Action indices (absolute): {selected_indices}")

    selected_actions = actions[selected_indices]
    # print("Actions", selected_actions)

    # Convert to tensor [B, T, action_dim]
    actions_tensor = torch.from_numpy(selected_actions).float()
    actions_tensor = actions_tensor.unsqueeze(0)  # Add batch dimension

    return actions_tensor


def preprocess_state(robot_states: list, start_frame: int = 0) -> torch.Tensor | None:
    """
    Preprocess robot state from episode data.

    Args:
        robot_states: List of robot state dictionaries
        start_frame: Starting frame index

    Returns:
        State tensor of shape [B, state_dim] or None
    """
    if not robot_states or start_frame >= len(robot_states):
        return None

    state = robot_states[start_frame]

    # Handle tensor format (from processed observations)
    if isinstance(state, torch.Tensor):
        state_tensor = state.float()
        # Remove batch dimension if present, then add back
        if state_tensor.ndim > 1:
            state_tensor = state_tensor.squeeze(0)
        state_tensor = state_tensor.unsqueeze(0)  # Add batch dimension [1, state_dim]
        return state_tensor

    # Handle numpy array format
    if isinstance(state, np.ndarray):
        state_tensor = torch.from_numpy(state).float()
        if state_tensor.ndim > 1:
            state_tensor = state_tensor.squeeze(0)
        state_tensor = state_tensor.unsqueeze(0)
        return state_tensor

    # Handle dict format (legacy raw observations)
    # Extract relevant state components (ensure all are 1D)
    state_components = []

    def to_flat_array(x):
        """Convert to flat 1D numpy array."""
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            x = x.cpu().numpy()
        if isinstance(x, np.ndarray):
            return x.flatten()
        return np.array([x]).flatten()

    if "eef" in state:
        eef = state["eef"]
        if "pos" in eef and eef["pos"] is not None:
            state_components.append(to_flat_array(eef["pos"]))
        if "quat" in eef and eef["quat"] is not None:
            state_components.append(to_flat_array(eef["quat"]))

    if "gripper" in state:
        gripper = state["gripper"]
        if "qpos" in gripper and gripper["qpos"] is not None:
            # Use first element of gripper qpos as scalar
            qpos = to_flat_array(gripper["qpos"])
            if qpos is not None:
                state_components.append(qpos[:1])  # Just first element

    if not state_components:
        return None

    # Concatenate state components (all should be 1D now)
    state_array = np.concatenate(state_components)
    state_tensor = torch.from_numpy(state_array).float()
    state_tensor = state_tensor.unsqueeze(0)  # Add batch dimension

    return state_tensor


def run_inference(
    model: Predictor,
    episode_data: dict,
    start_frame: int = 0,
    device: str = "cuda",
    decode_to_images: bool = True,
) -> dict:
    """
    Run inference on episode data.

    Args:
        model: Predictor model
        episode_data: Episode data dictionary
        start_frame: Starting frame index
        device: Device to run inference on
        decode_to_images: Whether to decode predictions to images

    Returns:
        Dictionary with predictions and metadata
    """
    config = model.config
    horizon = config.horizon
    horizon_skip = config.horizon_skip

    # Get observations (try multiple keys for compatibility)
    observations = episode_data.get("observations", [])
    if not observations:
        observations = episode_data.get("observations_raw", [])
    if not observations:
        observations = episode_data.get("observations_processed", [])
    actions = episode_data.get("actions", None)
    robot_states = episode_data.get("robot_states", None)

    if not observations:
        raise ValueError("No observations found in episode data")

    # Preprocess inputs
    print("Preprocessing observations...")
    obs_tensor = preprocess_observations(
        observations,
        horizon=horizon,
        horizon_skip=horizon_skip,
        start_frame=start_frame,
    )
    obs_tensor = {k: v.to(device) for k, v in obs_tensor.items()}

    # Preprocess actions
    actions_tensor = None
    if actions is not None:
        print("Preprocessing actions...")
        actions_tensor = preprocess_actions(
            actions,
            horizon=horizon,
            horizon_skip=horizon_skip,
            start_frame=start_frame,
        )
        actions_tensor = actions_tensor.to(device)

    # Preprocess state
    state_tensor = None
    if robot_states:
        print("Preprocessing state...")
        state_tensor = preprocess_state(robot_states, start_frame=start_frame)
        if state_tensor is not None:
            # Pad or truncate to match expected state_dim
            if state_tensor.shape[-1] < config.state_dim:
                padding = torch.zeros(
                    state_tensor.shape[0], config.state_dim - state_tensor.shape[-1]
                )
                state_tensor = torch.cat([state_tensor, padding], dim=-1)
            elif state_tensor.shape[-1] > config.state_dim:
                state_tensor = state_tensor[:, : config.state_dim]
            state_tensor = state_tensor.to(device)

    print(f"Input shapes - obs: {obs_tensor['image'].shape}, actions: {actions_tensor.shape if actions_tensor is not None else None}, state: {state_tensor.shape if state_tensor is not None else None}")

    # Run inference
    print("Running inference...")
    with torch.inference_mode():
        predictions = model.predict_future(
            observation=obs_tensor,
            actions=actions_tensor,
            state=state_tensor,
            decode_to_images=decode_to_images,
        )

    # Move predictions to CPU
    predictions = predictions.cpu()

    # Extract ground truth future frames for comparison
    # Image tensor follows range(-horizon, horizon, horizon_skip):
    #   - First h frames (indices 0 to h-1): history from t=-horizon to t=0
    #   - Next h frames (indices h to 2h-1): future from t=0 to t=horizon
    # where h = horizon // horizon_skip
    h = horizon // horizon_skip
    gt_future = obs_tensor["image"][0, h : h * 2].cpu()
    input_history = obs_tensor["image"][0, :h].cpu()

    print(f"History frames: {h}, Future frames: {h}")
    print(f"Input history shape: {input_history.shape}, GT future shape: {gt_future.shape}")
    print(f"Predictions shape: {predictions.shape}")

    return {
        "predictions": predictions,  # [B, h, H, W, C] if decoded
        "ground_truth": gt_future,  # [h, H, W, C]
        "input_history": input_history,  # [h, H, W, C]
        "start_frame": start_frame,
        "horizon": horizon,
        "horizon_skip": horizon_skip,
        "num_frames": h,
    }


def save_predictions_video(
    predictions: dict,
    output_path: str,
    fps: int = 10,
) -> None:
    """
    Save predictions and ground truth as a comparison video.

    Args:
        predictions: Dictionary with predictions and ground truth
        output_path: Path to save the video
        fps: Frames per second
    """
    pred_images = predictions["predictions"][0].numpy()  # [T, H, W, C]
    gt_images = predictions["ground_truth"].numpy()  # [T, H, W, C]
    input_images = predictions["input_history"].numpy()  # [T, H, W, C]

    # Convert from [-1, 1] to [0, 255] uint8
    def to_uint8(img):
        return ((img + 1) * 127.5).clip(0, 255).astype(np.uint8)

    # Create comparison frames (input | prediction | ground truth)
    frames = []

    # First show input history
    for i, img in enumerate(input_images):
        img_uint8 = to_uint8(img)
        # Create blank placeholders for pred and gt
        blank = np.zeros_like(img_uint8)
        combined = np.concatenate([img_uint8, blank, blank], axis=1)

        # Add labels
        combined = cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)
        cv2.putText(combined, f"Input {i+1}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(
            combined, "Prediction", (img_uint8.shape[1] + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1
        )
        cv2.putText(
            combined, "Ground Truth", (img_uint8.shape[1] * 2 + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1
        )

        frames.append(combined)

    # Then show predictions vs ground truth
    for i, (pred, gt) in enumerate(zip(pred_images, gt_images)):
        pred_uint8 = to_uint8(pred)
        gt_uint8 = to_uint8(gt)

        # Use last input as reference
        input_uint8 = to_uint8(input_images[-1])

        combined = np.concatenate([input_uint8, pred_uint8, gt_uint8], axis=1)

        # Add labels
        combined = cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)
        cv2.putText(combined, "Last Input", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(
            combined, f"Pred {i+1}", (pred_uint8.shape[1] + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
        )
        cv2.putText(
            combined, f"GT {i+1}", (pred_uint8.shape[1] * 2 + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1
        )

        frames.append(combined)

    # Write video
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for frame in frames:
        out.write(frame)

    out.release()
    print(f"Saved comparison video to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Run Predictor inference on episode data")
    parser.add_argument(
        "--episode_path",
        type=str,
        default="samples/episode_data.pt",
        help="Path to the saved episode data (.pt file)",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path to the Predictor checkpoint",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="samples/predictions.pt",
        help="Path to save predictions (.pt file)",
    )
    parser.add_argument(
        "--video_path",
        type=str,
        default=None,
        help="Path to save comparison video (optional)",
    )
    parser.add_argument(
        "--start_frame",
        type=int,
        default=0,
        help="Starting frame index in the episode",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run inference on",
    )
    parser.add_argument(
        "--decode_images",
        action="store_true",
        default=True,
        help="Decode predictions to images (default: True)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
        help="FPS for output video",
    )

    args = parser.parse_args()

    # Load episode data
    print(f"Loading episode data from {args.episode_path}")
    episode_data = torch.load(args.episode_path, weights_only=False)

    print(f"Episode: suite={episode_data.get('suite')}, task_id={episode_data.get('task_id')}")
    print(f"Task: {episode_data.get('task_description')}")
    print(f"Steps: {episode_data.get('n_steps')}")

    # Load model
    model = load_predictor(args.checkpoint_path, device=args.device)

    # Run inference
    predictions = run_inference(
        model=model,
        episode_data=episode_data,
        start_frame=args.start_frame,
        device=args.device,
        decode_to_images=args.decode_images,
    )

    # Save predictions
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(predictions, output_path)
    print(f"Saved predictions to {output_path}")

    # Save comparison video if requested
    if args.video_path:
        video_path = Path(args.video_path)
        video_path.parent.mkdir(parents=True, exist_ok=True)
        save_predictions_video(predictions, str(video_path), fps=args.fps)

    # Print summary
    print("\nInference Summary:")
    print(f"  Start frame: {args.start_frame}")
    print(f"  Horizon: {predictions['horizon']}")
    print(f"  Horizon skip: {predictions['horizon_skip']}")
    print(f"  Prediction shape: {predictions['predictions'].shape}")


if __name__ == "__main__":
    main()
