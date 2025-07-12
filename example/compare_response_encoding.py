import torch
import argparse
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn

from sentence_transformers import SentenceTransformer
from transformers import AutoModelForImageTextToText

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from models.ac_predictor import vit_ac_predictor
from utils import prompt_vlm, load_checkpoint, compare_vlm_responses


def display_original_image(observation, camera: str, start_index: int, save_path: str = None):
    """Display the original image from the observation"""
    # Get the image tensor and convert to numpy
    image_tensor = observation[camera].squeeze(0)  # Remove batch dimension

    # Convert from tensor to numpy and handle different formats
    if image_tensor.dtype == torch.uint8:
        image_np = image_tensor.cpu().numpy()
    else:
        # If it's float, assume it's in [0, 1] range and convert to [0, 255]
        image_np = (image_tensor.cpu().numpy() * 255).astype(np.uint8)

    # Handle different channel arrangements (CHW vs HWC)
    if image_np.shape[0] == 3:  # CHW format
        image_np = np.transpose(image_np, (1, 2, 0))  # Convert to HWC

    # Display the image
    plt.figure(figsize=(8, 6))
    plt.imshow(image_np)
    plt.title(f"Original Image - Frame {start_index}")
    plt.axis('off')

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"Image saved to: {save_path}")

    plt.show()
    plt.close()


def load_models(
        policy_path: str,
        vlm_path: str,
        predictor_path: str,
        img_height: int,
        img_width: int,
        predictor_depth: int,
        embed_dim: int,
        patch_size: int,
        num_frames: int,
        action_dim: int,
        device: str
):
    """Load and initialize all required models"""
    # Load policy
    policy = SmolVLAPolicy.from_pretrained(policy_path)
    policy.model.vlm_with_expert.vlm = AutoModelForImageTextToText.from_pretrained(
        vlm_path,
        torch_dtype=torch.float,
    ).to(device)

    # Load predictor
    predictor = vit_ac_predictor(
        img_size=(img_height, img_width),
        depth=predictor_depth,
        action_embed_dim=action_dim,
        predictor_embed_dim=embed_dim,
        patch_size=patch_size,
        num_frames=num_frames
    ).to(device)

    epoch, loss = load_checkpoint(predictor, predictor_path)
    print(f"Loaded predictor from epoch {epoch} with loss {loss}")

    return policy, predictor


def get_encoded_observation(
        dataset: LeRobotDataset,
        policy: SmolVLAPolicy,
        camera: str,
        device: str,
        idx: int,
        skip_encoding: bool = False
):
    """Get encoded observation for a specific index"""
    observation = dataset[idx]
    observation = {
        "observation.state": observation["observation.state"].unsqueeze(0).to(device),
        "observation.image": observation[camera].unsqueeze(0).to(device),
        "action": observation["action"].unsqueeze(0).to(device),
        "task": observation["task"],
    }

    if skip_encoding:
        return observation

    images, img_masks = policy.prepare_images(observation)
    image = images[0]

    vision_model = policy.model.vlm_with_expert.vlm.model.vision_model
    image_hidden_states = (
        vision_model(
            pixel_values=image.to(dtype=vision_model.dtype),
        )
        .last_hidden_state
    )
    return image_hidden_states, observation


def predict_future_encoding(
        predictor,
        initial_encoded: torch.Tensor,
        dataset: LeRobotDataset,
        policy: SmolVLAPolicy,
        camera: str,
        device: str,
        start_index: int,
        steps_ahead: int
):
    """Predict future encoding using the predictor model"""
    pred = initial_encoded.float()

    for j in range(steps_ahead):
        obs = get_encoded_observation(dataset, policy, camera, device, start_index + j, skip_encoding=True)
        pred = predictor(pred, obs["action"].unsqueeze(1), obs["observation.state"].unsqueeze(1))

    return pred


def compare_encodings(
        policy: SmolVLAPolicy,
        encoded: torch.Tensor,
        target_encoded: torch.Tensor,
        predicted_encoded: torch.Tensor,
        prompt: str,
        max_new_tokens: int = 50
):
    """Compare original, target, and predicted encodings using VLM responses"""
    response_original = prompt_vlm(policy, encoded, prompt=prompt, max_new_tokens=max_new_tokens)
    response_target = prompt_vlm(policy, target_encoded, prompt=prompt, max_new_tokens=max_new_tokens)
    response_pred = prompt_vlm(policy, predicted_encoded, prompt=prompt, max_new_tokens=max_new_tokens)

    return response_original, response_target, response_pred


def run_single_prompt(
        policy: SmolVLAPolicy,
        predictor,
        dataset: LeRobotDataset,
        similarity_model: SentenceTransformer,
        camera: str,
        action_dim: int,
        device: str,
        prompt: str,
        args
):
    """Run the encoding comparison experiment for a single prompt"""
    # Get encoded observations
    encoded, obs = get_encoded_observation(dataset, policy, camera, device, args.start_index)
    target_encoded, target_obs = get_encoded_observation(dataset, policy, camera, device,
                                                         args.start_index + args.steps_ahead)

    # Predict future encoding
    predicted_encoded = predict_future_encoding(
        predictor, encoded, dataset, policy, camera, device, args.start_index, args.steps_ahead
    )

    # Calculate L1 loss between target and predicted encodings (same as in train.py)
    criterion = nn.L1Loss()
    encoding_loss = criterion(predicted_encoded, target_encoded)

    # Compare encodings using VLM
    response_original, response_target, response_pred = compare_encodings(
        policy, encoded, target_encoded, predicted_encoded, prompt, args.max_new_tokens
    )

    separator = "=" * 60
    section_sep = "-" * 60

    print(f"\n{separator}\nPrompt: {prompt}\n{section_sep}")
    print(f"L1 Loss (Target vs Predicted): {encoding_loss.item():.6f}\n{section_sep}")
    print(f"Original Response [Frame {args.start_index}]:\n{response_original}\n{section_sep}")
    print(f"Target Response [Frame {args.start_index + args.steps_ahead}]:\n{response_target}\n{section_sep}")
    print(f"Predicted Response [Frame {args.start_index + args.steps_ahead}]:\n{response_pred}\n{separator}")

    # Calculate semantic similarity using the compare_vlm_responses function
    similarity_target_predicted = compare_vlm_responses(response_target, response_pred, similarity_model)

    print(f"\n{separator}\nSemantic Similarity Analysis\n{section_sep}")
    print(f"Target vs Predicted:\n{similarity_target_predicted}\n{separator}")

    return {
        "prompt": prompt,
        "encoding_loss": encoding_loss.item(),
        "original_response": response_original,
        "target_response": response_target,
        "predicted_response": response_pred,
        "encoded": encoded,
        "target_encoded": target_encoded,
        "predicted_encoded": predicted_encoded,
        "similarity_target_predicted": similarity_target_predicted,
    }


def main(args):
    """Main function to run the encoding comparison experiment"""

    # Setup device
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    # Disable gradients for inference
    torch.set_grad_enabled(False)

    # Load semantic similarity model
    similarity_model = SentenceTransformer(args.semantic_similarity_path)

    # Load dataset
    dataset = LeRobotDataset(args.dataset_path)
    camera = dataset.meta.camera_keys[0]
    action_dim = dataset.features['action']['shape'][0]
    task = dataset[args.start_index]["task"]
    print(f"Camera: {camera}")
    print(f"Action dimension: {action_dim}")

    # Load models (only once)
    policy, predictor = load_models(
        args.policy_path, args.vlm_path, args.predictor_path, args.img_height, args.img_width,
        args.predictor_depth, args.embed_dim, args.patch_size, args.num_frames, action_dim, device
    )

    # Display the original image if the flag is set
    if args.show_image:
        display_original_image(dataset[args.start_index], camera, args.start_index)

    # Define all prompts
    all_prompts = [
        "Describe all the objects you can see.",
        "What color is the cube on the left?",
        "Identify the shape of the object closest to the gripper.",
        "Is there a box in the scene? If so, what color is it?",
        "Describe the position of the robot's gripper relative to the table.",
        "Which object is farthest from the robot arm?",
        "Is the robot's gripper currently open or closed?",
        "Describe the current posture of the robot arm.",
        f"Is the following task complete: \"{task}\"?",
        "What is the likely goal of the robot in this scene?",
        f"Based on what you see, what should the next step be to complete the task: \"{task}\"?",
        "What might happen if the gripper closes now?",
        "Is there anything wrong or out of place in this image?",
    ]

    # Run experiments
    if args.run_all_prompts:
        print("Running all prompts...")
        results = []
        for i, prompt in enumerate(all_prompts):
            print(f"\n{'=' * 80}")
            print(f"Running prompt {i + 1}/{len(all_prompts)}: {prompt}")
            print('=' * 80)

            result = run_single_prompt(
                policy, predictor, dataset, similarity_model, camera, action_dim, device, prompt, args
            )
            results.append(result)

        return results
    else:
        # Run single prompt
        return run_single_prompt(
            policy, predictor, dataset, similarity_model, camera, action_dim, device, args.prompt, args
        )


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Compare predicted and target encodings using VLM responses")

    # Model paths
    parser.add_argument("--policy_path", type=str, default="lerobot/smolvla_base",
                        help="Path to the policy model")
    parser.add_argument("--vlm_path", type=str, default="HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
                        help="Path to the VLM model")
    parser.add_argument("--predictor_path", type=str,
                        default="../outputs/train/predictor_20250704_175805/predictor_best.pt",
                        help="Path to the trained predictor model")
    parser.add_argument("--semantic_similarity_path", type=str, default="paraphrase-MiniLM-L6-v2",
                        help="Path to the semantic similarity model")

    # Dataset parameters
    parser.add_argument("--dataset_path", type=str, default="lerobot/svla_so101_pickplace",
                        help="Path to the dataset")

    # Model architecture parameters
    parser.add_argument("--img_height", type=int, default=512,
                        help="Image height for the predictor model")
    parser.add_argument("--img_width", type=int, default=512,
                        help="Image width for the predictor model")
    parser.add_argument("--predictor_depth", type=int, default=8,
                        help="Depth of the predictor model")
    parser.add_argument("--embed_dim", type=int, default=768,
                        help="Dimension of the predictor embeddings")
    parser.add_argument("--patch_size", type=int, default=16,
                        help="Patch size for vision model")
    parser.add_argument("--num_frames", type=int, default=64,
                        help="Number of frames to predict")

    # Experiment parameters
    parser.add_argument("--start_index", type=int, default=0,
                        help="Starting frame index for comparison")
    parser.add_argument("--steps_ahead", type=int, default=1,
                        help="Number of steps ahead to predict")
    parser.add_argument("--prompt", type=str, default="Can you describe this image?",
                        help="Prompt to use for VLM comparison")
    parser.add_argument("--max_new_tokens", type=int, default=50,
                        help="Maximum number of tokens to generate in VLM response")

    parser.add_argument("--run_all_prompts", action="store_true",
                        help="Run all prompts. Overrides --prompt.")
    parser.add_argument("--show_image", action="store_true",
                        help="Display the original image at the start of the script.")

    return parser.parse_args()


"""
Example suggested prompts:
- "Describe all the objects you can see."
- "What color is the cube on the left?"
- "Identify the shape of the object closest to the gripper."
- "Is there a box in the scene? If so, what color is it?"
- "Where is the red block in relation to the blue block?"
- "Describe the position of the robot's gripper relative to the table."
- "Is the green cube inside or outside the container?"
- "Which object is farthest from the robot arm?"
- "Is the robot's gripper currently open or closed?"
- "Describe the current posture of the robot arm."
- "Is the task complete?"
- "What is the likely goal of the robot in this scene?"
- "Has the block been successfully picked up?"
- "Based on what you see, what should the next step be to complete the task?"
- "What might happen if the gripper closes now?"
- "Is there anything wrong or out of place in this image?"
- "Why might the robot have failed to grasp the object?"
- "If the blue block were moved to the left, could the robot still reach it?"
"""
if __name__ == "__main__":
    args = parse_args()
    results = main(args)
