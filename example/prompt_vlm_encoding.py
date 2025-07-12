import torch
import argparse
from transformers import AutoModelForImageTextToText

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from utils import prompt_vlm


def load_policy(policy_path: str, vlm_path: str, device: str):
    """Load and initialize the policy model with VLM"""
    policy = SmolVLAPolicy.from_pretrained(policy_path)
    policy.model.vlm_with_expert.vlm = AutoModelForImageTextToText.from_pretrained(
        vlm_path,
        torch_dtype=torch.float,
    ).to(device)
    return policy


def get_observation(dataset: LeRobotDataset, camera: str, device: str, index: int):
    """Get and prepare observation for the specified index"""
    observation = dataset[index]
    observation = {
        "observation.state": observation["observation.state"].unsqueeze(0).to(device),
        "observation.image": observation[camera].unsqueeze(0).to(device),
        "action": observation["action"].to(device),
        "task": observation["task"],
    }
    return observation


def encode_observation(policy: SmolVLAPolicy, observation: dict):
    """Encode observation using the policy's vision model"""
    images, img_masks = policy.prepare_images(observation)
    image = images[0]

    vision_model = policy.model.vlm_with_expert.vlm.model.vision_model
    image_hidden_states = (
        vision_model(
            pixel_values=image.to(dtype=vision_model.dtype),
        )
        .last_hidden_state
    )
    return image_hidden_states


def main(args):
    """Main function to run VLM prompting experiment"""

    # Setup device
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load policy
    policy = load_policy(args.policy_path, args.vlm_path, device)

    # Load dataset
    dataset = LeRobotDataset(args.dataset_path)
    camera = dataset.meta.camera_keys[0]
    print(f"Camera: {camera}")
    print(f"Dataset has {len(dataset)} samples")

    # Get observation
    observation = get_observation(dataset, camera, device, args.index)

    # Encode observation
    image_hidden_states = encode_observation(policy, observation)

    # Prepare prompt
    if args.use_task_in_prompt:
        prompt = f"Is task \"{observation['task']}\" complete?"
    else:
        prompt = args.prompt

    # Get VLM response
    response = prompt_vlm(policy, image_hidden_states, prompt=prompt, max_new_tokens=args.max_new_tokens)

    # Print results
    print(f"Index: {args.index}")
    print(f"Task: {observation['task']}")
    print(f"Prompt: {prompt}")
    print(f"VLM Response: {response}")

    return {
        "index": args.index,
        "task": observation['task'],
        "prompt": prompt,
        "response": response,
        "image_hidden_states": image_hidden_states
    }


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Prompt VLM on SigLIP2 encoded images")

    # Model paths
    parser.add_argument("--policy_path", type=str, default="lerobot/smolvla_base",
                        help="Path to the policy model")
    parser.add_argument("--vlm_path", type=str, default="HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
                        help="Path to the VLM model")

    # Dataset parameters
    parser.add_argument("--dataset_path", type=str, default="danaaubakirova/svla_so100_task4_v3_clean",
                        help="Path to the dataset")
    parser.add_argument("--index", type=int, default=0,
                        help="Index of the observation to process")

    # Prompt parameters
    parser.add_argument("--prompt", type=str, default="Can you describe this image?",
                        help="Custom prompt to use for VLM")
    parser.add_argument("--use_task_in_prompt", action="store_true",
                        help="Use task completion prompt instead of custom prompt")
    parser.add_argument("--max_new_tokens", type=int, default=50,
                        help="Maximum number of tokens to generate in VLM response")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    results = main(args)
