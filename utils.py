import torch
import random
from sentence_transformers import SentenceTransformer, util
from torch.utils.data import DataLoader

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


def weighted_sample_episodes(episodes, weights, num_samples):
    """Sample episodes with replacement based on weights"""
    if len(episodes) != len(weights):
        raise ValueError("Number of episodes must match number of weights")

    # Normalize weights
    total_weight = sum(weights)
    normalized_weights = [w / total_weight for w in weights]

    # Sample episodes with replacement
    sampled_episodes = random.choices(episodes, weights=normalized_weights, k=num_samples)
    return sampled_episodes


def encode_dataset(dataset, policy, device, batch_size=32):
    """Encode a dataset using the policy's vision model"""
    dataloader = DataLoader(dataset, batch_size=batch_size)
    camera = dataset.meta.camera_keys[0]

    state_key, action_key = None, None
    sample_keys = list(dataset[0].keys())
    for key in sample_keys:
        if "state" in key.lower():
            state_key = key
        elif "action" in key.lower():
            action_key = key
        if state_key is not None and action_key is not None:
            break
    if state_key is None or action_key is None:
        raise ValueError(f"Could not find state or action key in dataset. Available keys: {sample_keys}")

    # Check if dataset is libero - remove "rw" component from state to match action dimensions
    is_libero = "libero" in dataset.repo_id.lower()

    for batch in dataloader:
        state_data = batch[state_key].to(device)

        # For libero datasets, remove the "rw" component (index 6) from state
        # This transforms state from [x, y, z, rx, ry, rz, rw, gripper] to [x, y, z, rx, ry, rz, gripper]
        # to match action format [x, y, z, roll, pitch, yaw, gripper]
        if is_libero:
            state_data = torch.cat([state_data[:, :6], state_data[:, 7:]], dim=1)

        observation = {
            "observation.state": state_data,
            "observation.image": batch[camera].to(device),
            "action": batch[action_key].to(device),
            "task": batch["task"],
        }
        images, _ = policy.prepare_images(observation)
        encoded = policy.model.vlm_with_expert.get_vlm_model().vision_model(
            pixel_values=images[0].to(dtype=policy.model.vlm_with_expert.get_vlm_model().vision_model.dtype),
        ).last_hidden_state
        yield encoded, observation["action"], observation["observation.state"]


def make_prediction(predictor, encoded, action, state, last_pred):
    """Make a prediction and prepare targets for the loss function"""
    # Predict next latent representation
    pred = predictor(encoded.float(), action.unsqueeze(1), state.unsqueeze(1))

    # Handle sequential prediction if available
    if last_pred is not None:
        pred = torch.cat([last_pred.unsqueeze(0), pred], dim=0)
        target_encoded = encoded
    else:
        # Skip first prediction as we don't have a previous frame
        target_encoded = encoded[1:]

    # Save last prediction for next iteration
    last_pred = pred[-1].detach()

    # Remove last prediction as we don't have a target for it
    pred = pred[:-1]

    return pred, target_encoded, last_pred


def save_checkpoint(model, optimizer, epoch, loss, path):
    """Save model checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    torch.save(checkpoint, path)


def load_checkpoint(model, path, optimizer=None):
    """Load model checkpoint with CPU fallback"""
    # Use map_location to handle loading GPU-trained models on CPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch'], checkpoint['loss']


@torch.no_grad()
def prompt_vlm(policy: SmolVLAPolicy, image_hidden_states: torch.Tensor, prompt: str, max_new_tokens: int = 50) -> str:
    """Prompt the VLM with SigLip2 encoded image features and a text prompt. Make sure the VLM model has all layers
    loaded (lerobot/smolvla_base loads 16 layers).

    Args:
        policy (SmolVLAPolicy): The policy containing the VLM model.
        image_hidden_states (torch.Tensor): Encoded image features from the vision model.
        prompt (str): Text prompt to send to the VLM.
        max_new_tokens (int): Maximum number of tokens to generate in response.

    Example usage:
        ```python
        import torch
        from transformers import AutoModelForImageTextToText

        from lerobot.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from utils import prompt_vlm

        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

        policy = SmolVLAPolicy.from_pretrained("artifacts/policy_smolvla-seed_1000-dataset_lerobot_libero_10_image-015000:v1")
        policy.model.vlm_with_expert.vlm = AutoModelForImageTextToText.from_pretrained(
            "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
            torch_dtype=torch.float,
        ).to(device)

        dataset = LeRobotDataset("lerobot/libero_10_image")

        dataset = LeRobotDataset("lerobot/libero_10_image")
        camera = dataset.meta.camera_keys[0]
        observation = {
            "observation.state": dataset[0]["observation.state"].unsqueeze(0).to(device),
            "observation.images.image": dataset[0][camera].unsqueeze(0).to(device),
            "action": dataset[0]["action"].to(device),
            "task": dataset[0]["task"],
        }
        images, img_masks = policy.prepare_images(observation)
        image = images[0]

        vision_model = policy.model.vlm_with_expert.vlm.model.vision_model
        image_hidden_states = (
            vision_model(
                pixel_values=image.to(dtype=vision_model.dtype),
            )
            .last_hidden_state
        )

        response = prompt_vlm(policy, image_hidden_states, prompt=f"Is task \"{dataset[0]['task']}\" complete?")
        print(f"VLM Response: {response}")
        ```
    """
    policy.eval()

    vlm_model = policy.model.vlm_with_expert.vlm
    processor = policy.model.vlm_with_expert.processor

    processed_image_features = vlm_model.model.connector(image_hidden_states)

    prompt = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        },
    ]

    full_image_placeholder = (
            processor.fake_image_token +
            processor.global_image_token +
            processor.image_token * processor.image_seq_len +
            processor.fake_image_token
    )
    base_formatted_prompt = processor.apply_chat_template(
        prompt,
        add_generation_prompt=True
    )
    final_prompt = base_formatted_prompt.replace(
        processor.image_token, full_image_placeholder
    )

    inputs = processor.tokenizer(
        final_prompt,
        return_tensors="pt"
    ).to(vlm_model.device)

    generated_ids = vlm_model.generate(
        **inputs,
        image_hidden_states=processed_image_features,
        max_new_tokens=max_new_tokens,
    )

    generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return generated_text.strip()


def compare_vlm_responses(response_pred: str, response_target: str, model: SentenceTransformer) -> dict:
    """
    Compares two VLM text responses using semantic similarity and keyword matching.
    """
    embedding_1 = model.encode(response_pred, convert_to_tensor=True)
    embedding_2 = model.encode(response_target, convert_to_tensor=True)

    similarity = util.pytorch_cos_sim(embedding_1, embedding_2).item()

    return {"semantic_similarity": similarity}
