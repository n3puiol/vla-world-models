import torch
from transformers import AutoModelForImageTextToText

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from utils import prompt_vlm

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

policy = SmolVLAPolicy.from_pretrained("lerobot/smolvla_base")
policy.model.vlm_with_expert.vlm = AutoModelForImageTextToText.from_pretrained(
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    torch_dtype=torch.float,
).to(device)

dataset = LeRobotDataset("danaaubakirova/svla_so100_task4_v3_clean")
camera = dataset.meta.camera_keys[0]
print(f"Camera: {camera}")
observation = dataset[0]
observation = {
    "observation.state": observation["observation.state"].unsqueeze(0).to(device),
    "observation.image": observation[camera].unsqueeze(0).to(device),
    "action": observation["action"].to(device),
    "task": observation["task"],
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

response = prompt_vlm(policy, image_hidden_states, prompt=f"Is task \"{observation['task']}\" complete?")
print(f"VLM Response: {response}")
