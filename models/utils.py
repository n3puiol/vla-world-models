import torch
import torchvision.transforms.functional as TF


def apply_augmentations(
        images: torch.Tensor, key: str
) -> torch.Tensor:
    """Apply augmentations to images during training.

    Args:
        images: [B, H, W, C] in range [-1, 1]
        key: The observation key (used to determine augmentation type)

    Returns:
        augmented_images: [B, H, W, C] in range [-1, 1]
    """
    b, h, w, c = images.shape

    # Convert from [-1, 1] to [0, 1] for torchvision transforms
    images = (images + 1.0) / 2.0

    # Convert to NCHW for torchvision transforms
    images = images.permute(0, 3, 1, 2)  # [B, C, H, W]

    augmented = []
    for i in range(b):
        img = images[i]  # [C, H, W]

        if "wrist" not in key:
            # Random crop to 95% then resize back
            crop_h, crop_w = int(h * 0.95), int(w * 0.95)
            top = torch.randint(0, h - crop_h + 1, (1,)).item()
            left = torch.randint(0, w - crop_w + 1, (1,)).item()
            img = TF.crop(img, top, left, crop_h, crop_w)
            img = TF.resize(img, [h, w], antialias=True)

            # Random rotation between -5 and 5 degrees
            angle = torch.empty(1).uniform_(-5, 5).item()
            img = TF.rotate(img, angle)

        # Color jitter
        brightness_factor = 1.0 + torch.empty(1).uniform_(-0.3, 0.3).item()
        contrast_factor = 1.0 + torch.empty(1).uniform_(-0.4, 0.4).item()
        saturation_factor = 1.0 + torch.empty(1).uniform_(-0.5, 0.5).item()

        img = TF.adjust_brightness(img, brightness_factor)
        img = TF.adjust_contrast(img, contrast_factor)
        img = TF.adjust_saturation(img, saturation_factor)

        augmented.append(img)

    images = torch.stack(augmented, dim=0)  # [B, C, H, W]
    # Convert back to NHWC
    images = images.permute(0, 2, 3, 1)  # [B, H, W, C]
    # Clamp to valid range [0, 1] then convert back to [-1, 1]
    images = torch.clamp(images, 0.0, 1.0)
    images = images * 2.0 - 1.0
    return images
