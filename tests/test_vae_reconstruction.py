"""Test VAE encode/decode reconstruction quality."""

import matplotlib.pyplot as plt
import torch
from diffusers import AutoencoderKL

import hydra
from omegaconf import DictConfig

from data import create_data_loader, DataLoaderConfig, LeRobotDataConfig, ObservationMapping


def test_vae_reconstruction(cfg: DictConfig):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32

    # Load VAE
    print("Loading VAE...")
    vae = AutoencoderKL.from_pretrained(
        "stabilityai/sd-vae-ft-mse",
        torch_dtype=dtype
    ).to(device)
    vae.eval()
    scaling_factor = vae.config.scaling_factor

    # Create data config
    history_len = cfg.history_len
    future_len = cfg.future_len
    action_horizon = history_len + future_len

    data_configs = []
    for ds_cfg in cfg.datasets:
        data_config = LeRobotDataConfig(
            repo_id=ds_cfg.repo_id,
            sequence_keys=list(ds_cfg.sequence_keys),
            norm_stats_dir=ds_cfg.norm_stats_dir,
            obs=ObservationMapping(
                image=ds_cfg.obs.image,
                wrist_image=ds_cfg.obs.wrist_image,
                action=ds_cfg.obs.action,
                state=ds_cfg.obs.state,
                prompt=ds_cfg.obs.prompt,
            )
        )
        data_configs.append(data_config)

    loader_config = DataLoaderConfig(
        batch_size=1,
        num_workers=0,
        shuffle=False,
        pin_memory=False,
        drop_last=True,
    )

    print("Creating data loader...")
    train_loader = create_data_loader(data_configs, loader_config, action_horizon)

    # Get a batch
    batch = next(iter(train_loader))
    observation = batch['observation']

    # Process each view
    for view_name, images in observation.items():
        print(f"\nProcessing view: {view_name}")
        print(f"  Input shape: {images.shape}")  # [B*T, H, W, C]

        # Images from dataloader are in [-1, 1], convert to [0, 1] for VAE
        images_01 = (images + 1.0) / 2.0  # [B*T, H, W, C] in [0, 1]

        # Take first few frames
        num_samples = min(4, images_01.shape[0])
        images_sample = images_01[:num_samples].to(device)

        # Encode
        images_nchw = images_sample.permute(0, 3, 1, 2)  # [N, C, H, W]
        images_normalized = images_nchw * 2.0 - 1.0  # [-1, 1] for VAE

        with torch.no_grad():
            posterior = vae.encode(images_normalized).latent_dist
            latents = posterior.sample() * scaling_factor
            print(f"  Latent shape: {latents.shape}")  # [N, 4, H', W']

            # Decode
            latents_scaled = latents / scaling_factor
            decoded = vae.decode(latents_scaled).sample  # [N, C, H, W] in [-1, 1]

        # Convert back to [0, 1] and NHWC
        decoded = (decoded + 1.0) / 2.0
        decoded = decoded.clamp(0, 1)
        decoded = decoded.permute(0, 2, 3, 1)  # [N, H, W, C]

        # Move to CPU for plotting
        original = images_sample.cpu().numpy()
        reconstructed = decoded.cpu().numpy()

        # Plot side by side
        fig, axes = plt.subplots(2, num_samples, figsize=(4 * num_samples, 8))
        fig.suptitle(f"VAE Reconstruction - {view_name}", fontsize=14)

        for i in range(num_samples):
            axes[0, i].imshow(original[i])
            axes[0, i].set_title(f"Original {i}")
            axes[0, i].axis('off')

            axes[1, i].imshow(reconstructed[i])
            axes[1, i].set_title(f"Reconstructed {i}")
            axes[1, i].axis('off')

        plt.tight_layout()
        plt.savefig(f"vae_reconstruction_{view_name}.png", dpi=150)
        print(f"  Saved: vae_reconstruction_{view_name}.png")

        # Compute reconstruction error
        mse = ((original - reconstructed) ** 2).mean()
        print(f"  MSE: {mse:.6f}")

    plt.show()


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig):
    test_vae_reconstruction(cfg)


if __name__ == "__main__":
    main()
