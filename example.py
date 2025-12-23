import torch
from models import Predictor, PredictorConfig


def main():
    """Demonstrate basic usage of the Pi0 Predictor."""

    # Set device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Create model configuration
    config = PredictorConfig(
        in_channel=4,
        hidden_size=512,  # Smaller for demo
        num_heads=8,
        num_layers=12,
        video_depth=6,
        horizon=5,
        history_len=5,
        num_denoise_steps=12,
        num_cross_view_layers=2,
        action_dim=32,
        action_horizon=10,
        device=device,
        dtype=torch.float32,
    )

    print("\nModel Configuration:")
    print(f"  Hidden size: {config.hidden_size}")
    print(f"  Num layers: {config.num_layers}")
    print(f"  Num heads: {config.num_heads}")
    print(f"  Horizon: {config.horizon}")
    print(f"  History length: {config.history_len}")

    # Create model
    print("\nInitializing model...")
    model = Predictor(config)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.get_trainable_parameters())
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Frozen parameters (VAE): {total_params - trainable_params:,}")

    # Create dummy data
    batch_size = 2
    image_height = 256
    image_width = 256

    print(f"\nCreating dummy data (batch_size={batch_size})...")

    # Multi-view observations: [B*T, H, W, C] where T = action_horizon
    observation = {
        'base_0_rgb': torch.rand(
            batch_size * config.action_horizon,
            image_height,
            image_width,
            3,
            device=device
        ),
        'wrist_rgb': torch.rand(
            batch_size * config.action_horizon,
            image_height,
            image_width,
            3,
            device=device
        ),
    }

    # Actions: [B, T, action_dim]
    actions = torch.rand(
        batch_size,
        config.action_horizon,
        config.action_dim,
        device=device
    )

    print(f"  Observation views: {list(observation.keys())}")
    print(f"  Image shape: {observation['base_0_rgb'].shape}")
    print(f"  Actions shape: {actions.shape}")

    # Training mode - compute loss
    print("\n" + "="*60)
    print("TRAINING MODE")
    print("="*60)
    model.train()

    print("\nComputing loss...")
    loss = model.compute_loss(observation, actions, train=True)
    print(f"Training loss: {loss.item():.4f}")

    # Inference mode - predict future
    print("\n" + "="*60)
    print("INFERENCE MODE")
    print("="*60)
    model.eval()

    with torch.no_grad():
        print("\nPredicting future (latents)...")
        latent_predictions = model.predict_future(
            observation,
            actions,
            decode_to_images=False
        )
        print(f"Latent predictions shape: {latent_predictions.shape}")
        print(f"Expected: [B={batch_size}, horizon={config.horizon}, N, C=4]")

        print("\nPredicting future (decoded to images)...")
        print("(This may take a while as it uses the VAE decoder...)")
        image_predictions = model.predict_future(
            observation,
            actions,
            decode_to_images=True
        )
        print(f"Image predictions shape: {image_predictions.shape}")
        print(f"Expected: [B={batch_size}, horizon={config.horizon}, H, W, C=3]")
        print(f"Image value range: [{image_predictions.min():.3f}, {image_predictions.max():.3f}]")

    print("\n" + "="*60)
    print("Example completed successfully!")
    print("="*60)


if __name__ == "__main__":
    main()
