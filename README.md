# HALlucinator

![Diagram description](./images/diagram.png)

A latent predictor model for vision-language-action (VLA) policies that learns to predict future latent representations in the embedding space of pre-trained models like SmolVLA. This project combines visual perception with action prediction to enable better understanding of robot behavior sequences.

## Project Overview

HALlucinator trains a Vision Transformer (ViT) based predictor that:
- Takes current visual observations and actions as input
- Predicts future latent representations in the SmolVLA embedding space
- Uses various loss functions (L1, L2, cosine similarity, and combinations) for training
- Supports episodic training with validation splits
- Integrates with Weights & Biases for experiment tracking

The model architecture uses a ViT-based encoder that processes image patches and action embeddings to predict the next latent state representation.

## Setup

```bash
git submodule update --init --recursive
conda create -n hallucinator python=3.11
conda activate hallucinator
conda install ffmpeg=7.1.1 -c conda-forge
pip install -e lerobot
pip install -e "lerobot[smolvla]"
pip install -e vjepa2
pip install -r requirements.txt
```

## Training

### Latent Predictor with Hydra Configuration

The training script uses Hydra for configuration management, making it easy to experiment with different parameters.

#### Basic Training

```bash
# Run with default configuration
python train.py

# Override specific parameters
python train.py loss_function=l2 learning_rate=0.005 epochs=50

# Use different datasets
python train.py dataset_path=lerobot/droid_100
```

#### Loss Function Options

```bash
# L1 Loss (default)
python train.py loss_function=l1

# L2 Loss (Mean Squared Error)
python train.py loss_function=l2

# Cosine Similarity Loss
python train.py loss_function=cosine

# Combined L1 + Cosine Similarity
python train.py loss_function=l1_cosine

# Combined L2 + Cosine Similarity
python train.py loss_function=l2_cosine
```

#### Weights & Biases Integration

```bash
# Enable wandb logging
python train.py use_wandb=true wandb_project=my-experiment

# Enable batch-level logging and model saving
python train.py use_wandb=true wandb_log_batch=true wandb_save_model=true
```

#### Model Architecture Configuration

```bash
# Adjust model parameters
python train.py predictor_depth=12 embed_dim=1024 patch_size=14

# Change image dimensions
python train.py img_height=224 img_width=224

# Modify training parameters
python train.py batch_size=16 epochs=200 learning_rate=0.01
```

### Configuration Files

The project uses Hydra configuration files located in `conf/config.yaml`. You can modify this file to change default parameters or create additional configuration files for different experiments.

### SmolVLA with full VLM (Base Model Training)

```bash
python -m lerobot.scripts.train.py --dataset.repo_id=lerobot/libero_10_image --policy.type=smolvla --output_dir=outputs/train/smolvla_libero10 --batch_size=64 --steps=20000 --save_freq=5000 --job_name=smolvla_libero --policy.device=cuda --policy.num_vlm_layer=-1 --policy.load_vlm_weights=true --wandb.enable=true
```

## Key Features

- **Flexible Loss Functions**: Support for L1, L2, cosine similarity, and their combinations
- **Hydra Configuration**: Easy parameter management and experiment tracking
- **Episodic Training**: Natural handling of robot demonstration episodes
- **Validation Splits**: Automatic train/validation splitting for proper evaluation
- **Checkpoint Management**: Automatic saving of best models and epoch checkpoints
- **Weights & Biases Integration**: Comprehensive experiment tracking and visualization
- **GPU Support**: Automatic CUDA detection and utilization

## Model Architecture

The predictor uses a Vision Transformer architecture that:
- Processes image patches using configurable patch sizes
- Embeds actions into the same dimensional space as visual features
- Uses multi-head attention to predict future latent representations
- Outputs embeddings that match the SmolVLA latent space

## Output Structure

Training outputs are organized as follows:
```
outputs/
├── train/
│   └── predictor_YYYYMMDD_HHMMSS/
│       ├── predictor_epoch_*.pt
│       └── predictor_best.pt
└── hydra/
    └── YYYY-MM-DD/
        └── HH-MM-SS/
            └── .hydra/
```

## Experiment Tracking

The project supports comprehensive experiment tracking through:
- Automatic timestamped output directories
- Hydra configuration logging
- Weights & Biases integration with customizable metrics
- Model checkpointing and best model saving
