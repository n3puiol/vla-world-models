# HALlucinator

## Setup

```bash
git submodule update --init --recursive
conda create -n hallucinator python=3.11
conda activate hallucinator
conda install ffmpeg=7.1.1 -c conda-forge
pip install -e lerobot
pip install -e "lerobot[smolvla]"
pip install -e vjepa2
```

## Training

### SmolVLA with full VLM

```bash
python -m lerobot.scripts.train.py --dataset.repo_id=lerobot/libero_10_image --policy.type=smolvla --output_dir=outputs/train/smolvla_libero10 --batch_size=64 --steps=20000 --save_freq=5000 --job_name=smolvla_libero --policy.device=cuda --policy.num_vlm_layer=-1 --policy.load_vlm_weights=true --wandb.enable=true
```

### Vjepa2 decoder (assuming VLA model has full VLM)

```bash
python train.py --dataset_path lerobot/droid_100
```