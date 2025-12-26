# HALucinator

## Installation
```bash
uv sync
```

## Running

### Default training (viola dataset, default model)
```bash
uv run python scripts/train.py
```  

### Multi-dataset training
```bash
uv run python scripts/train.py --config-name=multi_dataset
```

### Override model and training configs
```bash
uv run python scripts/train.py model=small training=fast
```  

### Override individual parameters
```bash
uv run python scripts/train.py training.batch_size=16 model.hidden_size=512
```  

### Use multi-dataset with small model
```bash
uv run python scripts/train.py --config-name=multi_dataset model=small
```

### Finetuning from a checkpoint
```bash
uv run python scripts/train.py --config-name=libero training.resume_checkpoint="path/to/checkpoint.pt"
```

## Habròk setup
There are issues with uv in Habròk clusters, so to run the code there, please follow these steps:

### Setup conda environment
```bash
module load Miniconda3/22.11.1-1
conda create -n halucinator python=3.11
conda activate halucinator
pip install -e .
```

### Running training
```bash
python scripts/train.py --config-name=multi_dataset model=small
```

