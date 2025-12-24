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
