# HALucinator

## Installation

```bash
uv sync
```

## Running

### Default training (viola dataset, default model)

```bash
uv run scripts/train.py
```  

### Multi-dataset training

```bash
uv run scripts/train.py --config-name=multi_dataset
```

### Override model and training configs

```bash
uv run scripts/train.py model=small training=fast
```  

### Override individual parameters

```bash
uv run scripts/train.py training.batch_size=16 model.hidden_size=512
```  

### Use multi-dataset with small model

```bash
uv run scripts/train.py --config-name=multi_dataset model=small
```

### Finetuning from a checkpoint

```bash
uv run scripts/train.py --config-name=libero training.resume_checkpoint="path/to/checkpoint.pt"
```

### Downloading and preparing a LeRobot dataset

If the dataset is in LeRobot v3.0 format, you can compute normalization statistics using the following command:

```bash
python scripts/compute_norm_stats.py --repo-id=your_dataset_repo_id --output-dir=path/to/save/stats # ensure environment has lerobot=>0.4.0
```

If the dataset is in LeRobot v2.1 format, you can convert it to v3.0 format and compute normalization statistics using the following commands:

```bash
python ./scripts/download_dataset.py --repo-id=your_dataset_repo_id --revision=v2.1 # ensure environment has lerobot==0.3.3
python -m lerobot.datasets.v30.convert_dataset_v21_to_v30 --repo-id=your_dataset_repo_id --branch v2.1 --force-conversion --push-to-hub=false # ensure environment has lerobot=>0.4.0
python scripts/compute_norm_stats.py --repo-id=your_dataset_repo_id --output-dir=path/to/save/stats # ensure environment has lerobot=>0.4.0
```

### Evaluate

First generate an observation:

```bash
python eval/generate_observation.py
```

Then run inference using predictor:

```bash
python eval/predictor_inference.py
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
python scripts/train.py --config-name=multi_dataset model=small description=_my_experiment
```

