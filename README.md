# HALlucinator

## Setup

### Install submodules
```bash
git submodule update --init --recursive
```

### Environment setup

```bash
conda create -n hallucinator python=3.11
conda activate hallucinator
cd lerobot
conda install ffmpeg -c conda-forge
pip install -e .
pip install -e ".[smolvla]"
cd ../vjepa2
pip install -e .
```
