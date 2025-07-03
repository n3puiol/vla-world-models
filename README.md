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
pip install -e lerobot
pip install -e "lerobot[smolvla]"
pip install -e vjepa2
```
