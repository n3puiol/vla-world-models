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
