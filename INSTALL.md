# RepWAM Installation Guide

## Requirements

- Python 3.10
- CUDA 12.6 for GPU execution
- PyTorch 2.9.0

## Environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 \
  --index-url https://download.pytorch.org/whl/cu126
pip install -e .
```

For finetuning, also install:

```bash
pip install -e '.[train]'
```

RepWAM 1.3B and 5B use PyTorch FlexAttention for training and inference. `flash-attn` is not required.

## Checkpoints

Export the root containing the RepWAM, RepViTok, and PLM3B assets:

```bash
export REPWAM_CHECKPOINT_ROOT=/path/to/ckpts
```

See [README.md](README.md) for the expected layout and launch commands.
