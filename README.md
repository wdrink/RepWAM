<div align="center">
  <h1>RepWAM: World Action Modeling with<br>Representation Visual-Action Tokenizers</h1>

  <p>
    Junke Wang<sup>1</sup> &nbsp;&nbsp;
    Qihang Zhang<sup>2</sup> &nbsp;&nbsp;
    Shuai Yang<sup>2</sup> &nbsp;&nbsp;
    Yiming Luo<sup>2</sup> &nbsp;&nbsp;
    Yujun Shen<sup>2</sup><br>
    Zuxuan Wu<sup>1*</sup> &nbsp;&nbsp;
    Yu-Gang Jiang<sup>1*</sup> &nbsp;&nbsp;
    Yinghao Xu<sup>3,2*</sup>
  </p>

  <p>
    <sup>1</sup>Institute of Trustworthy Embodied AI, Fudan University &nbsp;&nbsp;
    <sup>2</sup>Robbyant, Ant Group
    <br>
    <sup>3</sup>Hong Kong University of Science and Technology
    <br>
    <sup>*</sup>Corresponding authors
  </p>

  <p>
    <a href="https://arxiv.org/abs/2606.13674"><img src="https://img.shields.io/badge/Paper-RepWAM-b31b1b.svg" alt="Paper"></a>
    <a href="https://wdrink.github.io/RepWAM/"><img src="https://img.shields.io/badge/Project-RepWAM-blue.svg" alt="Project"></a>
    <a href="https://huggingface.co/papers/2606.13674"><img src="https://img.shields.io/badge/Hugging%20Face-RepWAM-ffcc4d?logo=huggingface&logoColor=000" alt="Hugging Face"></a>
    <a href="#citation"><img src="https://img.shields.io/badge/BibTeX-Citation-4285F4" alt="Citation"></a>
  </p>
</div>

## Table Of Contents

- [Introduction](#introduction)
- [Highlights](#highlights)
- [Model Zoo](#model-zoo)
- [Quick Start](#quick-start)
  - [Installation](#installation)
  - [RoboTwin2.0 Evaluation](#robotwin20-evaluation)
  - [Finetuning](#finetuning)
- [Method](#method)
  - [Representation Visual-Action Tokenizer](#representation-visual-action-tokenizer)
  - [World Action Model](#world-action-model)
- [Results](#results)
  - [Real-World Manipulation](#real-world-manipulation)
  - [RoboTwin 2.0](#robotwin-20)
  - [Video Generation](#video-generation)
- [Citation](#citation)

## Introduction

RepWAM is a representation-centric world action model built around semantic visual-action tokenization. It first learns RepVAT, a representation visual-action tokenizer, and then trains a causal world action model to predict future states and latent actions under language instructions.

## Highlights

- ⛰️ RepWAM models world dynamics with semantic visual and latent-action tokens.
- ⚡️ RepVAT combines a visual tokenizer with a latent-action tokenizer that captures action-relevant transitions. Notably, RepVAT was adopted in [Lingbot-VA 2.0](https://arxiv.org/abs/2607.08639).
- 🔥 RepWAM performs strongly on real-world manipulation and RoboTwin2.0 evaluation.

## Model Zoo

RepWAM checkpoints are available on Hugging Face. Use the pretrained checkpoints for [finetuning](#finetuning) and the RoboTwin 2.0 finetuned checkpoints for [evaluation](#robotwin20-evaluation).

| Model | Pretrained | RoboTwin 2.0 finetuned |
| --- | --- | --- |
| RepWAM-1.3B | [repwam1.3b_pt](https://huggingface.co/Robbyant-Research/repwam1.3b_pt) | [repwam1.3b_robotwin2.0_ft](https://huggingface.co/Robbyant-Research/repwam1.3b_robotwin2.0_ft) |
| RepWAM-5B | [repwam5b_pt](https://huggingface.co/Robbyant-Research/repwam5b_pt) | [repwam5b_robotwin2.0_ft](https://huggingface.co/Robbyant-Research/repwam5b_robotwin2.0_ft) |

## Quick Start

### Installation

See [INSTALL.md](INSTALL.md).

RepWAM uses PyTorch FlexAttention for both training and inference. FlashAttention is not required by the RepWAM path.

### RoboTwin2.0 Evaluation

Install RoboTwin 2.0 following the [official setup guide](https://robotwin-platform.github.io/doc/usage/robotwin-install.html), then set the `robowin_root` placeholder in `evaluation/robotwin/eval_polict_client_openpi.py`.

Launch a single RepWAM server:

```bash
# RepWAM 1.3B
NGPU=1 CONFIG_NAME=repwam_1_3b_robotwin PORT=29056 \
  bash script/run_launch_va_server_sync.sh

# RepWAM 5B
NGPU=1 CONFIG_NAME=repwam_5b_robotwin PORT=29056 \
  bash script/run_launch_va_server_sync.sh
```

The equivalent one-GPU RoboTwin launcher is:

```bash
CONFIG_NAME=repwam_1_3b_robotwin START_PORT=29056 \
  bash evaluation/robotwin/launch_server.sh
```

Launch one RoboTwin task against the server:

```bash
HOST=127.0.0.1 PORT=29056 TEST_NUM=100 \
  bash evaluation/robotwin/launch_client.sh results adjust_bottle
```

Set `VIDEO_GUIDANCE_SCALE` and `ACTION_GUIDANCE_SCALE` on the client to override the RepWAM server defaults (both 1.0) for an episode.

Launch eight independent model servers and one eight-task client group:

```bash
CONFIG_NAME=repwam_1_3b_robotwin START_PORT=29556 \
  bash evaluation/robotwin/launch_server_multigpus.sh

HOST=127.0.0.1 START_PORT=29556 TEST_NUM=100 \
  bash evaluation/robotwin/launch_client_multigpus.sh results 0
```

For the multi-GPU client, positional arguments are `save_root`, `task_group_id` (`0`-`6`), optional `seed`, and optional `test_num`. Set `TASK_CONFIG` when evaluating a RoboTwin configuration other than `demo_clean`. Server and client ports must match.

Each launch gets a unique run ID. To evaluate all 50 tasks together, `export RUN_ID=trial01` and run groups 0–6 sequentially. Repeated tasks in the same run cannot overwrite results.

Results go to `<save_root>/<server_config>/<checkpoint_id>/<task_config>/<run_id>/stseed-<start_seed>/`. Pass its `visualization` folder to `calc_stat.py`. Set `CHECKPOINT_ID` for custom weights or older servers.

### Finetuning

Prepare a LeRobot dataset with precomputed visual latents from RepVAT (implemented as `RepViTok` in this repository) and PLM3B text embeddings. Set `dataset_path` in `wan_va/configs/va_robotwin_train_cfg.py` and select the 1.3B or 5B training configuration:

```bash
NGPU=8 CONFIG_NAME=repwam_1_3b_train \
  bash script/run_va_posttrain.sh --save-root outputs/repwam1.3b

NGPU=8 CONFIG_NAME=repwam_5b_train \
  bash script/run_va_posttrain.sh --save-root outputs/repwam5b
```

RepWAM training supports one variable-length sequence per rank and requires `batch_size=1`. Sequence packing is disabled. Use gradient accumulation to increase the effective batch size.

W&B is disabled by default in the launcher. To enable it:

```bash
export ENABLE_WANDB=1
export WANDB_API_KEY=...
export WANDB_BASE_URL=...
export WANDB_TEAM_NAME=...
export WANDB_PROJECT=repwam  # optional
export WANDB_NAME=trial01    # optional
```

## Method

### Representation Visual-Action Tokenizer

RepVAT learns visual tokens with reconstruction and representation supervision, then learns latent actions that capture transitions between visual states.

<p align="center">
  <img src="assets/repvitok.png" width="84%" alt="RepVAT tokenizer architecture">
</p>

### World Action Model

RepWAM trains a causal diffusion transformer over chunks of visual-action tokens, jointly modeling future visual states and latent actions conditioned on language.

<p align="center">
  <img src="assets/wam.png" width="84%" alt="RepWAM world action model">
</p>

## Results

### Real-World Manipulation

On the three Franka dual-arm tasks, RepWAM achieves the highest success rate.

<p align="center">
  <img src="assets/real_world_success.png" width="84%" alt="Real-world success and progress rates for Fruit, Drawer, and Tube">
</p>

<p align="center"><strong>Real-world rollouts</strong></p>

<p align="center"><sub><strong>Pick Fruit</strong></sub><br>
  <img src="assets/pick_fruit_demo_3x.gif" width="84%" alt="Pick Fruit real-world demo at 3x speed">
</p>

<p align="center"><sub><strong>Push Drawer</strong></sub><br>
  <img src="assets/push_drawer_demo_3x.gif" width="84%" alt="Push Drawer real-world demo at 3x speed">
</p>

<p align="center"><sub><strong>Insert Tube</strong></sub><br>
  <img src="assets/insert_tube_demo_3x.gif" width="84%" alt="Insert Tube real-world demo at 3x speed">
</p>


### RoboTwin 2.0

We report the success rates (%) on RoboTwin 2.0 below. Across all 50 tasks, RepWAM-5B outperformed π0.5 and Motus in both Easy and Hard settings and ranked second behind Lingbot-VA.

| Model | WAN initialization | Hor-2 Easy | Hor-2 Hard | Hor-3 Easy | Hor-3 Hard | 50-task Easy | 50-task Hard |
|:--|:--:|--:|--:|--:|--:|--:|--:|
| π0.5 | – | 79.3 | 73.0 | 78.6 | 67.4 | 82.7 | 76.8 |
| Motus | Yes | 85.2 | 80.9 | 85.0 | 84.2 | 88.7 | 87.0 |
| Lingbot-VA | Yes | 90.4 | 87.0 | 93.2 | 93.3 | 92.9 | 91.6 |
| RepWAM-1.3B | No | 85.9 | 85.4 | 89.4 | 88.6 | 88.1 | 86.9 |
| RepWAM-5B | No | 87.3 | 83.8 | 91.4 | 88.6 | 90.1 | 87.5 |


#### Visual tokenizer ablation

We compare WAN2.2 VAE and the RepVAT visual tokenizer under the same 1.3B WAM training and evaluation setup. On the full suite, RepVAT improves success by 8.6 percentage points on Easy and 7.6 on Hard.

| Task group | WAN2.2 VAE Easy | WAN2.2 VAE Hard | RepVAT Easy | RepVAT Hard |
|:--|--:|--:|--:|--:|
| Horizon 1 | 81.1 | 78.4 | 86.2 | 83.1 |
| Horizon 2 | 75.5 | 73.9 | 85.7 | 84.0 |
| Horizon 3 | 67.2 | 68.0 | 92.0 | 85.4 |
| Full 50-task suite | 78.0 | 76.0 | 86.6 | 83.6 |


### Video Generation

Open-loop video generation results from RepWAM.

<p align="center">
  <img src="assets/open_loop/open_loop_gallery.gif" width="84%" alt="Open-loop generated video gallery">
</p>

## Citation

If you find RepWAM helpful, please consider citing the paper.

```bibtex
@article{wang2026repwam,
  title  = {RepWAM: World Action Modeling with Representation Visual-Action Tokenizers},
  author = {Wang, Junke and Zhang, Qihang and Yang, Shuai and Luo, Yiming and Shen, Yujun and Wu, Zuxuan and Jiang, Yu-Gang and Xu, Yinghao},
  journal= {arXiv preprint arXiv:2606.13674},
  year   = {2026}
}
```

## License

This project is released under the Apache License 2.0. See [LICENSE.txt](LICENSE.txt).
