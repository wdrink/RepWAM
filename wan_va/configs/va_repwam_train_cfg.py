# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from copy import deepcopy

from easydict import EasyDict

from .va_repwam_cfg import repwam_1_3b_robotwin_cfg, repwam_5b_robotwin_cfg
from .va_robotwin_train_cfg import va_robotwin_train_cfg


def _train_config(name, inference_config):
    cfg = EasyDict(__name__=name)
    cfg.update(deepcopy(va_robotwin_train_cfg))
    cfg.update(deepcopy(inference_config))
    # RepWAM release training consumes precomputed RepViTok latents and PLM3B
    # embeddings through the existing MultiLatentLeRobotDataset.
    cfg.batch_size = 1
    # Each step is exactly one trajectory segment. Its temporal length may vary
    # between steps, but multiple samples must never be packed into one token
    # sequence because RepWAM's FlexAttention metadata is process-global.
    cfg.sequence_packing = False
    return cfg


repwam_1_3b_train_cfg = _train_config(
    "Config: RepWAM 1.3B train", repwam_1_3b_robotwin_cfg
)
repwam_5b_train_cfg = _train_config(
    "Config: RepWAM 5B train", repwam_5b_robotwin_cfg
)
