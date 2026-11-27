# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
from copy import deepcopy
import os
from pathlib import Path

from easydict import EasyDict

from .va_robotwin_cfg import va_robotwin_cfg


def _repwam_config(name, model_flavor):
    cfg = EasyDict(__name__=name)
    cfg.update(deepcopy(va_robotwin_cfg))
    cfg.model_flavor = model_flavor
    checkpoint_root = Path(
        os.getenv("REPWAM_CHECKPOINT_ROOT", "/path/to/ckpts")
    )
    checkpoint_name = {
        "repwam_1_3b": "repwam1.3b_robotwin2.0_ft",
        "repwam_5b": "repwam5b_robotwin2.0_ft",
    }[model_flavor]
    cfg.transformer_path = str(checkpoint_root / checkpoint_name)
    cfg.vae_type = "repvitok"
    cfg.vae_path = str(checkpoint_root / "repvitok_clean.pth")
    cfg.text_encoder_type = "plm3b"
    cfg.text_encoder_path = str(checkpoint_root / "Perception-LM-3B")
    cfg.tokenizer_path = cfg.text_encoder_path
    cfg.empty_text_emb_path = str(checkpoint_root / "empty_text_emb_plm3b.pt")
    cfg.infer_mode = "server"

    cfg.in_channels = 96
    cfg.text_dim = 3072
    cfg.text_seq_len = 512
    cfg.share_weights = False
    cfg.attn_moe = False
    cfg.attn_mode = "flex"

    # Match the released RoboTwin2.0 inference-server profiles.  The generic
    # RobotWin defaults target the original WAN runtime and are not the
    # RepWAM post-train sampling/cache settings.
    cfg.attn_window = 100
    cfg.frame_chunk_size = 2 if model_flavor == "repwam_1_3b" else 4
    cfg.guidance_scale = 1.0
    cfg.action_guidance_scale = 1.0
    cfg.num_inference_steps = 25
    cfg.action_num_inference_steps = 10
    cfg.zero_action_noise = False
    cfg.zero_action_padding = True

    cfg.repvitok_vocab_width = 96
    cfg.repvitok_proj_num_heads = 12
    cfg.repvitok_use_cnn_unpatchify = True
    cfg.repvitok_streaming_mode = "full"
    cfg.repvitok_window_len = 33
    return cfg


repwam_1_3b_robotwin_cfg = _repwam_config(
    "Config: RepWAM 1.3B RobotWin", "repwam_1_3b"
)
repwam_5b_robotwin_cfg = _repwam_config(
    "Config: RepWAM 5B RobotWin", "repwam_5b"
)
