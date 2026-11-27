# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.

__all__ = [
    'load_transformer', 'load_text_encoder', 'load_tokenizer', 'load_vae',
    'WanVAEStreamingWrapper', 'RepWAMModelArgs',
    'RepWAMTransformer3DModel', 'RepViTok', 'RepViTokConfig',
    'build_repwam_model', 'load_repwam_checkpoint', 'build_streaming_vae',
    'prepare_vae_input'
]


def __getattr__(name):
    if name in {
        'RepWAMModelArgs', 'RepWAMTransformer3DModel'
    }:
        from . import model

        return getattr(model, name)
    if name in {'RepViTok', 'RepViTokConfig'}:
        from .vae import Config, RepViTok

        return RepViTok if name == 'RepViTok' else Config
    if name in __all__:
        from . import utils

        return getattr(utils, name)
    raise AttributeError(name)
