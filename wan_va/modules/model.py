# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
import math
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.utils import import_utils as _diffusers_import_utils

# This module's migrated/tested path uses torch FlexAttention. Do not import
# an optional xformers binary merely because it is present in the environment.
_diffusers_import_utils._xformers_available = False
from diffusers.models.attention import FeedForward
try:
    from diffusers.models.attention import AttentionMixin, AttentionModuleMixin
except ImportError:
    class AttentionMixin:
        pass

    class AttentionModuleMixin:
        def set_processor(self, processor):
            self.processor = processor

        def get_processor(self, *args, **kwargs):
            return self.processor
from diffusers.models.embeddings import (
    PixArtAlphaTextProjection,
    TimestepEmbedding,
    Timesteps,
    get_1d_rotary_pos_embed,
)
from diffusers.models.modeling_utils import ModelMixin
from diffusers.models.normalization import FP32LayerNorm
from einops import rearrange
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Dict, List, Optional, Tuple, Union
from torch.nn.attention.flex_attention import (
    _mask_mod_signature,
    BlockMask,
    create_block_mask,
    flex_attention,
    and_masks,
    or_masks
)
from functools import partial
import logging
import random

from peft import LoraConfig
from diffusers.loaders import FromOriginalModelMixin, PeftAdapterMixin
from diffusers.utils import USE_PEFT_BACKEND, scale_lora_layers, unscale_lora_layers
from diffusers.models.cache_utils import CacheMixin
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.utils.torch_utils import maybe_allow_in_graph

try:
    from flash_attn_interface import flash_attn_func
except ImportError:
    try:
        from flash_attn import flash_attn_func
    except ImportError:
        flash_attn_func = None

__all__ = [
    'WanTransformer3DModel',
    'RepWAMModelArgs',
    'RepWAMTransformer3DModel',
    'FlashAttentionVarlen',
]


def assert_single_unpacked_repwam_training_input(input_dict, patch_size, video_only=False):
    """Validate one variable-length sample without cross-sample token packing."""
    latent_items = input_dict['latent_res_lst']
    assert isinstance(latent_items, (list, tuple)) and len(latent_items) == 1, (
        "RepWAM training accepts exactly one un-packed latent sequence"
    )
    latent = latent_items[0]
    assert latent['noisy_latents'].shape[0] == 1
    assert latent['latent'].shape[0] == 1

    latent_grids = input_dict['latent_grid_id']
    assert isinstance(latent_grids, (list, tuple)) and len(latent_grids) == 1
    latent_token_count = math.prod(
        latent['noisy_latents'].shape[-3 + axis] // patch_size[axis]
        for axis in range(3)
    )
    assert latent_grids[0].shape[-1] == latent_token_count
    assert input_dict['latent_seq_id'].numel() == latent_token_count
    assert torch.count_nonzero(input_dict['latent_seq_id']).item() == 0, (
        "non-zero latent sequence ids indicate packed samples"
    )
    assert input_dict['latent_frame_id'].numel() == latent_token_count

    text_emb = input_dict['text_emb']
    assert text_emb.shape[0] == 1
    assert input_dict['text_cross_seq_id'].numel() == text_emb.shape[1]
    assert torch.count_nonzero(input_dict['text_cross_seq_id']).item() == 0, (
        "non-zero text sequence ids indicate packed samples"
    )

    action_items = input_dict.get('action_res_lst', [])
    if video_only:
        assert len(action_items) == 0
        return latent, None

    assert isinstance(action_items, (list, tuple)) and len(action_items) == 1, (
        "RepWAM training accepts exactly one un-packed action sequence"
    )
    action = action_items[0]
    assert action['noisy_latents'].shape[0] == 1
    assert action['latent'].shape[0] == 1
    action_grids = input_dict['action_grid_id']
    assert isinstance(action_grids, (list, tuple)) and len(action_grids) == 1
    action_token_count = math.prod(action['noisy_latents'].shape[-3:])
    assert action_grids[0].shape[-1] == action_token_count
    assert input_dict['action_seq_id'].numel() == action_token_count
    assert torch.count_nonzero(input_dict['action_seq_id']).item() == 0, (
        "non-zero action sequence ids indicate packed samples"
    )
    assert input_dict['action_frame_id'].numel() == action_token_count
    return latent, action


def repwam_custom_sdpa(q, k, v):
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                         v.transpose(1, 2))
    return out.transpose(1, 2)

class FlexAttnFunc(nn.Module):
    flex_attn: ClassVar[Callable] = torch.compile(
        flex_attention, dynamic=True,
    )
    compiled_create_block_mask: ClassVar[Callable] = torch.compile(create_block_mask)
    attention_mask: ClassVar[BlockMask] = None
    cross_attention_mask: ClassVar[BlockMask] = None

    def __init__(
        self,
        is_cross=False,
    ) -> None:
        super().__init__()
        self.is_cross = is_cross

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        dtype=torch.bfloat16,
    ) -> torch.Tensor:
        q_varlen = rearrange(query[0], "s n d -> 1 n s d")
        k_varlen = rearrange(key[0], "s n d -> 1 n s d")
        v_varlen = rearrange(value[0], "s n d -> 1 n s d")

        half_dtypes = (torch.float16, torch.bfloat16)
        assert dtype in half_dtypes
        def half(x):
            return x if x.dtype in half_dtypes else x.to(dtype)

        q_varlen = half(q_varlen)
        k_varlen = half(k_varlen)
        v_varlen = half(v_varlen)
        q_varlen = q_varlen.to(v_varlen.dtype)
        k_varlen = k_varlen.to(v_varlen.dtype)

        block_mask = FlexAttnFunc.cross_attention_mask if self.is_cross else FlexAttnFunc.attention_mask

        x_out = FlexAttnFunc.flex_attn(q_varlen, k_varlen, v_varlen, block_mask=block_mask, kernel_options = {
                                                    "BLOCK_M": 64,
                                                    "BLOCK_N": 64,
                                                    "BLOCK_M1": 32,
                                                    "BLOCK_N1": 64,
                                                    "BLOCK_M2": 64,
                                                    "BLOCK_N2": 32,
                                                })

        x_out = rearrange(x_out, "b n s d -> b s n d")
        return x_out

    @staticmethod
    @torch.no_grad()
    def init_mask(
        latent_shape,
        action_shape,
        padded_length,
        chunk_size,
        window_size,
        patch_size,
        device,
    ):
        torch._inductor.config.realize_opcount_threshold = 100
        B, _, L_F, L_H, L_W = latent_shape
        _, _, A_F, A_H, A_W = action_shape

        latent_seq_id = torch.arange(B)[:, None, None, None].\
            expand(-1, L_F // patch_size[0], L_H // patch_size[1], L_W // patch_size[2]).flatten()
        action_seq_id = torch.arange(B)[:, None, None, None].expand(-1, A_F, A_H, A_W).flatten()
        seq_ids = torch.cat([latent_seq_id] * 2 + [action_seq_id] * 2)

        latent_frame_id = torch.arange(L_F)[None, :, None, None].expand(B, -1, L_H // patch_size[1], L_W // patch_size[2])[None].flatten()
        action_frame_id = torch.arange(A_F)[None, :, None, None].expand(B, -1, A_H, A_W)[None].flatten()
        frame_ids = torch.cat([latent_frame_id // chunk_size * 2] * 2 + [action_frame_id // chunk_size * 2 + 1] * 2)

        noise_ids = torch.cat(
            [
                torch.zeros_like(latent_frame_id),
                torch.ones_like(latent_frame_id),
                torch.zeros_like(action_frame_id),
                torch.ones_like(action_frame_id),
            ]
        )

        seq_ids = F.pad(seq_ids, (0, padded_length), value=-1)
        frame_ids = F.pad(frame_ids, (0, padded_length), value=-1)
        noise_ids = F.pad(noise_ids, (0, padded_length), value=-1)

        mask_mod = FlexAttnFunc._get_mask_mod(seq_ids.long().to(device), frame_ids.long().to(device), noise_ids.long().to(device), window_size)
        block_mask = FlexAttnFunc.compiled_create_block_mask(
                mask_mod, 1, 1, len(seq_ids), len(seq_ids), device=device, _compile=True
            )
        FlexAttnFunc.attention_mask = block_mask

        text_seq_ids = torch.arange(B)[:, None].expand(-1, 512).flatten()
        mask_mod_cross = FlexAttnFunc._get_cross_mask_mod(seq_ids.long().to(device), text_seq_ids.long().to(device))
        block_mask_cross = FlexAttnFunc.compiled_create_block_mask(
                mask_mod_cross, 1, 1, len(seq_ids), len(text_seq_ids), device=device, _compile=True
            )
        FlexAttnFunc.cross_attention_mask = block_mask_cross

    @staticmethod
    @torch.no_grad()
    def _get_cross_mask_mod(seq_ids, text_seq_ids):
        def seq_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (seq_ids[q_idx] == text_seq_ids[kv_idx]) & (seq_ids[q_idx] >=0 ) & (text_seq_ids[kv_idx] >= 0)
        return seq_mask

    @staticmethod
    @torch.no_grad()
    def _get_mask_mod(seq_ids, frame_ids, noise_ids, window_size):
        def seq_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (seq_ids[q_idx] == seq_ids[kv_idx]) & (seq_ids[q_idx] >=0 ) & (seq_ids[kv_idx] >= 0)

        def block_causal_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (frame_ids[kv_idx] <= frame_ids[q_idx])

        def block_causal_mask_exclude_self(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (frame_ids[kv_idx] < frame_ids[q_idx])

        def block_self_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (frame_ids[kv_idx] == frame_ids[q_idx])

        def clean2clean_mask(
                b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (noise_ids[q_idx] == 1) & (noise_ids[kv_idx] == 1)

        def noise2clean_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (noise_ids[q_idx] == 0) & (noise_ids[kv_idx] == 1)
        def noise2noise_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (noise_ids[q_idx] == 0) & (noise_ids[kv_idx] == 0)

        def block_window_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor, window_size: int
        ):
            return ((frame_ids[q_idx] - frame_ids[kv_idx]).abs() <= window_size)

        mask_list = []
        mask_list.append(and_masks(clean2clean_mask, block_causal_mask))
        mask_list.append(and_masks(noise2clean_mask, block_causal_mask_exclude_self))
        mask_list.append(and_masks(noise2noise_mask, block_self_mask))
        mask = or_masks(*mask_list)
        mask = and_masks(mask, seq_mask)
        mask = and_masks(mask, partial(block_window_mask, window_size=window_size))
        return mask

class WanTimeTextImageEmbedding(nn.Module):

    def __init__(
        self,
        dim,
        time_freq_dim,
        time_proj_dim,
        text_embed_dim,
        pos_embed_seq_len,
    ):
        super().__init__()

        self.timesteps_proj = Timesteps(num_channels=time_freq_dim,
                                        flip_sin_to_cos=True,
                                        downscale_freq_shift=0)
        self.time_embedder = TimestepEmbedding(in_channels=time_freq_dim,
                                               time_embed_dim=dim)
        self.act_fn = nn.SiLU()
        self.time_proj = nn.Linear(dim, time_proj_dim)
        self.text_embedder = PixArtAlphaTextProjection(text_embed_dim,
                                                       dim,
                                                       act_fn="gelu_tanh")

    def forward(
        self,
        timestep: torch.Tensor,
        dtype=None,
    ):
        B, L = timestep.shape
        timestep = timestep.reshape(-1)
        timestep = self.timesteps_proj(timestep)
        # time_embedder_dtype = next(iter(self.time_embedder.parameters())).dtype
        time_embedder_dtype = self.time_embedder.linear_1.weight.dtype
        if timestep.dtype != time_embedder_dtype and time_embedder_dtype != torch.int8:
            timestep = timestep.to(time_embedder_dtype)
        temb = self.time_embedder(timestep).to(dtype=dtype)
        timestep_proj = self.time_proj(self.act_fn(temb))
        return temb.reshape(B, L, -1), timestep_proj.reshape(B, L, -1)


class WanRotaryPosEmbed(nn.Module):
    def __init__(
        self,
        attention_head_dim: int,
        patch_size,
        max_seq_len: int,
        theta: float = 10000.0,
    ):
        super().__init__()

        self.attention_head_dim = attention_head_dim
        self.patch_size = patch_size
        self.max_seq_len = max_seq_len
        self.theta = theta

        self.f_dim = self.attention_head_dim - 2 * (self.attention_head_dim // 3)
        self.h_dim = self.attention_head_dim // 3
        self.w_dim = self.attention_head_dim // 3

        # Precompute and register buffers
        f_freqs_base, h_freqs_base, w_freqs_base = self._precompute_freqs_base()
        self.f_freqs_base = f_freqs_base
        self.h_freqs_base = h_freqs_base
        self.w_freqs_base = w_freqs_base

    def _precompute_freqs_base(self):
        # freqs_base = 1.0 / (theta ** (2k / dim))
        f_freqs_base = 1.0 / (self.theta**(torch.arange(
            0, self.f_dim, 2)[:(self.f_dim // 2)].double() / self.f_dim))
        h_freqs_base = 1.0 / (self.theta**(torch.arange(
            0, self.h_dim, 2)[:(self.h_dim // 2)].double() / self.h_dim))
        w_freqs_base = 1.0 / (self.theta**(torch.arange(
            0, self.w_dim, 2)[:(self.w_dim // 2)].double() / self.w_dim))
        return f_freqs_base, h_freqs_base, w_freqs_base

    def forward(self, grid_ids):
        with torch.no_grad():
            f_freqs = grid_ids[:, 0, :].unsqueeze(-1) * self.f_freqs_base.to(grid_ids.device)
            h_freqs = grid_ids[:, 1, :].unsqueeze(-1) * self.h_freqs_base.to(grid_ids.device)
            w_freqs = grid_ids[:, 2, :].unsqueeze(-1) * self.w_freqs_base.to(grid_ids.device)
            freqs = torch.cat([f_freqs, h_freqs, w_freqs], dim=-1).float()
            freqs_cis = torch.polar(torch.ones_like(freqs), freqs)

        return freqs_cis


class WanAttention(torch.nn.Module):

    def __init__(
        self,
        dim,
        heads=8,
        dim_head=64,
        eps=1e-5,
        dropout=0.0,
        cross_attention_dim_head=None,
        attn_mode='torch',
    ):
        super().__init__()
        if attn_mode == 'torch':
            self.attn_op = repwam_custom_sdpa
        elif attn_mode == 'flashattn':
            if flash_attn_func is None:
                raise ImportError(
                    "FlashAttention was selected but is not installed. "
                    "Use attn_mode='flex' for LingBot-VA/RepWAM."
                )
            self.attn_op = flash_attn_func
        elif attn_mode == 'flex':
            self.attn_op = FlexAttnFunc(cross_attention_dim_head is not None)
        else:
            raise ValueError(
                f"Unsupported attention mode: {attn_mode}; use torch, flex, or flashattn"
            )

        self.inner_dim = dim_head * heads
        self.heads = heads
        self.cross_attention_dim_head = cross_attention_dim_head
        self.kv_inner_dim = self.inner_dim if cross_attention_dim_head is None else cross_attention_dim_head * heads

        self.to_q = torch.nn.Linear(dim, self.inner_dim, bias=True)
        self.to_k = torch.nn.Linear(dim, self.kv_inner_dim, bias=True)
        self.to_v = torch.nn.Linear(dim, self.kv_inner_dim, bias=True)
        self.to_out = torch.nn.ModuleList([
            torch.nn.Linear(self.inner_dim, dim, bias=True),
            torch.nn.Dropout(dropout),
        ])
        self.norm_q = torch.nn.RMSNorm(dim_head * heads,
                                       eps=eps,
                                       elementwise_affine=True)
        self.norm_k = torch.nn.RMSNorm(dim_head * heads,
                                       eps=eps,
                                       elementwise_affine=True)
        self.attn_caches = {} if cross_attention_dim_head is None else None

    def clear_pred_cache(self, cache_name):
        if self.attn_caches is None:
            return
        cache = self.attn_caches[cache_name]
        is_pred = cache['is_pred']
        cache['mask'][is_pred] = False

    def clear_cache(self, cache_name):
        if self.attn_caches is None:
            return
        self.attn_caches[cache_name] = None

    def init_kv_cache(self, cache_name, total_tolen, num_head, head_dim,
                      device, dtype, batch_size):
        if self.attn_caches is None:
            return
        self.attn_caches[cache_name] = {
            'k':
            torch.empty([batch_size, total_tolen, num_head, head_dim],
                        device=device,
                        dtype=dtype),
            'v':
            torch.empty([batch_size, total_tolen, num_head, head_dim],
                        device=device,
                        dtype=dtype),
            'id':
            torch.full((total_tolen, ), -1, device=device),
            "mask":
            torch.zeros((total_tolen, ), dtype=torch.bool, device=device),
            "is_pred":
            torch.zeros((total_tolen, ), dtype=torch.bool, device=device),
        }

    def allocate_slots(self, cache_name, key_size):
        cache = self.attn_caches[cache_name]
        mask = cache["mask"]
        ids = cache["id"]
        free = (~mask).nonzero(as_tuple=False).squeeze(-1)

        if free.numel() < key_size:
            used = mask.nonzero(as_tuple=False).squeeze(-1)

            used_ids = ids[used]
            order = torch.argsort(used_ids)
            need = key_size - free.numel()
            to_free = used[order[:need]]

            mask[to_free] = False
            ids[to_free] = -1
            free = (~mask).nonzero(as_tuple=False).squeeze(-1)

        assert free.numel() >= key_size
        return free[:key_size]

    def _next_cache_id(self, cache_name):
        ids = self.attn_caches[cache_name]['id']
        mask = self.attn_caches[cache_name]['mask']

        if mask.any():
            return ids[mask].max() + 1
        else:
            return torch.tensor(0, device=ids.device, dtype=ids.dtype)

    def update_cache(self, cache_name, key, value, is_pred):
        cache = self.attn_caches[cache_name]

        key_size = key.shape[1]
        slots = self.allocate_slots(cache_name, key_size)

        new_id = self._next_cache_id(cache_name)

        cache['k'][:, slots] = key
        cache['v'][:, slots] = value
        cache['mask'][slots] = True
        cache['id'][slots] = new_id
        cache['is_pred'][slots] = is_pred
        return slots

    def restore_cache(self, cache_name, slots):
        self.attn_caches[cache_name]['mask'][slots] = False

    def forward(
        self,
        q,
        k,
        v,
        rotary_emb,
        update_cache=0,
        cache_name='pos',
    ):
        kv_cache = self.attn_caches[
            cache_name] if (self.attn_caches is not None) and (cache_name in self.attn_caches) else None

        query, key, value = self.to_q(q), self.to_k(k), self.to_v(v)
        query = self.norm_q(query)
        query = query.unflatten(2, (self.heads, -1))
        key = self.norm_k(key)
        key = key.unflatten(2, (self.heads, -1))
        value = value.unflatten(2, (self.heads, -1))
        if rotary_emb is not None:

            def apply_rotary_emb(x, freqs):
                x_out = torch.view_as_complex(
                    x.to(torch.float64).reshape(x.shape[0], x.shape[1],
                                                x.shape[2], -1, 2))
                x_out = torch.view_as_real(x_out * freqs).flatten(3)
                return x_out.to(x.dtype)
            query = apply_rotary_emb(query, rotary_emb)
            key = apply_rotary_emb(key, rotary_emb)
        slots = None
        if kv_cache is not None and kv_cache['k'] is not None:
            slots = self.update_cache(cache_name,
                                      key,
                                      value,
                                      is_pred=(update_cache == 1))
            key_pool = self.attn_caches[cache_name]['k']
            value_pool = self.attn_caches[cache_name]['v']
            mask = self.attn_caches[cache_name]['mask']
            valid = mask.nonzero(as_tuple=False).squeeze(-1)
            key = key_pool[:, valid]
            value = value_pool[:, valid]

        hidden_states = self.attn_op(query, key, value)

        if update_cache == 0:
            if kv_cache is not None and kv_cache['k'] is not None:
                self.restore_cache(cache_name, slots)

        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.type_as(query)
        hidden_states = self.to_out[0](hidden_states)
        hidden_states = self.to_out[1](hidden_states)
        return hidden_states


class WanTransformerBlock(nn.Module):

    def __init__(
        self,
        dim,
        ffn_dim,
        num_heads,
        cross_attn_norm=False,
        eps=1e-6,
        attn_mode: str = "flashattn",
    ):
        super().__init__()
        self.attn_mode = attn_mode

        # 1. Self-attention
        self.norm1 = FP32LayerNorm(dim, eps, elementwise_affine=False)
        self.attn1 = WanAttention(
            dim=dim,
            heads=num_heads,
            dim_head=dim // num_heads,
            eps=eps,
            cross_attention_dim_head=None,
            attn_mode=attn_mode,
        )

        # 2. Cross-attention
        self.attn2 = WanAttention(
            dim=dim,
            heads=num_heads,
            dim_head=dim // num_heads,
            eps=eps,
            cross_attention_dim_head=dim // num_heads,
            attn_mode=attn_mode,
        )
        self.norm2 = FP32LayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()

        # 3. Feed-forward
        self.ffn = FeedForward(dim,
                               inner_dim=ffn_dim,
                               activation_fn="gelu-approximate")
        self.norm3 = FP32LayerNorm(dim, eps, elementwise_affine=False)

        self.scale_shift_table = nn.Parameter(
            torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        hidden_states,
        encoder_hidden_states,
        temb,
        rotary_emb,
        update_cache=0,
        cache_name='pos',
    ) -> torch.Tensor:
        temb_scale_shift_table = self.scale_shift_table[None] + temb.float()
        shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = \
            rearrange(temb_scale_shift_table, 'b l n c -> b n l c').chunk(6, dim=1)
        shift_msa = shift_msa.squeeze(1)
        scale_msa = scale_msa.squeeze(1)
        gate_msa = gate_msa.squeeze(1)
        c_shift_msa = c_shift_msa.squeeze(1)
        c_scale_msa = c_scale_msa.squeeze(1)
        c_gate_msa = c_gate_msa.squeeze(1)
        # 1. Self-attention
        norm_hidden_states = (self.norm1(hidden_states.float()) *
                              (1. + scale_msa) +
                              shift_msa).type_as(hidden_states)
        attn_output = self.attn1(norm_hidden_states,
                                 norm_hidden_states,
                                 norm_hidden_states,
                                 rotary_emb,
                                 update_cache=update_cache,
                                 cache_name=cache_name)
        hidden_states = (hidden_states.float() +
                         attn_output * gate_msa).type_as(hidden_states)

        # 2. Cross-attention
        norm_hidden_states = self.norm2(
            hidden_states.float()).type_as(hidden_states)
        attn_output = self.attn2(norm_hidden_states,
                                 encoder_hidden_states,
                                 encoder_hidden_states,
                                 None,
                                 update_cache=0,
                                 cache_name=cache_name)
        hidden_states = hidden_states + attn_output

        # 3. Feed-forward
        norm_hidden_states = (self.norm3(hidden_states.float()) *
                              (1. + c_scale_msa) +
                              c_shift_msa).type_as(hidden_states)

        ff_output = self.ffn(norm_hidden_states)

        hidden_states = (hidden_states.float() +
                         ff_output.float() * c_gate_msa).type_as(hidden_states)
        return hidden_states


class WanTransformer3DModel(ModelMixin, ConfigMixin):
    r"""
    TODO
    """
    _supports_gradient_checkpointing = True
    _skip_layerwise_casting_patterns = [
                                        # "patch_embedding",
                                        "patch_embedding_mlp",
                                        "condition_embedder",
                                        'condition_embedder_action',
                                        "norm"]
    _no_split_modules = ["WanTransformerBlock"]
    _keep_in_fp32_modules = ["time_embedder",
                             "scale_shift_table",
                             "scale_shift_table_action",
                             "norm1",
                             'action_norm1',
                             'text_norm1',
                             "norm2",
                             'action_norm2',
                             'text_norm2',
                             "norm3",
                             'action_norm3',
                             'text_norm3'
                             ]
    _keys_to_ignore_on_load_unexpected = ["norm_added_q"]
    _repeated_blocks = ["WanTransformerBlock"]

    @register_to_config
    def __init__(self,
                 patch_size=[1, 2, 2],
                 num_attention_heads=24,
                 attention_head_dim=128,
                 in_channels=48,
                 out_channels=48,
                 action_dim=30,
                 text_dim=4096,
                 freq_dim=256,
                 ffn_dim=14336,
                 num_layers=30,
                 cross_attn_norm=True,
                 eps=1e-06,
                 rope_max_seq_len=1024,
                 pos_embed_seq_len=None,
                 attn_mode="torch"):
        r"""
        TODO
        """
        super().__init__()
        self.patch_size = patch_size
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        inner_dim = num_attention_heads * attention_head_dim
        self.rope = WanRotaryPosEmbed(attention_head_dim, patch_size,
                                      rope_max_seq_len)
        self.patch_embedding_mlp = nn.Linear(
            in_channels * patch_size[0] * patch_size[1] * patch_size[2],
            inner_dim)
        self.action_embedder = nn.Linear(action_dim, inner_dim)
        self.condition_embedder = WanTimeTextImageEmbedding(
            dim=inner_dim,
            time_freq_dim=freq_dim,
            time_proj_dim=inner_dim * 6,
            text_embed_dim=text_dim,
            pos_embed_seq_len=pos_embed_seq_len,
        )
        self.condition_embedder_action = deepcopy(self.condition_embedder)

        self.blocks = nn.ModuleList([
            WanTransformerBlock(inner_dim,
                                ffn_dim,
                                num_attention_heads,
                                cross_attn_norm,
                                eps,
                                attn_mode=attn_mode) for _ in range(num_layers)
        ])

        self.norm_out = FP32LayerNorm(inner_dim, eps, elementwise_affine=False)
        self.proj_out = nn.Linear(inner_dim,
                                  out_channels * math.prod(patch_size))
        self.action_proj_out = nn.Linear(inner_dim, action_dim)
        self.scale_shift_table = nn.Parameter(
            torch.randn(1, 2, inner_dim) / inner_dim**0.5)

    def clear_cache(self, cache_name):
        for block in self.blocks:
            block.attn1.clear_cache(cache_name)

    def clear_pred_cache(self, cache_name):
        for block in self.blocks:
            block.attn1.clear_pred_cache(cache_name)

    def create_empty_cache(self, cache_name, attn_window,
                           latent_token_per_chunk, action_token_per_chunk,
                           device, dtype, batch_size):
        total_tolen = (attn_window // 2) * latent_token_per_chunk + (
            attn_window // 2) * action_token_per_chunk
        for block in self.blocks:
            block.attn1.init_kv_cache(cache_name, total_tolen,
                                      self.num_attention_heads,
                                      self.attention_head_dim, device, dtype, batch_size)

    def _input_embed(self, latents, input_type='latent'):
        if input_type == 'latent':
            hidden_states = rearrange(
                latents,
                'b c (f p1) (h p2) (w p3) -> b (f h w) (c p1 p2 p3)',
                p1=self.patch_size[0],
                p2=self.patch_size[1],
                p3=self.patch_size[2])
            hidden_states = self.patch_embedding_mlp(hidden_states)
        elif input_type == 'action':
            hidden_states = rearrange(latents, 'b c f h w -> b (f h w) c')
            hidden_states = self.action_embedder(hidden_states)
        elif input_type == 'text':
            hidden_states = self.condition_embedder.text_embedder(latents)
        else:
            raise ValueError(f"Unsupported input type: {input_type}")
        return hidden_states

    def _time_embed(self, timesteps, H, W, dtype, action_mode=False):
        pach_scale_h, pach_scale_w = (1, 1) if action_mode else (
            self.patch_size[1], self.patch_size[2])
        latent_time_steps = torch.repeat_interleave(
            timesteps,
            (H // pach_scale_h) *
            (W // pach_scale_w), dim=1)  # L
        current_condition_embedder = self.condition_embedder_action if action_mode else self.condition_embedder
        temb, timestep_proj = current_condition_embedder(
            latent_time_steps, dtype=dtype)
        timestep_proj = timestep_proj.unflatten(2, (6, -1))  # B L 6 C
        return temb, timestep_proj

    def forward_train(self, input_dict):
        input_dict['latent_dict']['noisy_latents'] = input_dict['latent_dict']['noisy_latents'].to(torch.bfloat16)
        input_dict['latent_dict']['latent'] = input_dict['latent_dict']['latent'].to(torch.bfloat16)
        input_dict['action_dict']['noisy_latents'] = input_dict['action_dict']['noisy_latents'].to(torch.bfloat16)
        input_dict['action_dict']['latent'] = input_dict['action_dict']['latent'].to(torch.bfloat16)

        latent_dict = input_dict['latent_dict']
        action_dict = input_dict['action_dict']
        batch_size = latent_dict['noisy_latents'].shape[0]

        latent_hidden_states = self._input_embed(latent_dict['noisy_latents'], input_type='latent').flatten(0, 1)[None]
        action_hidden_states = self._input_embed(action_dict['noisy_latents'], input_type='action').flatten(0, 1)[None]
        text_hidden_states = self._input_embed(latent_dict["text_emb"], input_type='text')

        text_hidden_states = text_hidden_states.flatten(0, 1)[None]

        condition_latent_hidden_states = self._input_embed(latent_dict['latent'], input_type='latent').flatten(0, 1)[None]
        condition_action_hidden_states = self._input_embed(action_dict['latent'], input_type='action').flatten(0, 1)[None]

        hidden_states = torch.cat([latent_hidden_states,
                                   condition_latent_hidden_states,
                                   action_hidden_states,
                                   condition_action_hidden_states], dim=1)


        latent_grid_id = latent_dict['grid_id'].permute(1, 0, 2).flatten(1)[None]
        action_grid_id = action_dict['grid_id'].permute(1, 0, 2).flatten(1)[None]
        full_grid_id = torch.cat([latent_grid_id] * 2 + [action_grid_id] * 2, dim=2)

        rotary_emb = self.rope(full_grid_id)[:, :, None]

        latent_time_steps = torch.cat(
            [latent_dict['timesteps'].flatten(0, 1), latent_dict['cond_timesteps'].flatten(0, 1)]
        )[None]
        action_time_steps = torch.cat(
            [action_dict['timesteps'].flatten(0, 1), action_dict['cond_timesteps'].flatten(0, 1)]
        )[None]
        latent_temb, latent_timestep_proj =self._time_embed(latent_time_steps,
                        latent_dict['noisy_latents'].shape[-2],
                        latent_dict['noisy_latents'].shape[-1],
                        dtype=hidden_states.dtype,
                        action_mode=False)
        action_temb, action_timestep_proj = self._time_embed(action_time_steps,
                        action_dict['noisy_latents'].shape[-2],
                        action_dict['noisy_latents'].shape[-1],
                        dtype=hidden_states.dtype,
                        action_mode=True)
        temb = torch.cat([latent_temb, action_temb], dim=1)
        timestep_proj = torch.cat([latent_timestep_proj, action_timestep_proj], dim=1)

        total_length = hidden_states.shape[1]
        padded_length = (128 - total_length % 128) % 128
        hidden_states = F.pad(hidden_states, (0, 0, 0, padded_length))
        rotary_emb = F.pad(rotary_emb, (0, 0, 0, 0, 0, padded_length))
        temb = F.pad(temb, (0, 0, 0, padded_length))
        timestep_proj = F.pad(timestep_proj, (0, 0, 0, 0, 0, padded_length))

        split_list = [latent_hidden_states.shape[1],
                      condition_latent_hidden_states.shape[1],
                      action_hidden_states.shape[1],
                      condition_action_hidden_states.shape[1],
                      padded_length]

        FlexAttnFunc.init_mask(latent_dict['noisy_latents'].shape,
                               action_dict['noisy_latents'].shape,
                               padded_length,
                               input_dict["chunk_size"],
                               window_size=input_dict['window_size'],
                               patch_size=self.patch_size,
                               device=hidden_states.device
                               )

        for block in self.blocks:
            hidden_states = block(hidden_states,
                                         text_hidden_states,
                                         timestep_proj,
                                         rotary_emb,
                                         update_cache=False)
        temb_scale_shift_table = self.scale_shift_table[None] + temb[:, :, None, ...]
        shift, scale = rearrange(temb_scale_shift_table,
                                 'b l n c -> b n l c').chunk(2, dim=1)
        shift = shift.to(hidden_states.device).squeeze(1)
        scale = scale.to(hidden_states.device).squeeze(1)
        hidden_states = (self.norm_out(hidden_states.float()) *
                                (1. + scale) +
                                shift).type_as(hidden_states)
        latent_hidden_states, _, action_hidden_states, _, _ = torch.split(hidden_states, split_list, dim=1)
        latent_hidden_states = self.proj_out(latent_hidden_states)
        latent_hidden_states = rearrange(latent_hidden_states,
                                             '1 (b l) (n c) -> b (l n) c',
                                             n=math.prod(self.patch_size), b=batch_size)  #
        action_hidden_states = self.action_proj_out(action_hidden_states)
        action_hidden_states = rearrange(action_hidden_states,
                                             '1 (b l) c -> b l c',
                                             b=batch_size)  #

        return latent_hidden_states, action_hidden_states

    def forward(
        self,
        input_dict,
        update_cache=0,
        cache_name="pos",
        action_mode=False,
        train_mode=False,
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        if train_mode:
            return self.forward_train(input_dict)
        if action_mode:  # action input emb
            latent_hidden_states = rearrange(input_dict['noisy_latents'],
                                             'b c f h w -> b (f h w) c')
            latent_hidden_states = self.action_embedder(
                latent_hidden_states)  # B L1 C
        else:  # latent input emb
            latent_hidden_states = rearrange(
                input_dict['noisy_latents'],
                'b c (f p1) (h p2) (w p3) -> b (f h w) (c p1 p2 p3)',
                p1=self.patch_size[0],
                p2=self.patch_size[1],
                p3=self.patch_size[2])
            latent_hidden_states = self.patch_embedding_mlp(
                latent_hidden_states)
        text_hidden_states = self.condition_embedder.text_embedder(
            input_dict["text_emb"])  # B L2 C

        latent_grid_id = input_dict['grid_id']
        rotary_emb = self.rope(latent_grid_id)[:, :, None]  # 1 L 1 C
        pach_scale_h, pach_scale_w = (1, 1) if action_mode else (
            self.patch_size[1], self.patch_size[2])

        latent_time_steps = torch.repeat_interleave(
            input_dict['timesteps'],
            (input_dict['noisy_latents'].shape[-2] // pach_scale_h) *
            (input_dict['noisy_latents'].shape[-1] // pach_scale_w), dim=1)  # L
        current_condition_embedder = self.condition_embedder_action if action_mode else self.condition_embedder
        temb, timestep_proj = current_condition_embedder(
            latent_time_steps, dtype=latent_hidden_states.dtype)
        timestep_proj = timestep_proj.unflatten(2, (6, -1))  # B L 6 C

        for block in self.blocks:
            latent_hidden_states = block(latent_hidden_states,
                                         text_hidden_states,
                                         timestep_proj,
                                         rotary_emb,
                                         update_cache=update_cache,
                                         cache_name=cache_name)
        temb_scale_shift_table = self.scale_shift_table[None] + temb[:, :, None, ...]
        shift, scale = rearrange(temb_scale_shift_table,
                                 'b l n c -> b n l c').chunk(2, dim=1)
        shift = shift.to(latent_hidden_states.device).squeeze(1)
        scale = scale.to(latent_hidden_states.device).squeeze(1)
        latent_hidden_states = (self.norm_out(latent_hidden_states.float()) *
                                (1. + scale) +
                                shift).type_as(latent_hidden_states)

        if action_mode:
            latent_hidden_states = self.action_proj_out(latent_hidden_states)
        else:
            latent_hidden_states = self.proj_out(latent_hidden_states)
            latent_hidden_states = rearrange(latent_hidden_states,
                                             'b l (n c) -> b (l n) c',
                                             n=math.prod(self.patch_size))  #

        return latent_hidden_states


if __name__ == '__main__':
    model = WanTransformer3DModel(patch_size=[1, 2, 2],
                                  num_attention_heads=24,
                                  attention_head_dim=128,
                                  in_channels=48,
                                  out_channels=48,
                                  action_dim=30,
                                  text_dim=4096,
                                  freq_dim=256,
                                  ffn_dim=14336,
                                  num_layers=30,
                                  cross_attn_norm=True,
                                  eps=1e-6,
                                  rope_max_seq_len=1024,
                                  pos_embed_seq_len=None,
                                  attn_mode="torch")
    print(model)


# -----------------------------------------------------------------------------
# RepWAM model arguments
# -----------------------------------------------------------------------------

@dataclass
class RepWAMModelArgs:
    patch_size: Tuple[int, int, int] = (1, 2, 2)
    num_attention_heads: int = 12
    attention_head_dim: int = 128
    in_channels: int = 96
    out_channels: int = 96
    text_dim: int = 3072
    text_seq_len: int = 512
    freq_dim: int = 256
    ffn_dim: int = 8960
    num_layers: int = 30
    cross_attn_norm: bool = True
    qk_norm: Optional[str] = "rms_norm_across_heads"
    eps: float = 1e-6
    image_dim: Optional[int] = None
    added_kv_proj_dim: Optional[int] = None
    rope_max_seq_len: int = 1024
    pos_embed_seq_len: Optional[int] = None
    max_seq_len: int = 2048

    add_lora: bool = False
    lora_rank: int = 64
    attn_mode: str = "flex"
    self_attn_op: str = "TF"
    attn_window: int = -1
    max_attn_window: int = 20
    drop_recent_window_prob: float = 0.0
    max_drop_recent_window: int = 4
    frame_chunk_size: int = 1
    max_frame_chunk_size: int = 10

    patch_embedding_mode: str = "mlp"
    action_dim: int = 30
    use_action_noise_condition: bool = True
    fuse_mode: str = "channel"
    use_magi: bool = False
    video_only: bool = False
    genie_like: bool = False
    inverse_dynamic: bool = False
    action_to_video: bool = False
    classifier_free_guidance_prob_img: float = 0.0
    classifier_free_guidance_prob_action: float = 0.0

    attn_moe: bool = False
    action_ffn_dim: int = -1
    fully_share: bool = False
    copy_action: bool = True
    action_inner_dim: int = -1
    action_embedder_bias: bool = True
    latent_action: bool = False
    concat_action_latent: bool = False
    latent_action_merge: str = "select"
    latent_action_dim: int = 4
    action_patch_size: Tuple[int, int, int] = (1, 2, 2)
    num_cameras: int = 1
    xsa: bool = False
    xsa_va_separate: bool = False

    def __post_init__(self) -> None:
        self.patch_size = tuple(self.patch_size)
        self.action_patch_size = tuple(self.action_patch_size)
        inner_dim = self.num_attention_heads * self.attention_head_dim
        if self.action_inner_dim <= 0:
            self.action_inner_dim = inner_dim
        if self.action_ffn_dim <= 0:
            self.action_ffn_dim = round(
                self.ffn_dim * self.action_inner_dim / inner_dim
            )
        if self.fully_share:
            if self.attn_moe:
                raise ValueError(
                    "fully_share=True and attn_moe=True are mutually exclusive"
                )
            self.action_inner_dim = inner_dim
            self.action_ffn_dim = self.ffn_dim
        if not self.fully_share and not self.attn_moe:
            if self.action_inner_dim != inner_dim:
                raise ValueError(
                    "shared attention projections require action_inner_dim "
                    f"to equal inner_dim ({inner_dim})"
                )
        if self.attn_mode != "flex":
            raise ValueError(
                "Migrated RepWAM models support only attn_mode='flex'; "
                f"got {self.attn_mode!r}"
            )




# -----------------------------------------------------------------------------
# RepWAM FlexAttention operators
# -----------------------------------------------------------------------------

def repwam_custom_sdpa(q, k, v, block_mask=None):
    # SDPA has no FlexAttention BlockMask path. Accept the kwarg for signature
    # compatibility with FlashAttentionVarlen.forward, but raise if a caller
    # actually supplies one — silently ignoring it would corrupt causal eval.
    if block_mask is not None:
        raise ValueError(
            "repwam_custom_sdpa does not consume FlexAttention block_mask. "
            "Causal/Flex inference requires attn_mode='flashattn_varlen'."
        )
    out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
    return out.transpose(1, 2)

def find_first_indices(tensor, target):
    tensor_exp = tensor.unsqueeze(0)   # [1, N]
    target_exp = target.unsqueeze(1)   # [M, 1]
    matches = (tensor_exp == target_exp)
    indices = torch.arange(tensor.size(0)).to(tensor.device).expand_as(matches)
    indices = torch.where(matches, indices, torch.full_like(indices, tensor.size(0)))
    first_indices, _ = indices.min(dim=1)
    first_indices[first_indices == tensor.size(0)] = -1
    return first_indices

def chunk_ranges(tensor):
    diff = torch.diff(tensor) != 0
    change_indices = torch.where(diff)[0] + 1
    boundaries = torch.cat([
        torch.tensor([0], device=tensor.device),
        change_indices,
        torch.tensor([len(tensor)], device=tensor.device)
    ])
    ranges = torch.stack([boundaries[:-1], boundaries[1:]], dim=1)
    return ranges

class FlashAttentionVarlen(torch.nn.Module):
    seqlen_q: torch.Tensor = None
    seqlen_kv: torch.Tensor = None
    cu_seqlens_q: torch.Tensor = None
    cu_seqlens_kv: torch.Tensor = None

    flex_attn: ClassVar[Callable] = torch.compile(
        flex_attention, dynamic=True, #mode="max-autotune-no-cudagraphs"
    )
    compiled_create_block_mask: ClassVar[Callable] = torch.compile(create_block_mask)
    # flex_attn: ClassVar[Callable] = flex_attention
    # compiled_create_block_mask: ClassVar[Callable] = create_block_mask

    flex_df_mask: ClassVar[BlockMask] = None
    flex_tf_mask: ClassVar[BlockMask] = None
    flex_cross_mask: ClassVar[BlockMask] = None
    # issues.md #11+#12: these are PROCESS-WIDE GLOBAL state. Every model
    # forward overwrites them, and attention reads whatever is set at
    # forward time. This is only safe when exactly one model forward is
    # active in the process at any moment. Risks:
    #   - Multiple websocket clients interleaving requests in sync server.
    #   - Async flash paths that do NOT call build_flex_infer_self_mask()
    #     before attention will use a stale mask from a prior call (issue #11).
    #   - Any future intra-process parallel inference will corrupt masks
    #     between mask construction and attention execution.
    # Recommended fix: move these to per-instance state + assert the mask is
    # freshly built for the current call. Not done in this pass — caller
    # must ensure single-threaded inference and build_flex_infer_self_mask
    # is called before every attention forward.

    magi_q_ranges: ClassVar = None
    magi_k_ranges: ClassVar = None
    magi_max_seqlen_q: ClassVar = None
    magi_max_seqlen_k: ClassVar = None
    magi_attn_type_map: ClassVar = None

    def __init__(
        self,
        attn_type: str = "self-attention",
    ) -> None:
        super().__init__()
        if attn_type not in ["self-attention", "cross-attention"]:
            raise ValueError(f"Unrecognized attn_type {attn_type}.")
        self.attn_type = attn_type

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        dtype=torch.bfloat16,
        block_mask=None,
    ) -> torch.Tensor:
        # note flash attentionv3 require input shape: [batch_size, seq_len, num_heads, head_dim]

        q_varlen = rearrange(query[0], "s n d -> 1 n s d")
        k_varlen = rearrange(key[0], "s n d -> 1 n s d")
        v_varlen = rearrange(value[0], "s n d -> 1 n s d")

        half_dtypes = (torch.float16, torch.bfloat16)
        assert dtype in half_dtypes
        def half(x):
            return x if x.dtype in half_dtypes else x.to(dtype)

        q_varlen = half(q_varlen)
        k_varlen = half(k_varlen)
        v_varlen = half(v_varlen)
        q_varlen = q_varlen.to(v_varlen.dtype)
        k_varlen = k_varlen.to(v_varlen.dtype)

        # Inference callers pass an explicit block_mask; training paths still
        # fall back to the class-global mask written by build_causal_atten_mask_v2.
        if block_mask is None:
            if self.attn_type == "self-attention":
                block_mask = FlashAttentionVarlen.flex_df_mask
            elif self.attn_type == "cross-attention":
                block_mask = FlashAttentionVarlen.flex_cross_mask

        x_out = FlashAttentionVarlen.flex_attn(q_varlen, k_varlen, v_varlen, block_mask=block_mask, kernel_options = {
                                                    "BLOCK_M": 64,
                                                    "BLOCK_N": 64,
                                                    "BLOCK_M1": 32,
                                                    "BLOCK_N1": 64,
                                                    "BLOCK_M2": 64,
                                                    "BLOCK_N2": 32,
                                                })

        x_out = rearrange(x_out, "b n s d -> b s n d")
        return x_out

    @staticmethod
    @torch.no_grad()
    def init_cu_seqlens(
        n_seq: int,
        q_seq_len_list: list[int],
        kv_seq_len_list: list[int],
        torch_device: str = "cuda",
    ) -> None:
        seqlen_q = torch.tensor(q_seq_len_list, dtype=torch.int32, device=torch_device)
        cu_seqlens_q = torch.zeros(n_seq + 1, dtype=torch.int32, device=torch_device)
        cu_seqlens_q[1:] = torch.cumsum(seqlen_q, dim=0)
        FlashAttentionVarlen.seqlen_q = seqlen_q
        FlashAttentionVarlen.cu_seqlens_q = cu_seqlens_q

        seqlen_kv = torch.tensor(kv_seq_len_list, dtype=torch.int32, device=torch_device)
        cu_seqlens_kv = torch.zeros(n_seq + 1, dtype=torch.int32, device=torch_device)
        cu_seqlens_kv[1:] = torch.cumsum(seqlen_kv, dim=0)
        FlashAttentionVarlen.seqlen_kv = seqlen_kv
        FlashAttentionVarlen.cu_seqlens_kv = cu_seqlens_kv


    @staticmethod
    @torch.no_grad()
    def init_flex_full_mask(seq_len_q, seq_len_kv, device):
        def mask_mod(b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor):
            return (q_idx > -1) | (kv_idx > -1)
        block_mask = FlashAttentionVarlen.compiled_create_block_mask(
                mask_mod, 1, 1, seq_len_q, seq_len_kv, device=device, _compile=True
            )
        FlashAttentionVarlen.flex_df_mask = block_mask
        return block_mask

    @staticmethod
    @torch.no_grad()
    def init_flex_infer_self_mask(
        query_type_ids,
        key_type_ids,
        query_seq_ids,
        key_seq_ids,
        query_frame_ids,
        key_frame_ids,
        device,
        action_to_video,
        window_size,
        drop_recent_window_prob,
    ):
        mask_mod = FlashAttentionVarlen._get_infer_self_mask_mod(
            query_type_ids,
            key_type_ids,
            query_seq_ids,
            key_seq_ids,
            query_frame_ids,
            key_frame_ids,
            action_to_video,
            window_size,
            drop_recent_window_prob,
        )
        block_mask = FlashAttentionVarlen.compiled_create_block_mask(
                    mask_mod, 1, 1, len(query_type_ids), len(key_type_ids), device=device, _compile=True
                )
        FlashAttentionVarlen.flex_df_mask = block_mask
        return block_mask


    @staticmethod
    @torch.no_grad()
    def _get_infer_self_mask_mod(
        query_type_ids,
        key_type_ids,
        query_seq_ids,
        key_seq_ids,
        query_frame_ids,
        key_frame_ids,
        action_to_video,
        window_size=-1,
        drop_recent_window_prob=0,
    ):
        def window_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (window_size == -1) | ((query_frame_ids[q_idx] - key_frame_ids[kv_idx]).abs() <= window_size)

            # return window_size >=0 & ((query_frame_ids[q_idx] - key_frame_ids[kv_idx]).abs() <= window_size)

        def exclude_padding_and_seq_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (key_type_ids[kv_idx] != -1) & (query_seq_ids[q_idx] == key_seq_ids[kv_idx])

        def action_to_video_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (query_type_ids[q_idx] == 1) | ((query_type_ids[q_idx] == 0) & (key_type_ids[kv_idx] == 0))

        def skip_last_video_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            # return ((query_frame_ids[q_idx] - key_frame_ids[kv_idx]).abs() != skip_id) | (query_frame_ids[q_idx] < 4) | (key_type_ids[kv_idx] == 1)
            return (key_type_ids[kv_idx] == 1) | (query_frame_ids[q_idx] < 4) | \
            ((query_type_ids[q_idx] == 1) & ((query_frame_ids[q_idx] - key_frame_ids[kv_idx]).abs() != 3)) | \
            ((query_type_ids[q_idx] == 0) & ((query_frame_ids[q_idx] - key_frame_ids[kv_idx]).abs() != 2))

        if random.random() < drop_recent_window_prob:
            basic_mask = and_masks(exclude_padding_and_seq_mask, window_mask, skip_last_video_mask)
        else:
            basic_mask = and_masks(exclude_padding_and_seq_mask, window_mask)
        return basic_mask

    @staticmethod
    @torch.no_grad()
    def init_flex_cross_mask(
        query_seq_ids,
        key_seq_ids,
        device: str = "cuda",
    ):
        mask_mod = FlashAttentionVarlen._get_cross_mask_mod(query_seq_ids, key_seq_ids)
        block_mask = FlashAttentionVarlen.compiled_create_block_mask(
                    mask_mod, 1, 1, len(query_seq_ids), len(key_seq_ids), device=device, _compile=True
                )
        FlashAttentionVarlen.flex_cross_mask = block_mask
        return block_mask

    @staticmethod
    @torch.no_grad()
    def _get_cross_mask_mod(
        query_seq_ids,
        key_seq_ids,
    ):
        def seq_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (query_seq_ids[q_idx] == key_seq_ids[kv_idx])
        return seq_mask

    @staticmethod
    @torch.no_grad()
    def init_flex_dftf_mask(
        seq_ids: torch.Tensor,
        frame_ids: torch.Tensor,
        noise_ids: torch.Tensor,
        type_ids: torch.Tensor,
        window_size: int = -1,
        max_window_size: int = 20,
        drop_recent_window_prob: float = 0.0,
        max_drop_recent_window: int = 2,
        attention_op: str = 'TF',#DF or TF or magi
        device: str = "cuda",
        use_magi: bool = True,
        video_only: bool = True,
        genie_like: bool = False,
        inverse_dynamic: bool = False,
        action_to_video: bool = False,
        fdm: bool = False,
    ):
        if use_magi:
            FlashAttentionVarlen._get_magi_qk_range(seq_ids, frame_ids, noise_ids, window_size, max_window_size, attention_op)
        else:
            mask_mod = FlashAttentionVarlen._get_block_causal_mask_mod_v2(seq_ids, frame_ids, noise_ids, type_ids, window_size, max_window_size, drop_recent_window_prob, max_drop_recent_window, attention_op, video_only, genie_like, inverse_dynamic, action_to_video, fdm)
            block_mask = FlashAttentionVarlen.compiled_create_block_mask(
                    mask_mod, 1, 1, len(seq_ids), len(seq_ids), device=device, _compile=True
                )
            FlashAttentionVarlen.flex_df_mask = block_mask

    @staticmethod
    @torch.no_grad()
    def _get_commom_qk_range(frame_ids, seq_ids, window_size):
        q_ranges = chunk_ranges(frame_ids)
        ori_start_id = q_ranges[:, 0].squeeze()
        k_start = find_first_indices(seq_ids, seq_ids[ori_start_id])
        chunk_size = q_ranges[:, 1 : 2] - q_ranges[:, 0 : 1]
        max_key_size = chunk_size * window_size
        min_key_st = q_ranges[:, 1:] - max_key_size
        if window_size < 0:
            min_key_st *= 0
        k_start = torch.maximum(k_start[..., None], min_key_st)
        k_ranges = torch.cat([k_start, q_ranges[:, 1:]], dim=-1)
        return q_ranges, k_ranges

    @staticmethod
    @torch.no_grad()
    def _get_magi_qk_range(seq_ids, frame_ids, noise_ids, window_size, max_window_size, attention_op):
        base_mask = (seq_ids >= 0)
        seq_ids = seq_ids[base_mask]
        frame_ids = frame_ids[base_mask]
        noise_ids = noise_ids[base_mask]
        if window_size == 0:
            window_size = random.randint(1, max_window_size)
        if attention_op == 'DF':
            q_ranges, k_ranges = FlashAttentionVarlen._get_commom_qk_range(frame_ids, seq_ids, window_size)
            FlashAttentionVarlen.magi_q_ranges = q_ranges.int()
            FlashAttentionVarlen.magi_k_ranges = k_ranges.int()
            FlashAttentionVarlen.magi_max_seqlen_q = (q_ranges[:, 1] - q_ranges[:, 0]).max().detach().cpu().item()
            FlashAttentionVarlen.magi_max_seqlen_k = (k_ranges[:, 1] - k_ranges[:, 0]).max().detach().cpu().item()
            FlashAttentionVarlen.magi_attn_type_map = torch.zeros_like(q_ranges[:, 0]).int()
        elif attention_op == 'TF':
            clean_mask = noise_ids
            noise_mask = (~clean_mask)
            clean_token_num = clean_mask.sum()
            clean_seq_ids = seq_ids[clean_mask]
            clean_frame_ids = frame_ids[clean_mask]
            clean_to_clean_q_ranges, clean_to_clean_k_ranges = FlashAttentionVarlen._get_commom_qk_range(clean_frame_ids, clean_seq_ids, window_size)
            noise_to_noise_q_ranges = clean_to_clean_q_ranges + clean_token_num
            noise_to_noise_k_ranges = noise_to_noise_q_ranges
            noise_to_clean_q_ranges = noise_to_noise_q_ranges
            chunk_size = noise_to_clean_q_ranges[:, 1:] - noise_to_clean_q_ranges[:, :1]
            noise_to_clean_k_ranges = deepcopy(clean_to_clean_k_ranges)
            noise_to_clean_k_ranges[:, 1:] -= chunk_size
            none_mask = (noise_to_clean_k_ranges[:, 1] > noise_to_clean_k_ranges[:, 0])
            noise_to_clean_q_ranges = noise_to_clean_q_ranges[none_mask]
            noise_to_clean_k_ranges = noise_to_clean_k_ranges[none_mask]
            q_ranges = torch.cat([clean_to_clean_q_ranges, noise_to_noise_q_ranges, noise_to_clean_q_ranges], dim=0)
            k_ranges = torch.cat([clean_to_clean_k_ranges, noise_to_noise_k_ranges, noise_to_clean_k_ranges], dim=0)
            FlashAttentionVarlen.magi_q_ranges = q_ranges.int()
            FlashAttentionVarlen.magi_k_ranges = k_ranges.int()
            FlashAttentionVarlen.magi_max_seqlen_q = (q_ranges[:, 1] - q_ranges[:, 0]).max().detach().cpu().item()
            FlashAttentionVarlen.magi_max_seqlen_k = (k_ranges[:, 1] - k_ranges[:, 0]).max().detach().cpu().item()
            FlashAttentionVarlen.magi_attn_type_map = torch.zeros_like(q_ranges[:, 0]).int()
        else:
            raise ValueError(f"Invalid attention op: {attention_op}!")

    @staticmethod
    @torch.no_grad()
    def _get_block_causal_mask_mod_v2(seq_ids, frame_ids, noise_ids, type_ids, window_size, max_window_size, drop_recent_window_prob, max_drop_recent_window, attention_op, video_only, genie_like=False, inverse_dynamic=False, action_to_video=False, fdm=False):
        if window_size == 0:
            window_size = random.randint(4, max_window_size)

        # min_window_size = random.randint(1, max_drop_recent_window) if random.random() < drop_recent_window_prob else 0
        # min_window_size = min(min_window_size, window_size - 2) if window_size > 0 else min_window_size

        def seq_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (seq_ids[q_idx] == seq_ids[kv_idx])

        def block_causal_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (frame_ids[kv_idx] <= frame_ids[q_idx])

        def block_causal_mask_exclude_self(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (frame_ids[kv_idx] < frame_ids[q_idx])

        def not_action_to_recent_video(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            # This is action to recent video:
            # ((type_ids[q_idx] == 1) & (type_ids[kv_idx] == 0) & (frame_ids[q_idx] == frame_ids[kv_idx] + 1))
            return ((type_ids[q_idx] == 0) | (type_ids[kv_idx] == 1) | (frame_ids[q_idx] != frame_ids[kv_idx] + 1))

        def video_to_recent_action(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return ((type_ids[q_idx] == 0) & (type_ids[kv_idx] == 1) & (frame_ids[q_idx] == frame_ids[kv_idx] - 1))

        def block_self_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (frame_ids[kv_idx] == frame_ids[q_idx])

        def block_window_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor, window_size: int
        ):
            return ((frame_ids[q_idx] - frame_ids[kv_idx]).abs() <= window_size)

        def clean2clean_mask(
                b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (noise_ids[q_idx] == 1) & (noise_ids[kv_idx] == 1)

        def noise2clean_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (noise_ids[q_idx] == 0) & (noise_ids[kv_idx] == 1)
        def noise2noise_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (noise_ids[q_idx] == 0) & (noise_ids[kv_idx] == 0)
        def exclude_action_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (type_ids[q_idx] == 0) & (type_ids[kv_idx] == 0)

        def action_to_video_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (type_ids[q_idx] == 1) | ((type_ids[q_idx] == 0) & (type_ids[kv_idx] == 0))

        def genie_like_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return ((noise_ids[q_idx] == 1) & (noise_ids[kv_idx] == 1) & (type_ids[q_idx] == 0) & (type_ids[kv_idx] == 0)) | \
                   ((noise_ids[kv_idx] == 1) & (type_ids[kv_idx] == 0) & (noise_ids[q_idx] == 0) & (type_ids[q_idx] == 1)) | \
                   ((noise_ids[q_idx] == 0) & (noise_ids[kv_idx] == 0) & (type_ids[q_idx] == 1) & (type_ids[kv_idx] == 1))

        def drop_recent_video_chunk_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            # return ((frame_ids[q_idx] - frame_ids[kv_idx]).abs() >= min_window_size) \
            # | (type_ids[kv_idx] == 1) | (frame_ids[q_idx] < 4)
            return (type_ids[kv_idx] == 1) | (frame_ids[q_idx] < 4) | \
            ((type_ids[q_idx] == 1) & ((frame_ids[q_idx] - frame_ids[kv_idx]).abs() != 3)) | \
            ((type_ids[q_idx] == 0) & ((frame_ids[q_idx] - frame_ids[kv_idx]).abs() != 2))

        if attention_op == 'DF':
            mask_list = [seq_mask, block_causal_mask]
            if window_size > 0:
                mask_list.append(block_window_mask)

            if not inverse_dynamic:
                if video_only:
                    mask_list.append(exclude_action_mask)
                if action_to_video:
                    mask_list.append(action_to_video_mask)

            return and_masks(*mask_list)
        elif attention_op == 'TF':
            mask_list = []
            mask_list.append(and_masks(clean2clean_mask, block_causal_mask))

            if fdm:
                fdm_mask = and_masks(block_causal_mask_exclude_self, not_action_to_recent_video)
                fdm_mask = or_masks(fdm_mask, video_to_recent_action)
                mask_list.append(and_masks(noise2clean_mask, fdm_mask))
            else:
                # Default mode: noisy_action attends to clean_video from earlier frames
                mask_list.append(and_masks(noise2clean_mask, block_causal_mask_exclude_self))
                # Also add same-frame noisy->noisy attention
                mask_list.append(and_masks(noise2noise_mask, block_self_mask))

            mask = or_masks(*mask_list)
            mask = and_masks(mask, seq_mask)
            # mask = and_masks(mask, drop_recent_video_chunk_mask) if random.random() < drop_recent_window_prob else mask
            if window_size > 0:
                mask = and_masks(mask, partial(block_window_mask, window_size=window_size))

            if not inverse_dynamic:
                if genie_like:
                    mask = and_masks(mask, genie_like_mask)
                else:
                    if video_only:
                        mask = and_masks(mask, exclude_action_mask)
                    if action_to_video:
                        mask = and_masks(mask, action_to_video_mask)
            return mask
        else:
            raise ValueError(f"Invalid attention op: {attention_op}!")

class SageAttentionVarlen(torch.nn.Module):
    seqlen_q: torch.Tensor = None
    seqlen_kv: torch.Tensor = None
    cu_seqlens_q: torch.Tensor = None
    cu_seqlens_kv: torch.Tensor = None

    flex_attn: ClassVar[Callable] = torch.compile(
        flex_attention, dynamic=True, #mode="max-autotune-no-cudagraphs"
    )
    compiled_create_block_mask: ClassVar[Callable] = torch.compile(create_block_mask)
    # flex_attn: ClassVar[Callable] = flex_attention
    # compiled_create_block_mask: ClassVar[Callable] = create_block_mask
    flex_df_mask: ClassVar[BlockMask] = None
    flex_tf_mask: ClassVar[BlockMask] = None

    def __init__(
        self,
        attn_type: str = "self-attention",
    ) -> None:
        super().__init__()
        if attn_type not in ["self-attention", "cross-attention"]:
            raise ValueError(f"Unrecognized attn_type {attn_type}.")
        self.attn_type = attn_type

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        dtype=torch.bfloat16,
        block_mask=None,
    ) -> torch.Tensor:
        if block_mask is not None:
            raise ValueError(
                "SageAttentionVarlen does not consume explicit FlexAttention block_mask. "
                "Causal/Flex inference requires attn_mode='flashattn_varlen'."
            )
        # note sage attention require input shape: [batch_size, seq_len, num_heads, head_dim]
        q_varlen = query[0]
        k_varlen = key[0]
        v_varlen = value[0]

        use_flex = (SageAttentionVarlen.flex_df_mask or SageAttentionVarlen.flex_tf_mask) and \
                (self.attn_type == "self-attention")

        if use_flex:
            q_varlen = rearrange(q_varlen, "s n d -> 1 n s d")
            k_varlen = rearrange(k_varlen, "s n d -> 1 n s d")
            v_varlen = rearrange(v_varlen, "s n d -> 1 n s d")


        half_dtypes = (torch.float16, torch.bfloat16)
        assert dtype in half_dtypes
        def half(x):
            return x if x.dtype in half_dtypes else x.to(dtype)

        q_varlen = half(q_varlen)
        k_varlen = half(k_varlen)
        v_varlen = half(v_varlen)
        q_varlen = q_varlen.to(v_varlen.dtype)
        k_varlen = k_varlen.to(v_varlen.dtype)

        if self.attn_type == "self-attention":
            if (SageAttentionVarlen.flex_df_mask is not None) and use_flex:
                block_mask = SageAttentionVarlen.flex_df_mask
                x_out = SageAttentionVarlen.flex_attn(q_varlen, k_varlen, v_varlen, block_mask=block_mask, kernel_options = {
                                                        "BLOCK_M": 64,
                                                        "BLOCK_N": 64,
                                                        "BLOCK_M1": 32,
                                                        "BLOCK_N1": 64,
                                                        "BLOCK_M2": 64,
                                                        "BLOCK_N2": 32,
                                                    })
            else:
                x_out = sageattn_varlen(
                    q_varlen, k_varlen, v_varlen,
                    cu_seqlens_q=SageAttentionVarlen.cu_seqlens_q,
                    cu_seqlens_k=SageAttentionVarlen.cu_seqlens_q,
                    max_seqlen_q=max(SageAttentionVarlen.seqlen_q),
                    max_seqlen_k=max(SageAttentionVarlen.seqlen_q),
                    is_causal=False,
                )
        elif self.attn_type == "cross-attention":
            x_out = sageattn_varlen(
                q_varlen, k_varlen, v_varlen,
                cu_seqlens_q=SageAttentionVarlen.cu_seqlens_q,
                cu_seqlens_k=SageAttentionVarlen.cu_seqlens_kv,
                max_seqlen_q=max(SageAttentionVarlen.seqlen_q),
                max_seqlen_k=max(SageAttentionVarlen.seqlen_kv),
                is_causal=False,
            )
        if not use_flex:
            x_out = x_out[None, ...] # add batch_size dim
        else:
            x_out = rearrange(x_out, "b n s d -> b s n d")
        return x_out

    @staticmethod
    @torch.no_grad()
    def init_cu_seqlens(
        n_seq: int,
        q_seq_len_list: list[int],
        kv_seq_len_list: list[int],
        torch_device: str = "cuda",
    ) -> None:
        seqlen_q = torch.tensor(q_seq_len_list, dtype=torch.int32, device=torch_device)
        cu_seqlens_q = torch.zeros(n_seq + 1, dtype=torch.int32, device=torch_device)
        cu_seqlens_q[1:] = torch.cumsum(seqlen_q, dim=0)
        SageAttentionVarlen.seqlen_q = seqlen_q
        SageAttentionVarlen.cu_seqlens_q = cu_seqlens_q

        seqlen_kv = torch.tensor(kv_seq_len_list, dtype=torch.int32, device=torch_device)
        cu_seqlens_kv = torch.zeros(n_seq + 1, dtype=torch.int32, device=torch_device)
        cu_seqlens_kv[1:] = torch.cumsum(seqlen_kv, dim=0)
        SageAttentionVarlen.seqlen_kv = seqlen_kv
        SageAttentionVarlen.cu_seqlens_kv = cu_seqlens_kv

    @staticmethod
    @torch.no_grad()
    def init_flex_full_mask(seq_len_q, seq_len_kv, device):
        def mask_mod(b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor):
            return (q_idx > -1) | (kv_idx > -1)
        block_mask = SageAttentionVarlen.compiled_create_block_mask(
                mask_mod, 1, 1, seq_len_q, seq_len_kv, device=device, _compile=True
            )
        SageAttentionVarlen.flex_df_mask = block_mask

    @staticmethod
    @torch.no_grad()
    def init_flex_dftf_mask(
        seq_ids: torch.Tensor,
        frame_ids: torch.Tensor,
        noise_ids: torch.Tensor,
        type_ids: torch.Tensor,
        window_size: int = -1,
        max_window_size: int = 20,
        attention_op: str = 'TF',#DF or TF
        device: str = "cuda",
    ):
        mask_mod = SageAttentionVarlen._get_block_causal_mask_mod_v2(seq_ids, frame_ids, noise_ids, type_ids, window_size, max_window_size, attention_op)
        block_mask = SageAttentionVarlen.compiled_create_block_mask(
                mask_mod, 1, 1, len(seq_ids), len(seq_ids), device=device, _compile=True
            )
        SageAttentionVarlen.flex_df_mask = block_mask
    @staticmethod
    @torch.no_grad()
    def _get_block_causal_mask_mod_v2(seq_ids, frame_ids, noise_ids, type_ids, window_size, max_window_size, attention_op):
        def seq_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (seq_ids[q_idx] == seq_ids[kv_idx])

        def block_causal_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (frame_ids[kv_idx] <= frame_ids[q_idx])

        def block_causal_mask_exclude_self(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (frame_ids[kv_idx] < frame_ids[q_idx])

        def block_self_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (frame_ids[kv_idx] == frame_ids[q_idx])

        def block_window_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return ((frame_ids[q_idx] - frame_ids[kv_idx]).abs() <= window_size)

        def clean2clean_mask(
                b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (noise_ids[q_idx] == 1) & (noise_ids[kv_idx] == 1)

        def noise2clean_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (noise_ids[q_idx] == 0) & (noise_ids[kv_idx] == 1)
        def noise2noise_mask(
            b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ):
            return (noise_ids[q_idx] == 0) & (noise_ids[kv_idx] == 0)

        if window_size == 0:
            window_size = random.randint(1, max_window_size)
        if attention_op == 'DF':
            mask_list = [seq_mask, block_causal_mask]
            if window_size > 0:
                mask_list.append(block_window_mask)
            return and_masks(*mask_list)
        elif attention_op == 'TF':
            mask_list = []
            mask_list.append(and_masks(clean2clean_mask, block_causal_mask))
            # Default mode: noisy_action attends to clean_video from earlier frames
            mask_list.append(and_masks(noise2clean_mask, block_causal_mask_exclude_self))
            # Also add same-frame noisy->noisy attention
            mask_list.append(and_masks(noise2noise_mask, block_self_mask))
            mask = or_masks(*mask_list)
            mask = and_masks(mask, seq_mask)
            if window_size > 0:
                mask = and_masks(mask, block_window_mask)
            return mask
        else:
            raise ValueError(f"Invalid attention op: {attention_op}!")

def build_attn_op(
    attn_mode: str = "flex",
    attn_type: str = "self-attention",
):
    if attn_mode in {"flex", "flashattn_varlen"}:
        # ``flashattn_varlen`` was the historical name, but this class has
        # always dispatched to torch FlexAttention when a causal block mask
        # is present. New configs use the accurate ``flex`` spelling.
        return FlashAttentionVarlen(attn_type)
    elif attn_mode == 'torch':
        return repwam_custom_sdpa
    else:
        raise ValueError(
            f"Unsupported RepWAM attention mode {attn_mode!r}; use 'flex'"
        )

def build_causal_atten_mask_v2(
    seq_ids: torch.Tensor,
    frame_ids: torch.Tensor,
    noise_ids: torch.Tensor,
    type_ids:torch.Tensor,
    window_size: int = -1,
    max_window_size: int = 20,
    drop_recent_window_prob: float = 0.0,
    max_drop_recent_window: int = 2,
    attn_mode: str = "flex",
    attention_op: str = 'TF',#DF or TF
    device: str = "cuda",
    use_magi: bool = False,
    video_only: bool = True,
    genie_like: bool = False,
    inverse_dynamic: bool = False,
    action_to_video: bool = False,
    fdm: bool = False,
):
    if attention_op not in ["DF", "TF"]:#flash_blocksparse_attn_func is not supported by flash attention2
        raise ValueError(f"Unrecognized attention_op {attention_op}.")
    if attn_mode in {"flex", "flashattn_varlen"}:
        FlashAttentionVarlen.init_flex_dftf_mask(seq_ids, frame_ids, noise_ids, type_ids, window_size, max_window_size, drop_recent_window_prob, max_drop_recent_window, attention_op, device, use_magi=use_magi, video_only=video_only, genie_like=genie_like, inverse_dynamic=inverse_dynamic, action_to_video=action_to_video, fdm=fdm)
    else:
        raise ValueError(f"Unsupported RepWAM attention mode {attn_mode!r}")

def build_flex_cross_mask(
    query_seq_ids,
    key_seq_ids,
    device: str = "cuda",
):
    return FlashAttentionVarlen.init_flex_cross_mask(
        query_seq_ids,
        key_seq_ids,
        device,
    )

def build_flex_infer_self_mask(
    query_type_ids,
    key_type_ids,
    query_seq_ids,
    key_seq_ids,
    query_frame_ids,
    key_frame_ids,
    device: str = "cuda",
    action_to_video: bool = False,
    window_size=-1,
    drop_recent_window_prob=0,
):
    return FlashAttentionVarlen.init_flex_infer_self_mask(
        query_type_ids,
        key_type_ids,
        query_seq_ids,
        key_seq_ids,
        query_frame_ids,
        key_frame_ids,
        device,
        action_to_video,
        window_size,
        drop_recent_window_prob,
    )

def build_infer_flex_mask(
    seq_len_q,
    seq_len_kv,
    attn_mode,
    device,
):
    if attn_mode in {"flex", "flashattn_varlen"}:
        return FlashAttentionVarlen.init_flex_full_mask(
        seq_len_q,
        seq_len_kv,
        device
        )
    else:
        raise ValueError(f"Unsupported RepWAM attention mode {attn_mode!r}")

def build_attn_mask(
    n_seq: int,
    q_seq_len_list: list[int],
    kv_seq_len_list: list[int],
    attn_mode: str = "flex",
    device: str = "cuda",
):
    if attn_mode in {"flex", "flashattn_varlen"}:
        FlashAttentionVarlen.init_cu_seqlens(n_seq, q_seq_len_list, kv_seq_len_list, device)
    else:
        raise ValueError(f"Unsupported RepWAM attention mode {attn_mode!r}")

if __name__ == '__main__':
    batch_size = 4
    q_seq_len = 6440
    kv_seq_len = 512
    num_head = 12
    head_dim = 128

    torch_device = 'cuda'
    torch_dtype = torch.bfloat16

    q = torch.randn(batch_size, num_head, q_seq_len, head_dim, dtype=torch_dtype, device=torch_device)
    k = torch.randn(batch_size, num_head, kv_seq_len, head_dim, dtype=torch_dtype, device=torch_device)
    v = torch.randn(batch_size, num_head, kv_seq_len, head_dim, dtype=torch_dtype, device=torch_device)

    build_attn_mask(
        n_seq=4,
        q_seq_len_list=[q_seq_len]*batch_size,
        kv_seq_len_list=[kv_seq_len]*batch_size,
    )

    print(FlashAttentionVarlen.seqlen_q)
    print(FlashAttentionVarlen.seqlen_kv)
    print(FlashAttentionVarlen.cu_seqlens_q)
    print(FlashAttentionVarlen.cu_seqlens_kv)

    # * flash attn
    flash_attn = build_attn_op(attn_mode="flashattn")

    q_sdpa = rearrange(q, "b n s d -> b s n d")
    k_sdpa = rearrange(k, "b n s d -> b s n d")
    v_sdpa = rearrange(v, "b n s d -> b s n d")
    x_sdpa_selfattn = flash_attn(q_sdpa, q_sdpa, q_sdpa)
    x_sdpa_crossattn = flash_attn(q_sdpa, k_sdpa, v_sdpa)

    # * flash/sage attn varlen
    flash_selfattn_varlen = build_attn_op(attn_mode="flashattn_varlen", attn_type="self-attention")
    flash_crossattn_varlen = build_attn_op(attn_mode="flashattn_varlen", attn_type="cross-attention")
    # flash_selfattn_varlen = build_attn_op(attn_mode="sageattn_varlen", attn_type="self-attention")
    # flash_crossattn_varlen = build_attn_op(attn_mode="sageattn_varlen", attn_type="cross-attention")

    q_varlen = rearrange(q, "b n s d -> n (b s) d")[None, ...]
    k_varlen = rearrange(k, "b n s d -> n (b s) d")[None, ...]
    v_varlen = rearrange(v, "b n s d -> n (b s) d")[None, ...]
    x_varlen_selfattn = flash_selfattn_varlen(q_varlen, q_varlen, q_varlen)
    x_varlen_crossattn = flash_crossattn_varlen(q_varlen, k_varlen, v_varlen)

    x_varlen_selfattn = rearrange(x_varlen_selfattn, "1 n (b s) d -> (1 b) s n d", b=batch_size, n=num_head)
    x_varlen_crossattn = rearrange(x_varlen_crossattn, "1 n (b s) d -> (1 b) s n d", b=batch_size, n=num_head)

    print(x_sdpa_selfattn.shape)
    print(x_varlen_selfattn.shape)

    # * compute loss
    mean_diff_selfattn = (x_sdpa_selfattn - x_varlen_selfattn).abs().mean().item()
    mean_diff_crossattn = (x_sdpa_crossattn - x_varlen_crossattn).abs().mean().item()
    print(f"mean Abs Diff (flash self attention): {mean_diff_selfattn:.6f}")
    print(f"mean Abs Diff (flash cross attention): {mean_diff_crossattn:.6f}")


# -----------------------------------------------------------------------------
# RepWAM attention
# -----------------------------------------------------------------------------

def _get_qkv_projections(attn: "RepWAMAttention", hs_latent, hs_action, hs_pad, encoder_hidden_states, cross_cache):
    """Compute Q/K/V projections from separate latent/action/pad tensors.

    Args:
        hs_latent: (B, S_v, d) or None
        hs_action: (B, S_a, ad) or None  — already at action_inner_dim
        hs_pad: (B, S_pad, d) — padding for flash attention alignment
        encoder_hidden_states: text embeddings for cross-attention, or None for self-attention
        cross_cache: cached K/V for cross-attention
    """
    _, S, _ = hs_pad.shape

    if attn.fused_projections:
        raise NotImplementedError

    if attn.cross_attention_dim_head is None:
        # Self-attention: Q/K/V from hidden states
        if hs_latent is not None:
            query_latent = attn.to_q(hs_latent)
            key_latent = attn.to_k(hs_latent)
            value_latent = attn.to_v(hs_latent)
            query_latent = attn.norm_q(query_latent)
            query_latent = query_latent.unflatten(2, (attn.heads, -1))
            key_latent = attn.norm_k(key_latent)
            key_latent = key_latent.unflatten(2, (attn.heads, -1))
            value_latent = value_latent.unflatten(2, (attn.heads, -1))
            B, _, N, C = query_latent.shape
            device = query_latent.device
            dtype = query_latent.dtype

        if hs_action is not None:
            # action_to_q/k/v lift from ad → d
            query_action = attn.action_to_q(hs_action)
            key_action = attn.action_to_k(hs_action)
            value_action = attn.action_to_v(hs_action)
            query_action = attn.action_norm_q(query_action)
            query_action = query_action.unflatten(2, (attn.heads, -1))
            key_action = attn.action_norm_k(key_action)
            key_action = key_action.unflatten(2, (attn.heads, -1))
            value_action = value_action.unflatten(2, (attn.heads, -1))
            B, _, N, C = query_action.shape
            device = query_action.device
            dtype = query_action.dtype

        if hs_latent is None:
            query_latent = key_latent = value_latent = torch.zeros([B, 0, N, C], device=device, dtype=dtype)
        if hs_action is None:
            query_action = key_action = value_action = torch.zeros([B, 0, N, C], device=device, dtype=dtype)

        query = torch.cat([query_latent, query_action, torch.zeros([B, S, N, C], device=device, dtype=dtype)], dim=1)
        key = torch.cat([key_latent, key_action, torch.zeros([B, S, N, C], device=device, dtype=dtype)], dim=1)
        value = torch.cat([value_latent, value_action, torch.zeros([B, S, N, C], device=device, dtype=dtype)], dim=1)
    else:
        # Cross-attention: Q from hidden states, K/V from encoder_hidden_states
        if hs_latent is not None:
            query_latent = attn.to_q(hs_latent)
            query_latent = attn.norm_q(query_latent)
            query_latent = query_latent.unflatten(2, (attn.heads, -1))
            B, _, N, C = query_latent.shape
            device = query_latent.device
            dtype = query_latent.dtype

        if hs_action is not None:
            query_action = attn.action_to_q(hs_action)
            query_action = attn.action_norm_q(query_action)
            query_action = query_action.unflatten(2, (attn.heads, -1))
            B, _, N, C = query_action.shape
            device = query_action.device
            dtype = query_action.dtype

        if hs_latent is None:
            query_latent = torch.zeros([B, 0, N, C], device=device, dtype=dtype)
        if hs_action is None:
            query_action = torch.zeros([B, 0, N, C], device=device, dtype=dtype)

        query = torch.cat([query_latent, query_action, torch.zeros([B, S, N, C], device=device, dtype=dtype)], dim=1)

        if cross_cache is not None and cross_cache['k'] is not None:
            key = cross_cache['k']
            value = cross_cache['v']
        else:
            key = attn.to_k(encoder_hidden_states)
            value = attn.to_v(encoder_hidden_states)
            key = attn.norm_k(key)
            key = key.unflatten(2, (attn.heads, -1))
            value = value.unflatten(2, (attn.heads, -1))

    return query, key, value


def _get_added_kv_projections(attn: "RepWAMAttention", encoder_hidden_states_img: torch.Tensor):
    if attn.fused_projections:
        key_img, value_img = attn.to_added_kv(encoder_hidden_states_img).chunk(2, dim=-1)
    else:
        key_img = attn.add_k_proj(encoder_hidden_states_img)
        value_img = attn.add_v_proj(encoder_hidden_states_img)
    return key_img, value_img


class RepWAMAttnProcessor:
    # --- Training monitor ---
    _monitor_enabled = False
    _monitor_stats = []  # list of dicts with per-layer attention logits stats

    def __init__(
        self,
        attn_mode="flex",
        attn_type="self-attention",
        text_seq_len: int = 512,
    ):
        self.attn_op = build_attn_op(attn_mode=attn_mode, attn_type=attn_type)
        self.attn_type = attn_type
        self.attn_caches = {}
        self.text_seq_len = text_seq_len

    def __call__(
        self,
        attn: "RepWAMAttention",
        hs_latent: Optional[torch.Tensor],
        hs_action: Optional[torch.Tensor],
        hs_pad: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        update_cache: int = 0,
        cache_name: str = 'pos',
        block_mask=None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        S_v = hs_latent.shape[1] if hs_latent is not None else 0
        S_a = hs_action.shape[1] if hs_action is not None else 0

        if cache_name not in self.attn_caches:
            self.attn_caches[cache_name] = {'k': None, 'v': None, 'cross': None}

        if self.attn_type == "self-attention":
            cross_cache = None
            kv_cache = self.attn_caches[cache_name]
        else:
            cross_cache = None
            kv_cache = None

        encoder_hidden_states_img = None
        if attn.add_k_proj is not None:
            text_seq_len = self.text_seq_len
            # Validate text sequence length matches the actual text embedding length
            actual_text_len = encoder_hidden_states.shape[1] - (encoder_hidden_states.shape[1] - text_seq_len)
            assert encoder_hidden_states.shape[1] > text_seq_len, (
                f"Text sequence length ({text_seq_len}) must be less than total encoder hidden states ({encoder_hidden_states.shape[1]}). "
                f"Check that text_seq_len config matches the text encoder output."
            )
            image_context_length = encoder_hidden_states.shape[1] - text_seq_len
            encoder_hidden_states_img = encoder_hidden_states[:, :image_context_length]
            encoder_hidden_states = encoder_hidden_states[:, image_context_length:]

        query, key, value = _get_qkv_projections(attn, hs_latent, hs_action, hs_pad, encoder_hidden_states, cross_cache)

        if rotary_emb is not None:
            def apply_rotary_emb_v2(x, freqs):
                x_out = torch.view_as_complex(x.to(torch.float64).reshape(x.shape[0], x.shape[1], x.shape[2], -1, 2))
                x_out = torch.view_as_real(x_out * freqs).flatten(3)
                return x_out.to(x.dtype)

            query = apply_rotary_emb_v2(query, rotary_emb)
            key = apply_rotary_emb_v2(key, rotary_emb)

        # I2V task
        hidden_states_img = None
        if encoder_hidden_states_img is not None:
            key_img, value_img = _get_added_kv_projections(attn, encoder_hidden_states_img)
            key_img = attn.norm_added_k(key_img)
            key_img = key_img.unflatten(2, (attn.heads, -1))
            value_img = value_img.unflatten(2, (attn.heads, -1))
            hidden_states_img = self.attn_op(query, key_img, value_img)
            hidden_states_img = hidden_states_img.flatten(2, 3)
            hidden_states_img = hidden_states_img.type_as(query)

        if kv_cache is not None and kv_cache['k'] is not None:
            if update_cache == 3:
                key = torch.cat([kv_cache['k'][:, :-key.shape[1]], key], dim=1)
                value = torch.cat([kv_cache['v'][:, :-value.shape[1]], value], dim=1)
            else:
                key = torch.cat([kv_cache['k'], key], dim=1)
                value = torch.cat([kv_cache['v'], value], dim=1)

        hidden_states = self.attn_op(query, key, value, block_mask=block_mask)

        if update_cache == 1 or update_cache == 3:
            if kv_cache is not None:
                kv_cache['k'] = key
                kv_cache['v'] = value
            if cross_cache is not None:
                cross_cache['k'] = key
                cross_cache['v'] = value
        elif update_cache == 2:
            del self.attn_caches[cache_name]

        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.type_as(query)

        if hidden_states_img is not None:
            hidden_states = hidden_states + hidden_states_img

        # Split output by sequence positions and apply out projections
        out_latent = None
        out_action = None

        if S_v > 0:
            out_latent = hidden_states[:, :S_v]
            out_latent = attn.to_out[0](out_latent)
            out_latent = attn.to_out[1](out_latent)

        if S_a > 0:
            out_action_d = hidden_states[:, S_v:S_v + S_a]
            out_action = attn.action_to_out[0](out_action_d)  # d → ad
            out_action = attn.action_to_out[1](out_action)

        return out_latent, out_action


class RepWAMAttention(torch.nn.Module, AttentionModuleMixin):
    _default_processor_cls = RepWAMAttnProcessor
    _available_processors = [RepWAMAttnProcessor]

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        eps: float = 1e-5,
        dropout: float = 0.0,
        added_kv_proj_dim: Optional[int] = None,
        cross_attention_dim_head: Optional[int] = None,
        processor=None,
        is_cross_attention=None,
        moe=False,
        action_inner_dim=-1,
        video_only=False,
        text_seq_len: int = 512,
    ):
        super().__init__()

        # Diffusers 0.36 AttentionModuleMixin initializes this field; keep the
        # same behavior explicitly for node-side validation on Diffusers 0.34.
        self.fused_projections = False

        self.inner_dim = dim_head * heads
        self.dim = dim
        self.heads = heads
        self.added_kv_proj_dim = added_kv_proj_dim
        self.cross_attention_dim_head = cross_attention_dim_head
        self.kv_inner_dim = self.inner_dim if cross_attention_dim_head is None else cross_attention_dim_head * heads
        ad = action_inner_dim if action_inner_dim > 0 else dim
        self.action_inner_dim = ad
        self.video_only = video_only
        self.text_seq_len = text_seq_len

        self.to_q = torch.nn.Linear(dim, self.inner_dim, bias=True)
        self.to_k = torch.nn.Linear(dim, self.kv_inner_dim, bias=True)
        self.to_v = torch.nn.Linear(dim, self.kv_inner_dim, bias=True)
        self.to_out = torch.nn.ModuleList(
            [
                torch.nn.Linear(self.inner_dim, dim, bias=True),
                torch.nn.Dropout(dropout),
            ]
        )
        self.norm_q = torch.nn.RMSNorm(dim_head * heads, eps=eps, elementwise_affine=True)
        self.norm_k = torch.nn.RMSNorm(dim_head * heads, eps=eps, elementwise_affine=True)

        self.moe = moe
        if not video_only:
            if self.moe:
                # Lift: action_to_q maps ad → inner_dim (d-dim Q/K/V space)
                self.action_to_q = torch.nn.Linear(ad, self.inner_dim, bias=True)
                # Project back: action_to_out maps inner_dim → ad
                self.action_to_out = torch.nn.ModuleList([
                    torch.nn.Linear(self.inner_dim, ad, bias=True),
                    torch.nn.Dropout(dropout),
                ])
                # Norms operate in d-dim (after lift)
                self.action_norm_q = deepcopy(self.norm_q)
                if cross_attention_dim_head is not None:
                    # Cross-attention: K/V shared with video (text→d projection)
                    self.action_to_k = self.to_k
                    self.action_to_v = self.to_v
                    self.action_norm_k = self.norm_k
                else:
                    # Self-attention: action needs independent K/V (lift ad → d)
                    self.action_to_k = torch.nn.Linear(ad, self.kv_inner_dim, bias=True)
                    self.action_to_v = torch.nn.Linear(ad, self.kv_inner_dim, bias=True)
                    self.action_norm_k = deepcopy(self.norm_k)
            else:
                self.action_to_q = self.to_q
                self.action_to_k = self.to_k
                self.action_to_v = self.to_v
                self.action_to_out = self.to_out
                self.action_norm_q = self.norm_q
                self.action_norm_k = self.norm_k

        self.add_k_proj = self.add_v_proj = None
        if added_kv_proj_dim is not None:
            self.add_k_proj = torch.nn.Linear(added_kv_proj_dim, self.inner_dim, bias=True)
            self.add_v_proj = torch.nn.Linear(added_kv_proj_dim, self.inner_dim, bias=True)
            self.norm_added_k = torch.nn.RMSNorm(dim_head * heads, eps=eps)

        self.is_cross_attention = cross_attention_dim_head is not None

        self.set_processor(processor)

    def fuse_projections(self):
        if getattr(self, "fused_projections", False):
            return

        if self.cross_attention_dim_head is None:
            concatenated_weights = torch.cat([self.to_q.weight.data, self.to_k.weight.data, self.to_v.weight.data])
            concatenated_bias = torch.cat([self.to_q.bias.data, self.to_k.bias.data, self.to_v.bias.data])
            out_features, in_features = concatenated_weights.shape
            with torch.device("meta"):
                self.to_qkv = nn.Linear(in_features, out_features, bias=True)
            self.to_qkv.load_state_dict(
                {"weight": concatenated_weights, "bias": concatenated_bias}, strict=True, assign=True
            )
            if self.moe:
                self.action_to_qkv = deepcopy(self.to_qkv)
                # self.text_to_qkv = deepcopy(self.to_qkv)
        else:
            concatenated_weights = torch.cat([self.to_k.weight.data, self.to_v.weight.data])
            concatenated_bias = torch.cat([self.to_k.bias.data, self.to_v.bias.data])
            out_features, in_features = concatenated_weights.shape
            with torch.device("meta"):
                self.to_kv = nn.Linear(in_features, out_features, bias=True)
            self.to_kv.load_state_dict(
                {"weight": concatenated_weights, "bias": concatenated_bias}, strict=True, assign=True
            )
            # self.action_to_kv = deepcopy(self.to_kv)
            # self.text_to_kv = deepcopy(self.to_kv)

        if self.added_kv_proj_dim is not None:
            concatenated_weights = torch.cat([self.add_k_proj.weight.data, self.add_v_proj.weight.data])
            concatenated_bias = torch.cat([self.add_k_proj.bias.data, self.add_v_proj.bias.data])
            out_features, in_features = concatenated_weights.shape
            with torch.device("meta"):
                self.to_added_kv = nn.Linear(in_features, out_features, bias=True)
            self.to_added_kv.load_state_dict(
                {"weight": concatenated_weights, "bias": concatenated_bias}, strict=True, assign=True
            )

        self.fused_projections = True

    @torch.no_grad()
    def unfuse_projections(self):
        if not getattr(self, "fused_projections", False):
            return

        if hasattr(self, "to_qkv"):
            delattr(self, "to_qkv")
        if hasattr(self, "to_kv"):
            delattr(self, "to_kv")
        if hasattr(self, "to_added_kv"):
            delattr(self, "to_added_kv")

        self.fused_projections = False

    def init_weights(self):
        """Initialize weights for the attention module."""
        initialized_linears = set()

        def _init_linear(linear: nn.Linear):
            if id(linear) in initialized_linears:
                return
            nn.init.normal_(linear.weight, std=0.02)
            if linear.bias is not None:
                nn.init.constant_(linear.bias, 0.0)
            initialized_linears.add(id(linear))

        # Initialize projection layers
        _init_linear(self.to_q)
        _init_linear(self.to_k)
        _init_linear(self.to_v)

        # Initialize output projection
        _init_linear(self.to_out[0])

        # Initialize action projections
        if not self.video_only:
            for proj in [self.action_to_q, self.action_to_k, self.action_to_v]:
                if isinstance(proj, nn.Linear):
                    _init_linear(proj)

            out_proj = self.action_to_out[0]
            if isinstance(out_proj, nn.Linear):
                _init_linear(out_proj)

        # Initialize added projection layers if they exist
        if self.add_k_proj is not None:
            _init_linear(self.add_k_proj)

        if self.add_v_proj is not None:
            _init_linear(self.add_v_proj)

        # Initialize fused projections if they exist
        if hasattr(self, 'to_qkv'):
            _init_linear(self.to_qkv)

        if hasattr(self, 'to_kv'):
            _init_linear(self.to_kv)

        if hasattr(self, 'to_added_kv'):
            _init_linear(self.to_added_kv)

        # Initialize RMSNorm weights to 1.0 (standard for QK normalization)
        self.norm_q.reset_parameters()
        self.norm_k.reset_parameters()
        if self.add_k_proj is not None:
            self.norm_added_k.reset_parameters()

    def forward(
        self,
        hs_latent: Optional[torch.Tensor],
        hs_action: Optional[torch.Tensor],
        hs_pad: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        update_cache = 0,
        cache_name='pos',
        block_mask=None,
        **kwargs,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        return self.processor(self, hs_latent, hs_action, hs_pad, encoder_hidden_states, attention_mask, rotary_emb, update_cache, cache_name,
            block_mask=block_mask)


# -----------------------------------------------------------------------------
# RepWAM embeddings
# -----------------------------------------------------------------------------

class RepWAMImageEmbedding(torch.nn.Module):
    def __init__(self, in_features: int, out_features: int, pos_embed_seq_len=None):
        super().__init__()

        self.norm1 = FP32LayerNorm(in_features)
        self.ff = FeedForward(in_features, out_features, mult=1, activation_fn="gelu")
        self.norm2 = FP32LayerNorm(out_features)
        if pos_embed_seq_len is not None:
            self.pos_embed = nn.Parameter(torch.zeros(1, pos_embed_seq_len, in_features))
        else:
            self.pos_embed = None

    def init_weights(self):
        """Initialize weights for the image embedding module."""
        # Initialize feed-forward network
        # Recursively initialize all linear layers in the FeedForward module
        for module in self.ff.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

        # Initialize positional embeddings if they exist
        if self.pos_embed is not None:
            nn.init.normal_(self.pos_embed, std=0.02)

        # Initialize normalization layers (FP32LayerNorm always has weight and bias)
        nn.init.constant_(self.norm1.weight, 1.0)
        nn.init.constant_(self.norm1.bias, 0.0)
        nn.init.constant_(self.norm2.weight, 1.0)
        nn.init.constant_(self.norm2.bias, 0.0)

    def forward(self, encoder_hidden_states_image: torch.Tensor) -> torch.Tensor:
        if self.pos_embed is not None:
            batch_size, seq_len, embed_dim = encoder_hidden_states_image.shape
            encoder_hidden_states_image = encoder_hidden_states_image.view(-1, 2 * seq_len, embed_dim)
            encoder_hidden_states_image = encoder_hidden_states_image + self.pos_embed

        hidden_states = self.norm1(encoder_hidden_states_image)
        hidden_states = self.ff(hidden_states)
        hidden_states = self.norm2(hidden_states)
        return hidden_states


class RepWAMTimeTextImageEmbedding(nn.Module):
    def __init__(
        self,
        dim: int,
        time_freq_dim: int,
        time_proj_dim: int,
        text_embed_dim: int,
        image_embed_dim: Optional[int] = None,
        pos_embed_seq_len: Optional[int] = None,
    ):
        super().__init__()

        self.timesteps_proj = Timesteps(num_channels=time_freq_dim, flip_sin_to_cos=True, downscale_freq_shift=0)
        self.time_embedder = TimestepEmbedding(in_channels=time_freq_dim, time_embed_dim=dim)
        self.act_fn = nn.SiLU()
        self.time_proj = nn.Linear(dim, time_proj_dim)
        self.text_embedder = PixArtAlphaTextProjection(text_embed_dim, dim, act_fn="gelu_tanh")

        self.image_embedder = None
        if image_embed_dim is not None:
            self.image_embedder = RepWAMImageEmbedding(image_embed_dim, dim, pos_embed_seq_len=pos_embed_seq_len)

    def init_weights(self):
        """Initialize weights for the time/text/image embedding module."""
        # Initialize time embedding layers
        nn.init.normal_(self.time_embedder.linear_1.weight, std=0.02)
        if self.time_embedder.linear_1.bias is not None:
            nn.init.constant_(self.time_embedder.linear_1.bias, 0.0)
        nn.init.normal_(self.time_embedder.linear_2.weight, std=0.02)
        if self.time_embedder.linear_2.bias is not None:
            nn.init.constant_(self.time_embedder.linear_2.bias, 0.0)
        if self.time_embedder.cond_proj is not None:
            nn.init.normal_(self.time_embedder.cond_proj.weight, std=0.02)
            if self.time_embedder.cond_proj.bias is not None:
                nn.init.constant_(self.time_embedder.cond_proj.bias, 0.0)

        # Initialize time projection
        nn.init.normal_(self.time_proj.weight, std=0.02)
        if self.time_proj.bias is not None:
            nn.init.constant_(self.time_proj.bias, 0.0)

        # Initialize text embedder
        # This typically contains a linear layer for projection
        for module in self.text_embedder.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

        # Initialize image embedder if it exists
        if self.image_embedder is not None:
            self.image_embedder.init_weights()

    def forward(
        self,
        timestep: torch.Tensor,
        dtype=None,
    ):
        timestep = self.timesteps_proj(timestep)

        time_embedder_dtype = next(iter(self.time_embedder.parameters())).dtype
        if timestep.dtype != time_embedder_dtype and time_embedder_dtype != torch.int8:
            timestep = timestep.to(time_embedder_dtype)
        temb = self.time_embedder(timestep).to(dtype=dtype)
        timestep_proj = self.time_proj(self.act_fn(temb))

        return temb, timestep_proj


class RepWAMRotaryPosEmbed(nn.Module):
    def __init__(
        self,
        attention_head_dim: int,
        patch_size: Tuple[int, int, int],
        max_seq_len: int,
        theta: float = 10000.0,
    ):
        super().__init__()

        self.attention_head_dim = attention_head_dim
        self.patch_size = patch_size
        self.max_seq_len = max_seq_len
        self.theta = theta

        self.f_dim = self.attention_head_dim - 2 * (self.attention_head_dim // 3)
        self.h_dim = self.attention_head_dim // 3
        self.w_dim = self.attention_head_dim // 3

        # Precompute and register buffers
        f_freqs_base, h_freqs_base, w_freqs_base = self._precompute_freqs_base()
        self.register_buffer("f_freqs_base", f_freqs_base, persistent=False)
        self.register_buffer("h_freqs_base", h_freqs_base, persistent=False)
        self.register_buffer("w_freqs_base", w_freqs_base, persistent=False)

    def _precompute_freqs_base(self):
        # freqs_base = 1.0 / (theta ** (2k / dim))
        f_freqs_base = 1.0 / (self.theta ** (torch.arange(0, self.f_dim, 2)[:(self.f_dim//2)].double() / self.f_dim))
        h_freqs_base = 1.0 / (self.theta ** (torch.arange(0, self.h_dim, 2)[:(self.h_dim//2)].double() / self.h_dim))
        w_freqs_base = 1.0 / (self.theta ** (torch.arange(0, self.w_dim, 2)[:(self.w_dim//2)].double() / self.w_dim))
        return f_freqs_base, h_freqs_base, w_freqs_base

    def init_weights(self):
        """Recompute and update the rotary positional embedding frequencies if needed."""
        # Recompute frequencies and update the buffers
        f_freqs_base, h_freqs_base, w_freqs_base = self._precompute_freqs_base()
        self.f_freqs_base.copy_(f_freqs_base)
        self.h_freqs_base.copy_(h_freqs_base)
        self.w_freqs_base.copy_(w_freqs_base)

    def forward(self, grid_ids: torch.Tensor = None) -> torch.Tensor:
        with torch.no_grad():
            f_freqs = torch.outer(grid_ids[0], self.f_freqs_base)
            h_freqs = torch.outer(grid_ids[1], self.h_freqs_base)
            w_freqs = torch.outer(grid_ids[2], self.w_freqs_base)

            freqs = torch.cat([f_freqs, h_freqs, w_freqs], dim=-1).float()

            freqs_cis = torch.polar(torch.ones_like(freqs), freqs)

        return freqs_cis

    # def forward(self, grid_ids: torch.Tensor = None) -> torch.Tensor:

    #     split_sizes = [
    #         self.attention_head_dim // 4,
    #         self.attention_head_dim // 4,
    #         self.attention_head_dim // 4,
    #         self.attention_head_dim - 3 * (self.attention_head_dim // 4),
    #     ]

    #     freqs_cos = self.freqs_cos.split(split_sizes, dim=1)
    #     freqs_sin = self.freqs_sin.split(split_sizes, dim=1)

    #     cos_feat_lst = []
    #     sin_feat_lst = []
    #     for grid_ids_i, freqs_cos_i, freqs_sin_i in zip(grid_ids, freqs_cos, freqs_sin):
    #         cos_feat_lst.append(freqs_cos_i[grid_ids_i])
    #         sin_feat_lst.append(freqs_sin_i[grid_ids_i])
    #     freqs_cos = torch.cat(cos_feat_lst, dim=-1)
    #     freqs_sin = torch.cat(sin_feat_lst, dim=-1)

    #     return freqs_cos.unsqueeze(0).unsqueeze(2), freqs_sin.unsqueeze(0).unsqueeze(2)



# -----------------------------------------------------------------------------
# RepWAM transformer blocks
# -----------------------------------------------------------------------------

@maybe_allow_in_graph
class RepWAMTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        action_ffn_dim: int,
        num_heads: int,
        qk_norm: str = "rms_norm_across_heads",
        cross_attn_norm: bool = False,
        eps: float = 1e-6,
        added_kv_proj_dim: Optional[int] = None,
        # note support attn_mode
        attn_mode: str = "flashattn",
        attn_moe: bool = False,
        fully_share: bool = False,
        action_inner_dim: int = -1,
        video_only: bool = False,
        xsa: bool = False,
        xsa_va_separate: bool = False,
        text_seq_len: int = 512,
    ):
        super().__init__()
        self.attn_mode = attn_mode
        self.fully_share = fully_share
        self.video_only = video_only
        self.dim = dim
        ad = action_inner_dim if action_inner_dim > 0 else dim
        self.action_inner_dim = ad
        self.xsa = xsa
        self.xsa_va_separate = xsa_va_separate
        self.text_seq_len = text_seq_len

        # 1. Self-attention
        self.norm1 = FP32LayerNorm(dim, eps, elementwise_affine=False)
        if not video_only:
            if self.fully_share:
                self.action_norm1 = self.norm1
            else:
                self.action_norm1 = FP32LayerNorm(ad, eps, elementwise_affine=False)

        self.attn1 = RepWAMAttention(
            dim=dim,
            heads=num_heads,
            dim_head=dim // num_heads,
            eps=eps,
            cross_attention_dim_head=None,
            processor=RepWAMAttnProcessor(attn_mode=attn_mode, attn_type="self-attention"),
            moe=attn_moe,
            action_inner_dim=ad,
            video_only=video_only,
            text_seq_len=text_seq_len,
        )

        # 2. Cross-attention
        self.attn2 = RepWAMAttention(
            dim=dim,
            heads=num_heads,
            dim_head=dim // num_heads,
            eps=eps,
            added_kv_proj_dim=added_kv_proj_dim,
            cross_attention_dim_head=dim // num_heads,
            processor=RepWAMAttnProcessor(attn_mode=attn_mode, attn_type="cross-attention", text_seq_len=text_seq_len),
            moe=attn_moe,
            action_inner_dim=ad,
            video_only=video_only,
        )
        self.norm2 = FP32LayerNorm(dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()
        if not video_only:
            if self.fully_share:
                self.action_norm2 = self.norm2
            else:
                self.action_norm2 = FP32LayerNorm(ad, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()

        # 3. Feed-forward
        self.ffn = FeedForward(dim, inner_dim=ffn_dim, activation_fn="gelu-approximate")
        if not video_only:
            if self.fully_share:
                self.action_ffn = self.ffn
            else:
                self.action_ffn = FeedForward(ad, inner_dim=action_ffn_dim, activation_fn="gelu-approximate")

        self.norm3 = FP32LayerNorm(dim, eps, elementwise_affine=False)
        if not video_only:
            if self.fully_share:
                self.action_norm3 = self.text_norm3 = self.norm3
            else:
                self.action_norm3 = FP32LayerNorm(ad, eps, elementwise_affine=False)

        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        if not video_only:
            if self.fully_share:
                self.scale_shift_table_action = self.scale_shift_table
            else:
                self.scale_shift_table_action = nn.Parameter(torch.randn(1, 6, ad) / ad**0.5)

    def init_weights(self):
        """Initialize weights for all submodules in the transformer block."""
        initialized_linears = set()

        def _init_linear(linear: nn.Linear):
            if id(linear) in initialized_linears:
                return
            nn.init.normal_(linear.weight, std=0.02)
            if linear.bias is not None:
                nn.init.constant_(linear.bias, 0.0)
            initialized_linears.add(id(linear))

        # Initialize attention modules
        self.attn1.init_weights()
        self.attn2.init_weights()

        # Initialize feed-forward network
        for module in self.ffn.modules():
            if isinstance(module, nn.Linear):
                _init_linear(module)

        if not self.video_only:
            for module in self.action_ffn.modules():
                if isinstance(module, nn.Linear):
                    _init_linear(module)

        # Initialize scale_shift_table
        nn.init.normal_(self.scale_shift_table, std=0.02)
        if not self.video_only and not self.fully_share:
            nn.init.normal_(self.scale_shift_table_action, std=0.02)

        # Initialize normalization layers
        self.norm1.reset_parameters()
        if not isinstance(self.norm2, nn.Identity):
            self.norm2.reset_parameters()
        self.norm3.reset_parameters()

        if not self.video_only:
            if self.action_norm1 is not self.norm1:
                self.action_norm1.reset_parameters()
            if self.action_norm2 is not self.norm2 and not isinstance(self.action_norm2, nn.Identity):
                self.action_norm2.reset_parameters()
            if self.action_norm3 is not self.norm3:
                self.action_norm3.reset_parameters()

    def forward(
        self,
        hs_latent: torch.Tensor,
        hs_action: torch.Tensor,
        hs_pad: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb_latent: torch.Tensor,
        temb_action: torch.Tensor,
        rotary_emb: torch.Tensor,
        update_cache=0,
        cache_name='pos',
        forward_mode='none',
        self_mask=None,
        cross_mask=None,
        xsa_mask=None,
        xsa_video_mask=None,
        xsa_action_mask=None,
    ):
        if forward_mode == 'forward_latent_only':
            return self.forward_latent_only(hs_latent, hs_pad, encoder_hidden_states, temb_latent, rotary_emb, update_cache=update_cache, cache_name=cache_name,
                self_mask=self_mask, cross_mask=cross_mask), None
        elif forward_mode == 'forward_action_only':
            return None, self.forward_action_only(hs_action, hs_pad, encoder_hidden_states, temb_action, rotary_emb, update_cache=update_cache, cache_name=cache_name,
                self_mask=self_mask, cross_mask=cross_mask)

        # Scale-shift at native dims (d for latent, ad for action)
        temb_scale_shift_table_latent = self.scale_shift_table + temb_latent.float()
        shift_msa_latent, scale_msa_latent, gate_msa_latent, c_shift_msa_latent, c_scale_msa_latent, c_gate_msa_latent = \
            rearrange(temb_scale_shift_table_latent, 'l n c -> n l c').chunk(6, dim=0)
        if self.fully_share:
            # When fully_share=True, action branch shares scale_shift_table with video
            # but must add its own temb_action (different sequence length).
            temb_scale_shift_table_action = self.scale_shift_table + temb_action.float()
        else:
            temb_scale_shift_table_action = self.scale_shift_table_action + temb_action.float()
        shift_msa_action, scale_msa_action, gate_msa_action, c_shift_msa_action, c_scale_msa_action, c_gate_msa_action = \
            rearrange(temb_scale_shift_table_action, 'l n c -> n l c').chunk(6, dim=0)

        # 1. Self-attention
        norm_latent = (self.norm1(hs_latent.float()) * (1 + scale_msa_latent) + shift_msa_latent).type_as(hs_latent)
        norm_action = (self.action_norm1(hs_action.float()) * (1 + scale_msa_action) + shift_msa_action).type_as(hs_action)
        attn_out_latent, attn_out_action = self.attn1(norm_latent, norm_action, hs_pad, None, None, rotary_emb, update_cache=update_cache, cache_name=cache_name,
            block_mask=self_mask)
        hs_latent = (hs_latent.float() + attn_out_latent * gate_msa_latent).type_as(hs_latent)
        hs_action = (hs_action.float() + attn_out_action * gate_msa_action).type_as(hs_action)

        # 2. Cross-attention
        norm_latent = self.norm2(hs_latent.float()).type_as(hs_latent)
        norm_action = self.action_norm2(hs_action.float()).type_as(hs_action)
        attn_out_latent, attn_out_action = self.attn2(norm_latent, norm_action, hs_pad, encoder_hidden_states, None, None, update_cache=update_cache, cache_name=cache_name, block_mask=cross_mask)
        hs_latent = hs_latent + attn_out_latent
        hs_action = hs_action + attn_out_action

        # 3. Feed-forward (each at native dim)
        norm_latent = (self.norm3(hs_latent.float()) * (1 + c_scale_msa_latent) + c_shift_msa_latent).type_as(hs_latent)
        norm_action = (self.action_norm3(hs_action.float()) * (1 + c_scale_msa_action) + c_shift_msa_action).type_as(hs_action)
        ff_output_latent = self.ffn(norm_latent)
        ff_output_action = self.action_ffn(norm_action)
        hs_latent = (hs_latent.float() + ff_output_latent.float() * c_gate_msa_latent).type_as(hs_latent)
        hs_action = (hs_action.float() + ff_output_action.float() * c_gate_msa_action).type_as(hs_action)

        return hs_latent, hs_action

    def forward_action_only(
        self,
        hs_action: torch.Tensor,
        hs_pad: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb_action: torch.Tensor,
        rotary_emb: torch.Tensor,
        update_cache=0,
        cache_name='pos',
        self_mask=None,
        cross_mask=None,
    ) -> torch.Tensor:
        """Forward pass for action-only inference."""
        if self.fully_share:
            # When fully_share=True, action branch uses video's scale_shift_table
            # temb_action should already match video's dimension in this case
            temb_scale_shift_table_action = self.scale_shift_table + temb_action.float()
        else:
            temb_scale_shift_table_action = self.scale_shift_table_action + temb_action.float()
        shift_msa_action, scale_msa_action, gate_msa_action, c_shift_msa_action, c_scale_msa_action, c_gate_msa_action = \
            rearrange(temb_scale_shift_table_action, 'l n c -> n l c').chunk(6, dim=0)

        # 1. Self-attention
        norm_action = (self.action_norm1(hs_action.float()) * (1 + scale_msa_action) + shift_msa_action).type_as(hs_action)
        _, attn_out_action = self.attn1(None, norm_action, hs_pad, None, None, rotary_emb, update_cache=update_cache, cache_name=cache_name,
            block_mask=self_mask)
        hs_action = (hs_action.float() + attn_out_action * gate_msa_action).type_as(hs_action)

        # 2. Cross-attention
        norm_action = self.action_norm2(hs_action.float()).type_as(hs_action)
        _, attn_out_action = self.attn2(None, norm_action, hs_pad, encoder_hidden_states, None, None, update_cache=update_cache, cache_name=cache_name, block_mask=cross_mask)
        hs_action = hs_action + attn_out_action

        # 3. Feed-forward
        norm_action = (self.action_norm3(hs_action.float()) * (1 + c_scale_msa_action) + c_shift_msa_action).type_as(hs_action)
        ff_output_action = self.action_ffn(norm_action)
        hs_action = (hs_action.float() + ff_output_action.float() * c_gate_msa_action).type_as(hs_action)

        return hs_action

    def forward_latent_only(
        self,
        hs_latent: torch.Tensor,
        hs_pad: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb_latent: torch.Tensor,
        rotary_emb: torch.Tensor,
        update_cache=0,
        cache_name='pos',
        self_mask=None,
        cross_mask=None,
    ) -> torch.Tensor:
        """Forward pass for latent-only inference."""
        temb_scale_shift_table_latent = self.scale_shift_table + temb_latent.float()
        shift_msa_latent, scale_msa_latent, gate_msa_latent, c_shift_msa_latent, c_scale_msa_latent, c_gate_msa_latent = \
            rearrange(temb_scale_shift_table_latent, 'l n c -> n l c').chunk(6, dim=0)

        # 1. Self-attention
        norm_latent = (self.norm1(hs_latent.float()) * (1 + scale_msa_latent) + shift_msa_latent).type_as(hs_latent)
        attn_out_latent, _ = self.attn1(norm_latent, None, hs_pad, None, None, rotary_emb, update_cache=update_cache, cache_name=cache_name,
            block_mask=self_mask)
        hs_latent = (hs_latent.float() + attn_out_latent * gate_msa_latent).type_as(hs_latent)

        # 2. Cross-attention
        norm_latent = self.norm2(hs_latent.float()).type_as(hs_latent)
        attn_out_latent, _ = self.attn2(norm_latent, None, hs_pad, encoder_hidden_states, None, None, update_cache=update_cache, cache_name=cache_name, block_mask=cross_mask)
        hs_latent = hs_latent + attn_out_latent

        # 3. Feed-forward
        norm_latent = (self.norm3(hs_latent.float()) * (1 + c_scale_msa_latent) + c_shift_msa_latent).type_as(hs_latent)
        ff_output_latent = self.ffn(norm_latent)
        hs_latent = (hs_latent.float() + ff_output_latent.float() * c_gate_msa_latent).type_as(hs_latent)

        return hs_latent

class RepWAMVACETransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        ffn_dim: int,
        num_heads: int,
        qk_norm: str = "rms_norm_across_heads",
        cross_attn_norm: bool = False,
        eps: float = 1e-6,
        added_kv_proj_dim: Optional[int] = None,
        apply_input_projection: bool = False,
        apply_output_projection: bool = False,
        # note support attn_mode
        attn_mode: str = "flashattn",
        text_seq_len: int = 512,
    ):
        super().__init__()

        # 1. Input projection
        self.proj_in = None
        if apply_input_projection:
            self.proj_in = nn.Linear(dim, dim)

        # 2. Self-attention
        self.norm1 = FP32LayerNorm(dim, eps, elementwise_affine=False)
        self.attn1 = RepWAMAttention(
            dim=dim,
            heads=num_heads,
            dim_head=dim // num_heads,
            eps=eps,
            processor=RepWAMAttnProcessor(attn_mode=attn_mode, attn_type="self-attention"),
            text_seq_len=text_seq_len,
        )

        # 3. Cross-attention
        self.attn2 = RepWAMAttention(
            dim=dim,
            heads=num_heads,
            dim_head=dim // num_heads,
            eps=eps,
            added_kv_proj_dim=added_kv_proj_dim,
            processor=RepWAMAttnProcessor(attn_mode=attn_mode, attn_type="cross-attention", text_seq_len=text_seq_len),
        )
        self.norm2 = FP32LayerNorm(dim, eps, elementwise_affine=True) if cross_attn_norm else nn.Identity()

        # 4. Feed-forward
        self.ffn = FeedForward(dim, inner_dim=ffn_dim, activation_fn="gelu-approximate")
        self.norm3 = FP32LayerNorm(dim, eps, elementwise_affine=False)

        # 5. Output projection
        self.proj_out = None
        if apply_output_projection:
            self.proj_out = nn.Linear(dim, dim)

        self.scale_shift_table = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def init_weights(self):
        """Initialize weights for all submodules in the transformer block."""
        # Initialize attention modules
        self.attn1.init_weights()
        self.attn2.init_weights()

        # Initialize feed-forward network
        # Recursively initialize all linear layers in the FeedForward module
        for module in self.ffn.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0.0)

        # Initialize scale_shift_table
        nn.init.normal_(self.scale_shift_table, std=0.02)

        # Initialize proj_in/proj_out layers
        if self.proj_in is not None:
            nn.init.normal_(self.proj_in.weight, std=0.02)
            if self.proj_in.bias is not None:
                nn.init.constant_(self.proj_in.bias, 0.0)
        nn.init.normal_(self.proj_out.weight, std=0.02)
        if self.proj_out.bias is not None:
            nn.init.constant_(self.proj_out.bias, 0.0)

        # Initialize normalization layers
        self.norm1.reset_parameters()
        if not isinstance(self.norm2, nn.Identity):
            self.norm2.reset_parameters()
        self.norm3.reset_parameters()

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        control_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb: torch.Tensor,
    ) -> torch.Tensor:
        if self.proj_in is not None:
            control_hidden_states = self.proj_in(control_hidden_states)
            control_hidden_states = control_hidden_states + hidden_states

        if (
            self.attn_mode == "flashattn_varlen"
            or self.attn_mode == "sageattn_varlen"
        ):
            temb_scale_shift_table = self.scale_shift_table + temb.float()
            shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = rearrange(temb_scale_shift_table, 'l n c -> n l c').chunk(6, dim=0)
        elif (
            self.attn_mode == "flashattn"
            or self.attn_mode == "sageattn"
        ):
            if temb.ndim == 4:
                # temb: batch_size, seq_len, 6, inner_dim (wan2.2 ti2v)
                shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                    self.scale_shift_table.unsqueeze(0) + temb.float()
                ).chunk(6, dim=2)
                # batch_size, seq_len, 1, inner_dim
                shift_msa = shift_msa.squeeze(2)
                scale_msa = scale_msa.squeeze(2)
                gate_msa = gate_msa.squeeze(2)
                c_shift_msa = c_shift_msa.squeeze(2)
                c_scale_msa = c_scale_msa.squeeze(2)
                c_gate_msa = c_gate_msa.squeeze(2)
            else:
                # temb: batch_size, 6, inner_dim (wan2.1/wan2.2 14B)
                shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
                    self.scale_shift_table + temb.float()
                ).chunk(6, dim=1)


        # 1. Self-attention
        norm_hidden_states = (self.norm1(control_hidden_states.float()) * (1 + scale_msa) + shift_msa).type_as(
            control_hidden_states
        )
        attn_output = self.attn1(norm_hidden_states, None, None, rotary_emb)
        control_hidden_states = (control_hidden_states.float() + attn_output * gate_msa).type_as(control_hidden_states)

        # 2. Cross-attention
        norm_hidden_states = self.norm2(control_hidden_states.float()).type_as(control_hidden_states)
        attn_output = self.attn2(norm_hidden_states, encoder_hidden_states, None, None)
        control_hidden_states = control_hidden_states + attn_output

        # 3. Feed-forward
        norm_hidden_states = (self.norm3(control_hidden_states.float()) * (1 + c_scale_msa) + c_shift_msa).type_as(
            control_hidden_states
        )
        ff_output = self.ffn(norm_hidden_states)
        control_hidden_states = (control_hidden_states.float() + ff_output.float() * c_gate_msa).type_as(
            control_hidden_states
        )

        conditioning_states = None
        if self.proj_out is not None:
            conditioning_states = self.proj_out(control_hidden_states)

        return conditioning_states, control_hidden_states

# -----------------------------------------------------------------------------
# RepWAM transformer
# -----------------------------------------------------------------------------

def repeat_tensors(tensor, block_len, repeat_num, dim=0):
    block_indices = torch.repeat_interleave(torch.arange(len(block_len)), torch.tensor(block_len))
    repeat_num = torch.tensor(repeat_num).to(tensor.device)[block_indices]

    return torch.repeat_interleave(tensor, repeat_num, dim=dim)


def _assert_attn_cache_len(model, cache_name, update_cache, full_type_ids, current_type_ids, where):
    """Issues.md #1+#6+#13: pre-flex-attn KV-cache vs metadata invariant.

    Catches the silent corruption that surfaces as
        "block_mask was created for (1,1,K,K) but got q_len=K and kv_len=K'"
    deep inside flex_attention. Checked against the first attention block's
    cache for `cache_name` — all blocks share the same length, so one check
    is sufficient.

    Padding ALWAYS adds 128 tokens (`padded_length = 128 - total_length % 128`,
    asserted > 0 above), so the cached chunk length includes padding. For
    `update_cache=3` the cache is trim-then-replaced with the same per-call
    chunk length, so cache length stays constant across the call. For
    `update_cache in (0, 1)` the cache is read-then-(optionally)appended;
    the assembled attention key is `cache_len + current_padded_len`.

    After-cat invariant:
        update_cache == 3 : cache_len == len(full_type_ids)
        update_cache != 3 : cache_len == len(full_type_ids) - len(current_type_ids)
    """
    blocks = getattr(model, "blocks", None)
    if not blocks:
        return
    block0 = blocks[0]
    proc = getattr(getattr(block0, "attn1", None), "processor", None)
    caches = getattr(proc, "attn_caches", None) if proc is not None else None
    if not caches:
        return
    cache = caches.get(cache_name)
    if cache is None or cache.get('k') is None:
        return
    cache_len = cache['k'].shape[1]
    cur_len = current_type_ids.shape[0]
    full_len = full_type_ids.shape[0]
    if update_cache == 3:
        expected = full_len
    else:
        expected = full_len - cur_len
    if cache_len != expected:
        raise ValueError(
            f"[{where}] KV-cache/metadata mismatch (issues.md #1/#6): "
            f"cache['{cache_name}'].k has {cache_len} tokens but "
            f"full_type_ids={full_len}, current_padded={cur_len}, "
            f"update_cache={update_cache} → expected cache_len={expected}. "
            f"This will crash flex_attn with a block_mask shape error. "
            f"Likely caused by inconsistent CFG doubling, missing "
            f"compute_kv_cache, or stale self.full_*_last (issues.md #2/#3/#7)."
        )


def _assert_flash_attn_cache_len(model, cache_name, update_cache,
                                 full_type_ids, current_type_ids, where):
    """Flash variant of `_assert_attn_cache_len` — varlen, no padding.

    Flash paths concat history+current without the 128-token pad, so the
    expected lengths are raw counts. Same invariant otherwise:
        update_cache == 3 : cache_len == len(full_type_ids)
        update_cache != 3 : cache_len == len(full_type_ids) - len(current_type_ids)
    """
    blocks = getattr(model, "blocks", None)
    if not blocks:
        return
    expected_full = int(full_type_ids.numel())
    current_len = int(current_type_ids.numel())
    expected_before = expected_full if update_cache == 3 else expected_full - current_len
    for block_i, block in enumerate(blocks):
        proc = getattr(getattr(block, "attn1", None), "processor", None)
        caches = getattr(proc, "attn_caches", None) if proc is not None else None
        if not caches:
            return
        cache = caches.get(cache_name)
        actual = 0 if cache is None or cache.get("k") is None else int(cache["k"].shape[1])
        if actual != expected_before:
            raise ValueError(
                f"[{where}] flash KV mismatch: block={block_i}, "
                f"cache_len={actual}, expected={expected_before}, "
                f"full_len={expected_full}, update_cache={update_cache}."
            )

class RepWAMTransformer3DModel(ModelMixin, ConfigMixin, PeftAdapterMixin, FromOriginalModelMixin, CacheMixin, AttentionMixin):
    _supports_gradient_checkpointing = True
    _skip_layerwise_casting_patterns = ["patch_embedding",
                                        # "patch_embedding_mlp",
                                        "condition_embedder",
                                        'condition_embedder_text',
                                        'condition_embedder_action',
                                        "norm"]
    _no_split_modules = ["RepWAMTransformerBlock"]
    _keep_in_fp32_modules = ["time_embedder",
                             "scale_shift_table",
                             "scale_shift_table_action",
                             "norm1",
                             'action_norm1',
                             'text_norm1',
                             "norm2",
                             'action_norm2',
                             'text_norm2',
                             "norm3",
                             'action_norm3',
                             'text_norm3'
                             ]
    _keys_to_ignore_on_load_unexpected = ["norm_added_q"]
    _repeated_blocks = ["RepWAMTransformerBlock"]

    def __init__(
        self,
        model_args: RepWAMModelArgs,
    ) -> None:
        super().__init__()
        self.model_args = model_args

        inner_dim = self.model_args.num_attention_heads * self.model_args.attention_head_dim
        out_channels = self.model_args.out_channels or self.model_args.in_channels

        # 1. Patch & position embedding
        self.rope = RepWAMRotaryPosEmbed(self.model_args.attention_head_dim, self.model_args.patch_size, self.model_args.rope_max_seq_len)
        if self.model_args.patch_embedding_mode == "mlp":
            self.patch_embedding_mlp = nn.Linear(
                self.model_args.in_channels * self.model_args.patch_size[0] * self.model_args.patch_size[1] * self.model_args.patch_size[2],
                inner_dim
            )

        self.patch_embedding = nn.Conv3d(
            self.model_args.in_channels, inner_dim,
            kernel_size=self.model_args.patch_size, stride=self.model_args.patch_size
        )

        ad = self.model_args.action_inner_dim  # resolved to positive int in args.py
        self.action_inner_dim = ad

        if not self.model_args.video_only:
            if self.model_args.latent_action:
                # Mode 2: Latent action patch embedding (for spatial action latents)
                pa = self.model_args.action_patch_size  # (p1, p2, p3) typically (1, 2, 2)
                latent_action_dim = self.model_args.latent_action_dim
                # effective_action_dim accounts for multi-camera concat in merge mode
                if self.model_args.latent_action_merge == "concat":
                    effective_action_dim = latent_action_dim * self.model_args.num_cameras
                else:
                    effective_action_dim = latent_action_dim
                # Patch embed: (B, T*H'*W', effective_action_dim*p1*p2*p3) -> (B, T*H'*W', ad)
                self.action_patch_embed = nn.Linear(
                    effective_action_dim * pa[0] * pa[1] * pa[2],
                    ad,
                    bias=self.model_args.action_embedder_bias
                )
                # Output projection: (B, T*H'*W', ad) -> (B, T*H'*W', effective_action_dim*p1*p2*p3)
                self.action_patch_proj_out = nn.Linear(
                    ad,
                    effective_action_dim * pa[0] * pa[1] * pa[2]
                )
            else:
                # Mode 0/1: Robot action embedding
                self.action_embedder = nn.Linear(self.model_args.action_dim, ad, bias=self.model_args.action_embedder_bias)

        # 2. Condition embeddings
        # image_embedding_dim=1280 for I2V model
        self.condition_embedder = RepWAMTimeTextImageEmbedding(
            dim=inner_dim,
            time_freq_dim=self.model_args.freq_dim,
            time_proj_dim=inner_dim * 6,
            text_embed_dim=self.model_args.text_dim,
            image_embed_dim=self.model_args.image_dim,
            pos_embed_seq_len=self.model_args.pos_embed_seq_len,
        )
        if not self.model_args.video_only:
            if self.model_args.fully_share:
                # When fully_share=True, action branch uses video's condition_embedder
                self.condition_embedder_action = self.condition_embedder
            elif ad == inner_dim:
                self.condition_embedder_action = deepcopy(self.condition_embedder)
            else:
                self.condition_embedder_action = RepWAMTimeTextImageEmbedding(
                    dim=ad,
                    time_freq_dim=self.model_args.freq_dim,
                    time_proj_dim=ad * 6,
                    text_embed_dim=self.model_args.text_dim,
                    image_embed_dim=self.model_args.image_dim,
                    pos_embed_seq_len=self.model_args.pos_embed_seq_len,
                )

        # 3. Transformer blocks
        self.blocks = nn.ModuleList(
            [
                RepWAMTransformerBlock(
                    inner_dim,
                    self.model_args.ffn_dim,
                    self.model_args.action_ffn_dim,
                    self.model_args.num_attention_heads,
                    self.model_args.qk_norm,
                    self.model_args.cross_attn_norm,
                    self.model_args.eps,
                    self.model_args.added_kv_proj_dim,
                    attn_mode=self.model_args.attn_mode,
                    attn_moe=self.model_args.attn_moe,
                    fully_share=self.model_args.fully_share,
                    action_inner_dim=ad,
                    video_only=self.model_args.video_only,
                    xsa=self.model_args.xsa,
                    xsa_va_separate=self.model_args.xsa_va_separate,
                    text_seq_len=self.model_args.text_seq_len,
                )
                for _ in range(self.model_args.num_layers)
            ]
        )

        # 4. Output norm & projection
        self.norm_out = FP32LayerNorm(inner_dim, self.model_args.eps, elementwise_affine=False)

        if not self.model_args.video_only:
            if self.model_args.fully_share:
                self.action_norm_out = self.norm_out
            else:
                self.action_norm_out = FP32LayerNorm(ad, self.model_args.eps, elementwise_affine=False)

        # Separate output heads for video and action latent channels (Mode 1)
        # This avoids gradient conflict at the output projection layer.
        if self.model_args.concat_action_latent:
            video_out_channels = out_channels - self.model_args.latent_action_dim
            self.proj_out = nn.Linear(inner_dim, video_out_channels * math.prod(self.model_args.patch_size))
            self.action_latent_proj_out = nn.Linear(inner_dim, self.model_args.latent_action_dim * math.prod(self.model_args.patch_size))
        else:
            self.proj_out = nn.Linear(inner_dim, out_channels * math.prod(self.model_args.patch_size))

        if not self.model_args.video_only:
            if self.model_args.latent_action:
                # action_patch_proj_out already created above
                pass
            else:
                self.action_proj_out = nn.Linear(ad, self.model_args.action_dim)

        self.scale_shift_table = nn.Parameter(torch.randn(1, 2, inner_dim) / inner_dim**0.5)
        if not self.model_args.video_only:
            if self.model_args.fully_share:
                self.scale_shift_table_action = self.scale_shift_table
            else:
                self.scale_shift_table_action = nn.Parameter(torch.randn(1, 2, ad) / ad**0.5)

        self.gradient_checkpointing = False

        # RePA: projection head and align layer (initialized lazily via init_repa_proj_head)
        self.repa_proj_head = None
        self.repa_align_layer = -1

    def init_repa_proj_head(self, vision_dim: int, align_layer: int):
        """Initialize 3-layer MLP projection head for RePA alignment."""
        inner_dim = self.model_args.num_attention_heads * self.model_args.attention_head_dim
        self.repa_proj_head = nn.Sequential(
            nn.Linear(inner_dim, inner_dim),
            nn.GELU(),
            nn.Linear(inner_dim, inner_dim),
            nn.GELU(),
            nn.Linear(inner_dim, vision_dim),
        )
        self.repa_align_layer = align_layer

    def init_action_from_video(self):
        """Initialize action expert weights from video expert via SVD/truncation.

        Call this AFTER video pretrained weights are loaded into the model.
        Handles dimension mismatches between video (d-dim) and action (ad-dim) components:
        - Attention lift/project: SVD decomposes video attention weights
        - Reduced FFN: truncates both input and output dims
        - Condition embedder: truncates internal layers
        - Norms/SSTs: truncates to ad

        Note: When using CheckpointManager with state_dict_adapter, the adapter's
        from_hf() method handles this automatically. This method is for direct
        weight loading (e.g., load_pretrained_weight()).
        """
        if self.model_args.video_only:
            return
        if not self.model_args.copy_action:
            return

        ad = self.model_args.action_inner_dim
        d = self.model_args.num_attention_heads * self.model_args.attention_head_dim

        for block in self.blocks:
            # --- FFN truncation (ad → af → ad from d → f → d) ---
            if not self.model_args.fully_share:
                self._truncate_ffn(block.ffn, block.action_ffn, self.model_args.action_ffn_dim, ad)

            # --- Attention lift/project SVD (only for MoE mode with ad < d) ---
            if self.model_args.attn_moe and ad < d:
                # Self-attention (attn1): Q, K, V lift (ad→d), Out project (d→ad)
                self._svd_init_lift(block.attn1.to_q, block.attn1.action_to_q, ad)
                self._svd_init_lift(block.attn1.to_k, block.attn1.action_to_k, ad)
                self._svd_init_lift(block.attn1.to_v, block.attn1.action_to_v, ad)
                self._svd_init_project(block.attn1.to_out[0], block.attn1.action_to_out[0], ad)
                # Cross-attention (attn2): only Q and Out (K/V are shared)
                self._svd_init_lift(block.attn2.to_q, block.attn2.action_to_q, ad)
                self._svd_init_project(block.attn2.to_out[0], block.attn2.action_to_out[0], ad)

        # --- Model-level action components ---
        if ad < d:
            self._truncate_condition_embedder(self.condition_embedder, self.condition_embedder_action, ad)
            with torch.no_grad():
                self.scale_shift_table_action.data.copy_(self.scale_shift_table.data[:, :, :ad])

        logger.info("[init_action_from_video] Action expert weights initialized from video expert "
                    f"(action_inner_dim={ad}, action_ffn_dim={self.model_args.action_ffn_dim})")

    @staticmethod
    def _truncate_condition_embedder(video_ce, action_ce, ad):
        """Truncate video condition_embedder weights to initialize a smaller action condition_embedder."""
        with torch.no_grad():
            # time_embedder.linear_1: Linear(256, d) → Linear(256, ad)
            action_ce.time_embedder.linear_1.weight.data.copy_(video_ce.time_embedder.linear_1.weight.data[:ad, :])
            action_ce.time_embedder.linear_1.bias.data.copy_(video_ce.time_embedder.linear_1.bias.data[:ad])
            # time_embedder.linear_2: Linear(d, d) → Linear(ad, ad)
            action_ce.time_embedder.linear_2.weight.data.copy_(video_ce.time_embedder.linear_2.weight.data[:ad, :ad])
            action_ce.time_embedder.linear_2.bias.data.copy_(video_ce.time_embedder.linear_2.bias.data[:ad])
            # time_proj: Linear(d, 6*d) → Linear(ad, 6*ad)
            d = video_ce.time_proj.weight.data.shape[0] // 6
            w = video_ce.time_proj.weight.data.reshape(6, d, d)[:, :ad, :ad].reshape(6 * ad, ad)
            action_ce.time_proj.weight.data.copy_(w)
            b = video_ce.time_proj.bias.data.reshape(6, d)[:, :ad].reshape(6 * ad)
            action_ce.time_proj.bias.data.copy_(b)
            # text_embedder.linear_1: Linear(4096, d) → Linear(4096, ad)
            action_ce.text_embedder.linear_1.weight.data.copy_(video_ce.text_embedder.linear_1.weight.data[:ad, :])
            action_ce.text_embedder.linear_1.bias.data.copy_(video_ce.text_embedder.linear_1.bias.data[:ad])
            # text_embedder.linear_2: Linear(d, d) → Linear(ad, ad)
            action_ce.text_embedder.linear_2.weight.data.copy_(video_ce.text_embedder.linear_2.weight.data[:ad, :ad])
            action_ce.text_embedder.linear_2.bias.data.copy_(video_ce.text_embedder.linear_2.bias.data[:ad])

    @staticmethod
    def _truncate_ffn(video_ffn, action_ffn, action_ffn_dim, action_inner_dim):
        """Truncate video FFN weights to initialize a smaller action FFN.

        Video FFN: Linear(d, ffn_dim) -> Linear(ffn_dim, d)
        Action FFN: Linear(ad, action_ffn_dim) -> Linear(action_ffn_dim, ad)
        """
        with torch.no_grad():
            v_up_w = video_ffn.net[0].proj.weight.data   # (ffn_dim, d)
            v_up_b = video_ffn.net[0].proj.bias.data      # (ffn_dim,)
            action_ffn.net[0].proj.weight.data.copy_(v_up_w[:action_ffn_dim, :action_inner_dim])
            action_ffn.net[0].proj.bias.data.copy_(v_up_b[:action_ffn_dim])

            v_down_w = video_ffn.net[2].weight.data  # (d, ffn_dim)
            v_down_b = video_ffn.net[2].bias.data    # (d,)
            action_ffn.net[2].weight.data.copy_(v_down_w[:action_inner_dim, :action_ffn_dim])
            action_ffn.net[2].bias.data.copy_(v_down_b[:action_inner_dim])

    @staticmethod
    def _svd_init_lift(video_linear, action_linear, ad):
        """Initialize lift projection Linear(ad, out_dim) from video's Linear(d, out_dim) via SVD.

        video_linear: Linear(d → out_dim), weight shape (out_dim, d)
        action_linear: Linear(ad → out_dim), weight shape (out_dim, ad)

        Uses sqrt(S) instead of S to split singular values evenly between
        lift and project, reducing per-matrix spectral norm from S_max to
        sqrt(S_max). The round-trip lift·project still recovers the rank-ad
        approximation quality (sqrt(S) * sqrt(S) = S).
        """
        with torch.no_grad():
            W = video_linear.weight.data.float()  # (out_dim, d)
            U, S, Vh = torch.linalg.svd(W, full_matrices=False)
            # Lift matrix: take top-ad components → (out_dim, ad)
            # W_lift = U[:, :ad] · diag(sqrt(S[:ad]))
            S_sqrt = S[:ad].sqrt()
            W_lift = U[:, :ad] * S_sqrt.unsqueeze(0)  # (out_dim, ad)
            action_linear.weight.data.copy_(W_lift.to(action_linear.weight.dtype))
            if video_linear.bias is not None and action_linear.bias is not None:
                action_linear.bias.data.copy_(video_linear.bias.data)

    @staticmethod
    def _svd_init_project(video_linear, action_linear, ad):
        """Initialize project-back Linear(in_dim, ad) from video's Linear(in_dim, d) via SVD.

        video_linear: Linear(in_dim → d), weight shape (d, in_dim)
        action_linear: Linear(in_dim → ad), weight shape (ad, in_dim)

        Uses sqrt(S) instead of S — see _svd_init_lift docstring for rationale.
        """
        with torch.no_grad():
            W = video_linear.weight.data.float()  # (d, in_dim)
            U, S, Vh = torch.linalg.svd(W, full_matrices=False)
            # Project matrix: take top-ad components → (ad, in_dim)
            # W_project = diag(sqrt(S[:ad])) · Vh[:ad, :]
            S_sqrt = S[:ad].sqrt()
            W_project = S_sqrt.unsqueeze(1) * Vh[:ad, :]  # (ad, in_dim)
            action_linear.weight.data.copy_(W_project.to(action_linear.weight.dtype))
            if video_linear.bias is not None and action_linear.bias is not None:
                action_linear.bias.data.copy_(video_linear.bias.data[:ad])

    def init_weights(
        self,
        buffer_device=None,
    ):
        """Initialize model weights following the original Wan implementation."""
        # Initialize patch embedding conv layer
        if self.model_args.patch_embedding_mode == "mlp":
            nn.init.normal_(self.patch_embedding_mlp.weight, std=0.1)
            if self.patch_embedding_mlp.bias is not None:
                nn.init.constant_(self.patch_embedding_mlp.bias, 0)

        if not self.model_args.video_only:
            ad = self.model_args.action_inner_dim
            if self.model_args.latent_action:
                # Mode 2: Initialize latent action patch embedding layers
                nn.init.normal_(self.action_patch_embed.weight, std=0.1)
                if self.action_patch_embed.bias is not None:
                    nn.init.constant_(self.action_patch_embed.bias, 0)
                nn.init.normal_(self.action_patch_proj_out.weight, std=1.0 / (ad ** 0.5))
                if self.action_patch_proj_out.bias is not None:
                    nn.init.constant_(self.action_patch_proj_out.bias, 0)
            else:
                # Mode 0/1: Initialize robot action embedding layers
                nn.init.normal_(self.action_embedder.weight, std=1.0 / (self.model_args.action_dim ** 0.5))
                if self.action_embedder.bias is not None:
                    nn.init.constant_(self.action_embedder.bias, 0)
                nn.init.normal_(self.action_proj_out.weight, std=1.0 / (ad ** 0.5))
                if self.action_proj_out.bias is not None:
                    nn.init.constant_(self.action_proj_out.bias, 0)

        nn.init.normal_(self.patch_embedding.weight, std=0.1)
        if self.patch_embedding.bias is not None:
            nn.init.constant_(self.patch_embedding.bias, 0)
        self.patch_embedding.weight.requires_grad = False
        self.patch_embedding.bias.requires_grad = False

        # Initialize condition embedder (time/text/image embeddings)
        self.condition_embedder.init_weights()
        if not self.model_args.video_only:
            self.condition_embedder_action.init_weights()

        # Initialize transformer blocks
        for block in self.blocks:
            block.init_weights()

        # Initialize output layers
        self.norm_out.reset_parameters()
        nn.init.normal_(self.proj_out.weight, std=0.02)
        if self.proj_out.bias is not None:
            nn.init.constant_(self.proj_out.bias, 0)
        if self.model_args.concat_action_latent:
            nn.init.normal_(self.action_latent_proj_out.weight, std=0.02)
            if self.action_latent_proj_out.bias is not None:
                nn.init.constant_(self.action_latent_proj_out.bias, 0)

        # Initialize scale_shift_table
        nn.init.normal_(self.scale_shift_table, std=0.02)
        if not self.model_args.video_only and not self.model_args.fully_share:
            nn.init.normal_(self.scale_shift_table_action, std=0.02)

        # Initialize rope embeddings
        buffer_device = buffer_device or self.rope.f_freqs_base.device
        with torch.device(buffer_device):
            self.rope.init_weights()

        # Initialize Lora
        if self.model_args.add_lora:
            logger.info(f"Add LORA layer to video dit model")
            lora_config = LoraConfig(
                r=self.model_args.lora_rank,
                lora_alpha=self.model_args.lora_rank,
                init_lora_weights=True,
                # target_modules="blocks.*(to_q|to_k|to_v|to_out.0|ffn.net.0.proj|ffn.net.2|action_to_q|action_to_k|action_to_v|action_to_out.0|action_ffn.net.0.proj|action_ffn.net.2)|action_embedder|action_proj_out"
                target_modules="blocks.*(to_q|to_k|to_v|to_out.0|ffn.net.0.proj|ffn.net.2|action_to_q|action_to_k|action_to_v|action_to_out.0|action_ffn.net.0.proj|action_ffn.net.2)"
                # target_modules="blocks.*(to_q|to_k|to_v|to_out.0|ffn.net.0.proj|ffn.net.2)",
            )
            self.add_adapter(lora_config)

    def embed_action(self, action_bcfhw: torch.Tensor) -> torch.Tensor:
        """Embed action tensor into hidden states.

        Dispatches between robot action embedder (Mode 0/1) and
        latent action patch embedder (Mode 2).

        Args:
            action_bcfhw: Action tensor of shape (B, C, F, H, W)
                - Mode 0/1: C = robot_dim, H = action_H, W = 1
                - Mode 2: C = latent_action_dim (or *N for concat), H = H', W = W'

        Returns:
            Hidden states of shape (B, L, ad) where L = F*H*W for robot,
            or L = (F//p1)*(H//p2)*(W//p3) for latent actions.
        """
        if not self.model_args.latent_action:
            # Mode 0/1: Robot actions - flatten spatial dims and embed
            # Input: (B, robot_dim, F, action_H, 1) -> (B, F*action_H, robot_dim)
            b, c, f, h, w = action_bcfhw.shape
            action_flat = action_bcfhw.permute(0, 2, 3, 4, 1).reshape(b, f * h * w, c)
            return self.action_embedder(action_flat.to(self.action_embedder.weight.dtype))
        else:
            # Mode 2: Latent actions - already patchified in data loading
            # Input: (B, effective_action_dim, F, H, W) - patchified in data loading
            # Flatten spatial and use action_patch_embed
            b, c, f, h, w = action_bcfhw.shape
            action_flat = action_bcfhw.permute(0, 2, 3, 4, 1).reshape(b, f * h * w, c)
            return self.action_patch_embed(action_flat.to(self.action_patch_embed.weight.dtype))

    def proj_action_out(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project action hidden states to output action tensor.

        Dispatches between robot action proj_out (Mode 0/1) and
        latent action patch proj_out (Mode 2).

        Args:
            hidden_states: Hidden states of shape (B, L, ad)

        Returns:
            Mode 0/1: (B, L, robot_dim) — per-token robot action prediction.
            Mode 2: (B, L, effective_action_dim*p1*p2*p3) — patchified latent
                action prediction, to be rearranged back to BCFHW by caller.
        """
        if not self.model_args.latent_action:
            # Mode 0/1: Robot actions - direct linear projection
            # Output: (B, L, robot_dim) where L = F*action_H
            return self.action_proj_out(hidden_states.to(self.action_proj_out.weight.dtype))
        else:
            # Mode 2: Latent actions - already patchified in data loading
            # Just project hidden states to action dimension
            # Input: (B, L, ad) where L = F*H'*W' (patchified sequence length)
            # Output: (B, L, effective_action_dim)
            return self.action_patch_proj_out(hidden_states.to(self.action_patch_proj_out.weight.dtype))

    def proj_video_out(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project latent hidden states to video (and optionally action latent) output channels.

        In Mode 1 (concat_action_latent), uses separate output heads for video and
        action latent channels, then concatenates them. This avoids gradient conflict
        where a single proj_out must serve two different objectives.

        In other modes, uses the standard single proj_out.

        Args:
            hidden_states: (B, L, inner_dim) from norm_out

        Returns:
            (B, L, out_channels * patch_size_prod) — same shape as before
        """
        if self.model_args.concat_action_latent:
            video_out = self.proj_out(hidden_states.to(self.proj_out.weight.dtype))
            al_out = self.action_latent_proj_out(hidden_states.to(self.action_latent_proj_out.weight.dtype))
            # Reshape to interleave at patch level: (B, L, 4, v) and (B, L, 4, a)
            # then concat along channel dim to get (B, L, 4, v+a), then flatten
            # This ensures the rearrange 'l (n c) -> (l n) c' with n=4 interprets correctly
            B, L, _ = video_out.shape
            pp = math.prod(self.model_args.patch_size)  # patch_size_prod, typically 4
            video_out = video_out.reshape(B, L, pp, -1)
            al_out = al_out.reshape(B, L, pp, -1)
            combined = torch.cat([video_out, al_out], dim=-1)  # (B, L, pp, v+a)
            return combined.reshape(B, L, -1)  # (B, L, (v+a)*pp)
        else:
            return self.proj_out(hidden_states.to(self.proj_out.weight.dtype))

    def convert_proj_out_for_concat_action_latent(self):
        """Split a single proj_out into proj_out + action_latent_proj_out for Mode 1.

        When loading a checkpoint trained with the old single proj_out (which outputs
        (C1+C2)*patch_size_prod), this splits it into:
          - proj_out: video channels only (C1*patch_size_prod)
          - action_latent_proj_out: action latent channels (C2*patch_size_prod)

        The action_latent_proj_out is initialized from the last C2 output channels
        of the old proj_out, so the initial output is identical to the old model.

        This is a no-op if proj_out already has the correct (video-only) size.
        """
        if not self.model_args.concat_action_latent:
            return

        latent_action_dim = self.model_args.latent_action_dim
        patch_size_prod = math.prod(self.model_args.patch_size)
        video_out_channels = (self.model_args.out_channels or self.model_args.in_channels) - latent_action_dim
        expected_proj_out_out = video_out_channels * patch_size_prod
        expected_al_out = latent_action_dim * patch_size_prod

        if self.proj_out.out_features == expected_proj_out_out:
            # proj_out already has the correct (video-only) size
            return

        if self.proj_out.out_features != expected_proj_out_out + expected_al_out:
            # proj_out has an unexpected size, don't convert
            logger.warning(
                f"proj_out out_features ({self.proj_out.out_features}) doesn't match "
                f"expected combined ({expected_proj_out_out + expected_al_out}). "
                f"Skipping concat_action_latent conversion."
            )
            return

        # Split the old proj_out weight and bias
        old_weight = self.proj_out.weight.data
        old_bias = self.proj_out.bias.data if self.proj_out.bias is not None else None

        video_weight = old_weight[:expected_proj_out_out, :]
        al_weight = old_weight[expected_proj_out_out:, :]

        # Create new proj_out with video-only output size
        new_proj_out = nn.Linear(self.proj_out.in_features, expected_proj_out_out, bias=self.proj_out.bias is not None)
        new_proj_out.weight.data.copy_(video_weight)
        if old_bias is not None:
            new_proj_out.bias.data.copy_(old_bias[:expected_proj_out_out])

        # Create action_latent_proj_out, initialized from the old proj_out's action latent channels
        new_al_proj_out = nn.Linear(self.action_latent_proj_out.in_features, expected_al_out, bias=self.action_latent_proj_out.bias is not None)
        new_al_proj_out.weight.data.copy_(al_weight)
        if old_bias is not None:
            new_al_proj_out.bias.data.copy_(old_bias[expected_proj_out_out:])

        self.proj_out = new_proj_out
        self.action_latent_proj_out = new_al_proj_out

        logger.info(
            f"Converted proj_out: split {old_weight.shape[0]} -> proj_out({expected_proj_out_out}) + "
            f"action_latent_proj_out({expected_al_out})"
        )

    def load_pretrained_weight(self):
        # note this is only for debug
        import os
        from safetensors.torch import load_file
        def load_multi_safetensors(paths):
            if isinstance(paths, str):
                paths = sorted([
                    os.path.join(paths, f)
                    for f in os.listdir(paths)
                    if f.endswith(".safetensors")
                ])

            state_dict = {}
            for path in paths:
                part = load_file(path)
                overlapping_keys = set(state_dict.keys()).intersection(part.keys())
                if overlapping_keys:
                    print(f"[Warning] Overlapping keys in {path}: {overlapping_keys}")
                state_dict.update(part)

            return state_dict
        if self.model_args.pretrained_model_name_or_path is not None:
            state_dict = load_multi_safetensors(f"{self.model_args.pretrained_model_name_or_path}/transformer")
            m, n = self.load_state_dict(state_dict, strict=False)
            print(f"Missing key: {m}")
            print(f"Unexpected key: {n}")

    def clean_cache(self, useful_len=0):
        self.type_ids_cache = None
        self.seq_ids_cache = None
        self.frame_ids_cache = None
        self.cache_type_ids_cache = None
        for block in self.blocks:
            for key in list(block.attn1.processor.attn_caches.keys()):
                del block.attn1.processor.attn_caches[key]
            for key in list(block.attn2.processor.attn_caches.keys()):
                del block.attn2.processor.attn_caches[key]

    def check_kv_cache(self):
        assert self.type_ids_cache is None
        assert self.seq_ids_cache is None
        assert self.frame_ids_cache is None
        assert self.cache_type_ids_cache is None
        for block in self.blocks:
            assert len(block.attn1.processor.attn_caches) < 1
            assert len(block.attn2.processor.attn_caches) < 1

    def clean_pred_cache(self, attn_window):
        if (self.cache_type_ids_cache is None) or (self.cache_type_ids_cache.numel() < 1):
            return

        mask = (self.cache_type_ids_cache == 0)
        if attn_window > 0:
            max_fid = self.frame_ids_cache.max()
            mask = mask & ((self.frame_ids_cache - max_fid).abs() <= attn_window)
        self.type_ids_cache = self.type_ids_cache[mask] if self.type_ids_cache  is not None else None
        self.seq_ids_cache = self.seq_ids_cache[mask] if self.seq_ids_cache is not None else None
        self.frame_ids_cache = self.frame_ids_cache[mask]
        self.cache_type_ids_cache = self.cache_type_ids_cache[mask]
        for block in self.blocks:
            for cache_name in block.attn1.processor.attn_caches:
                cache = block.attn1.processor.attn_caches[cache_name]
                if cache.get('k') is None:
                    continue
                cache['k'] = cache['k'][:, mask]
                cache['v'] = cache['v'][:, mask]

    def causal_infer(
        self,
        input_dict: Optional[Dict[str, Any]],
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        causal_infer: bool = False,
        update_cache=0,
        cache_name = "pos",
        build_mask=False,
        full_type_ids=None,
        clean_window_cache=False,
    ):
        if attention_kwargs is not None:
            attention_kwargs = attention_kwargs.copy()
            lora_scale = attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0
        if USE_PEFT_BACKEND:
            # weight the lora layers by setting `lora_scale` for each PEFT layer
            scale_lora_layers(self, lora_scale)
        else:
            if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
                print(
                    "Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective."
                )
        use_action_branch = (
            not self.model_args.video_only
            and "action_res_lst" in input_dict
            and input_dict["action_res_lst"] is not None
        )
        latent_res_lst = input_dict['latent_res_lst']
        latent_hidden_states = rearrange(latent_res_lst['noisy_latents'],
                'b c (f p1) (h p2) (w p3) -> b (f h w) (c p1 p2 p3)',
                p1 = self.model_args.patch_size[0],
                p2 = self.model_args.patch_size[1],
                p3 = self.model_args.patch_size[2])
        latent_hidden_states = self.patch_embedding_mlp(latent_hidden_states.to(self.patch_embedding_mlp.weight.dtype)) # B L C
        inner_dim = self.model_args.num_attention_heads * self.model_args.attention_head_dim

        hs_latent = latent_hidden_states  # (B, S_v, d)
        if use_action_branch:
            action_res_lst = input_dict['action_res_lst']
            action_hidden_states = self.embed_action(action_res_lst['noisy_latents'])  # B L1 ad
            hs_action = action_hidden_states  # (B, S_a, ad)
        else:
            action_hidden_states = None
            hs_action = None
        text_hidden_states = self.condition_embedder.text_embedder(input_dict["text_emb"]) # B L2 C

        latent_grid_id = input_dict['latent_grid_id'] # 4 L
        if use_action_branch:
            action_grid_id = input_dict['action_grid_id'] # 4 L1
            full_grid_id = torch.cat([latent_grid_id, action_grid_id], dim=1) # 4 L+L1
        else:
            action_grid_id = None
            full_grid_id = latent_grid_id
        rotary_emb = self.rope(full_grid_id)[None, :, None] # 1 L+L1 1 C

        # Extract frame_ids from grid_ids for windowed attention cache eviction
        # With inverse_dynamic, training computes frame_id as: chunk_idx * 2 (video) or chunk_idx * 2 + 1 (action)
        # where chunk_idx = f_idx // frame_chunk_size
        if self.model_args.inverse_dynamic:
            latent_frame_ids = (latent_grid_id[0] // self.model_args.frame_chunk_size) * 2
            if use_action_branch:
                action_frame_ids = (action_grid_id[0] // self.model_args.frame_chunk_size) * 2 + 1
            else:
                action_frame_ids = latent_frame_ids.clone()
        else:
            latent_frame_ids = latent_grid_id[0] // self.model_args.frame_chunk_size
            if use_action_branch:
                action_frame_ids = action_grid_id[0] // self.model_args.frame_chunk_size
            else:
                action_frame_ids = latent_frame_ids.clone()

        latent_time_steps = torch.repeat_interleave(latent_res_lst['timesteps'],
                                                     (latent_res_lst['noisy_latents'].shape[-2] // self.model_args.patch_size[1]) * (latent_res_lst['noisy_latents'].shape[-1] // self.model_args.patch_size[2])
                                                     ) # L
        temb_latent, timestep_proj_latent = self.condition_embedder(latent_time_steps, dtype=latent_hidden_states.dtype)
        timestep_proj_latent = timestep_proj_latent.unflatten(1, (6, -1))  # (S_v, 6, d)
        if use_action_branch:
            if self.model_args.latent_action:
                # Latent actions already patchified in data loading - no further division
                action_time_steps = torch.repeat_interleave(action_res_lst['timesteps'],
                                                             action_res_lst['noisy_latents'].shape[-2] * action_res_lst['noisy_latents'].shape[-1]
                                                             ) # L1 (token count = T * H_patched * W_patched)
            else:
                action_time_steps = torch.repeat_interleave(action_res_lst['timesteps'],
                                                             action_res_lst['noisy_latents'].shape[-1] * action_res_lst['noisy_latents'].shape[-2]
                                                             ) # L1
            temb_action, timestep_proj_action = self.condition_embedder_action(action_time_steps, dtype=latent_hidden_states.dtype)
            timestep_proj_action = timestep_proj_action.unflatten(1, (6, -1))  # (S_a, 6, ad)
        else:
            temb_action = None
            timestep_proj_action = None

        S_v = hs_latent.shape[1]
        if use_action_branch:
            S_a = hs_action.shape[1]
            type_ids = torch.cat([
                torch.zeros([S_v]),
                torch.ones([S_a]),
            ]).to(latent_hidden_states.device).int()
        else:
            type_ids = torch.zeros([S_v], device=latent_hidden_states.device).int()
        text_cross_seq_id = torch.zeros([text_hidden_states.shape[1]]).to(latent_hidden_states.device).int()
        seq_ids = torch.zeros([S_v + (hs_action.shape[1] if use_action_branch else 0)]).to(latent_hidden_states.device).int()

        # Frame ids and seq ids for windowed attention
        if use_action_branch:
            current_frame_ids = torch.cat([latent_frame_ids, action_frame_ids])
        else:
            current_frame_ids = latent_frame_ids
        current_seq_ids = input_dict.get('current_seq_ids', seq_ids.clone())
        history_seq_ids = input_dict.get('history_seq_ids', torch.zeros([0], dtype=torch.int, device=hs_latent.device))
        history_frame_ids = input_dict.get('history_frame_ids', torch.zeros([0], dtype=torch.int, device=hs_latent.device))
        encoder_seq_ids = input_dict.get('encoder_seq_ids', text_cross_seq_id)

        total_length = S_v + (hs_action.shape[1] if use_action_branch else 0)
        padded_length = 128 - total_length % 128
        assert padded_length > 0
        hs_pad = torch.zeros(hs_latent.shape[0], padded_length, inner_dim, device=hs_latent.device, dtype=hs_latent.dtype)
        if padded_length > 0:
            rotary_emb = F.pad(rotary_emb, (0, 0, 0, 0, 0, padded_length))
            type_ids = F.pad(type_ids, (0, padded_length), value=-1)
            seq_ids = F.pad(seq_ids, (0, padded_length), value=-1)
            current_seq_ids = F.pad(current_seq_ids, (0, padded_length), value=-1)
            current_frame_ids = F.pad(current_frame_ids, (0, padded_length), value=-1)

        if full_type_ids is None:
            full_type_ids = type_ids
        else:
            full_type_ids = torch.cat([full_type_ids, type_ids])
        full_seq_ids = torch.cat([history_seq_ids, current_seq_ids])
        full_frame_ids = torch.cat([history_frame_ids, current_frame_ids])

        # issues.md #1+#6+#13: KV-cache vs metadata invariant. See helper.
        _assert_attn_cache_len(self, cache_name, update_cache, full_type_ids, type_ids, "forward_unified")

        self_mask = build_flex_infer_self_mask(
            type_ids,
            full_type_ids,
            current_seq_ids,
            full_seq_ids,
            current_frame_ids,
            full_frame_ids,
            device=hs_latent.device,
            action_to_video=self.model_args.action_to_video,
            window_size=self.model_args.attn_window if self.model_args.attn_window > 0 else self.model_args.max_attn_window // 2,
            drop_recent_window_prob=self.model_args.drop_recent_window_prob,
        )

        cross_mask = build_flex_cross_mask(
            query_seq_ids=current_seq_ids,
            key_seq_ids=encoder_seq_ids,
            device=hs_latent.device,
        )

        # Build XSA mask: all tokens are noisy in causal inference, so mark all for orthogonalization.
        xsa_mask = None
        xsa_video_mask = None
        xsa_action_mask = None
        if self.model_args.xsa:
            xsa_mask = torch.ones(S_v + (S_a if use_action_branch else 0), device=hs_latent.device)
            if self.model_args.xsa_va_separate and use_action_branch:
                xsa_video_mask = torch.cat([torch.ones(S_v), torch.zeros(S_a)], device=hs_latent.device)
                xsa_action_mask = torch.cat([torch.zeros(S_v), torch.ones(S_a)], device=hs_latent.device)

        if use_action_branch:
            for block in self.blocks:
                hs_latent, hs_action = block(hs_latent, hs_action, hs_pad, text_hidden_states, timestep_proj_latent, timestep_proj_action, rotary_emb, update_cache=update_cache, cache_name=cache_name,
                    xsa_mask=xsa_mask, xsa_video_mask=xsa_video_mask, xsa_action_mask=xsa_action_mask,
                    self_mask=self_mask, cross_mask=cross_mask)
        else:
            for block in self.blocks:
                hs_latent, _ = block(hs_latent, None, hs_pad, text_hidden_states, timestep_proj_latent, None, rotary_emb, update_cache=update_cache, cache_name=cache_name,
                    forward_mode='forward_latent_only', xsa_mask=xsa_mask, xsa_video_mask=xsa_video_mask, xsa_action_mask=xsa_action_mask,
                    self_mask=self_mask, cross_mask=cross_mask)

        latent_hidden_states = hs_latent

        temb_scale_shift_table = self.scale_shift_table + temb_latent[:, None, ...]
        shift, scale = rearrange(temb_scale_shift_table, 'l n c -> n l c').chunk(2, dim=0)
        shift = shift.to(hs_latent.device)
        scale = scale.to(hs_latent.device)
        latent_hidden_states = (self.norm_out(latent_hidden_states.float()) * (1 + scale) + shift).type_as(hs_latent)

        latent_hidden_states = self.proj_video_out(latent_hidden_states)
        if use_action_branch:
            action_hidden_states = hs_action
            temb_scale_shift_table_action = self.scale_shift_table_action + temb_action[:, None, ...]
            shift, scale = rearrange(temb_scale_shift_table_action, 'l n c -> n l c').chunk(2, dim=0)
            shift = shift.to(hs_latent.device)
            scale = scale.to(hs_latent.device)
            action_hidden_states = (self.action_norm_out(action_hidden_states.float()) * (1 + scale) + shift).type_as(hs_latent)
            action_hidden_states = self.proj_action_out(action_hidden_states)
        else:
            action_hidden_states = None
        # action_hidden_states = self.action_proj_out1(action_hidden_states)
        # action_hidden_states = self.action_proj_norm_out(action_hidden_states)
        # action_hidden_states = self.action_proj_out2(action_hidden_states)
        # text_hidden_states = self.text_proj_out(text_hidden_states)
        latent_hidden_states = rearrange(latent_hidden_states, '1 l (n c) -> 1 (l n) c', n=4)

        if update_cache and clean_window_cache:
            if self.model_args.attn_window > 0:
                next_frame_ids = full_frame_ids.max() + 1
                old_list = (full_frame_ids - next_frame_ids).abs() > self.model_args.attn_window
                survive_list = ~old_list

                full_type_ids = full_type_ids[survive_list]
                full_seq_ids = full_seq_ids[survive_list]
                full_frame_ids = full_frame_ids[survive_list]

                for block in self.blocks:
                    for cache_name in block.attn1.processor.attn_caches:
                        cache = block.attn1.processor.attn_caches[cache_name]
                        if cache.get('k') is None:
                            continue
                        cache['k'] = cache['k'][:, survive_list]
                        cache['v'] = cache['v'][:, survive_list]

        if USE_PEFT_BACKEND:
            # remove `lora_scale` from each PEFT layer
            unscale_lora_layers(self, lora_scale)

        return (latent_hidden_states, action_hidden_states, full_type_ids, full_seq_ids, full_frame_ids)

    def causal_infer_action_only(
        self,
        input_dict: Optional[Dict[str, Any]],
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        causal_infer: bool = False,
        update_cache=0,
        cache_name = "pos",
        build_mask=False,
        full_type_ids=None,
        clean_window_cache=False,
    ):
        if self.model_args.video_only:
            raise RuntimeError("video_only=True disables the action branch during causal inference.")
        if attention_kwargs is not None:
            attention_kwargs = attention_kwargs.copy()
            lora_scale = attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0
        if USE_PEFT_BACKEND:
            # weight the lora layers by setting `lora_scale` for each PEFT layer
            scale_lora_layers(self, lora_scale)
        else:
            if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
                print(
                    "Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective."
                )
        history_seq_ids = input_dict['history_seq_ids']
        current_seq_ids = input_dict['current_seq_ids']
        encoder_seq_ids = input_dict['encoder_seq_ids']
        action_res_lst = input_dict['action_res_lst']
        history_frame_ids = input_dict['history_frame_ids']
        # Compute current_frame_ids from action_grid_id using inverse_dynamic formula (matching training)
        if self.model_args.inverse_dynamic:
            current_frame_ids = (input_dict['action_grid_id'][0] // self.model_args.frame_chunk_size) * 2 + 1
        else:
            current_frame_ids = input_dict['current_frame_ids']
        action_hidden_states = self.embed_action(action_res_lst['noisy_latents'])  # B L1 ad
        inner_dim = self.model_args.num_attention_heads * self.model_args.attention_head_dim
        hs_action = action_hidden_states  # (B, S_a, ad)
        text_emb_dtype = self.condition_embedder.text_embedder.linear_1.weight.dtype
        text_hidden_states = self.condition_embedder.text_embedder(input_dict["text_emb"].to(text_emb_dtype)) # B L2 C
        action_grid_id = input_dict['action_grid_id'] # 4 L1
        rotary_emb = self.rope(action_grid_id)[None, :, None] # 1 L1 1 C

        if self.model_args.latent_action:
            # Latent actions already patchified in data loading - no further division
            action_time_steps = torch.repeat_interleave(action_res_lst['timesteps'],
                                                         action_res_lst['noisy_latents'].shape[-2] * action_res_lst['noisy_latents'].shape[-1]
                                                         ) # L1 (token count)
        else:
            action_time_steps = torch.repeat_interleave(action_res_lst['timesteps'],
                                                         action_res_lst['noisy_latents'].shape[-1] * action_res_lst['noisy_latents'].shape[-2]
                                                         ) # L1
        temb_action, timestep_proj_action = self.condition_embedder_action(action_time_steps, dtype=hs_action.dtype)
        timestep_proj_action = timestep_proj_action.unflatten(1, (6, -1)) # L 6 ad

        S_a = hs_action.shape[1]
        type_ids = torch.ones([S_a]).to(hs_action.device).int()
        text_cross_seq_id = torch.zeros([text_hidden_states.shape[1]]).to(hs_action.device).int()
        seq_ids = torch.zeros([S_a]).to(hs_action.device).int()

        total_length = S_a
        padded_length = 128 - total_length % 128
        assert padded_length > 0
        hs_pad = torch.zeros(hs_action.shape[0], padded_length, inner_dim, device=hs_action.device, dtype=hs_action.dtype)
        if padded_length > 0:
            rotary_emb = F.pad(rotary_emb, (0, 0, 0, 0, 0, padded_length))
            type_ids = F.pad(type_ids, (0, padded_length), value=-1)
            seq_ids = F.pad(seq_ids, (0, padded_length), value=-1)
            current_seq_ids = F.pad(current_seq_ids, (0, padded_length), value=-1)
            current_frame_ids = F.pad(current_frame_ids, (0, padded_length), value=-1)

        if full_type_ids is None:
            full_type_ids = type_ids
        else:
            full_type_ids = torch.cat([full_type_ids, type_ids])
        full_seq_ids = torch.cat([history_seq_ids, current_seq_ids])
        full_frame_ids = torch.cat([history_frame_ids, current_frame_ids])
        # issues.md #1+#6+#13: KV-cache vs metadata invariant. See helper.
        _assert_attn_cache_len(self, cache_name, update_cache, full_type_ids, type_ids, "forward_action_only")
        self_mask = build_flex_infer_self_mask(
            type_ids,
            full_type_ids,
            current_seq_ids,
            full_seq_ids,
            current_frame_ids,
            full_frame_ids,
            device=hs_action.device,
            action_to_video=self.model_args.action_to_video,
            window_size=self.model_args.attn_window if self.model_args.attn_window > 0 else self.model_args.max_attn_window // 2,
            drop_recent_window_prob=self.model_args.drop_recent_window_prob,
        )

        cross_mask = build_flex_cross_mask(
            query_seq_ids=current_seq_ids,
            key_seq_ids=encoder_seq_ids,
            device=hs_action.device,
        )

        # Build XSA mask: all tokens are noisy in causal inference, so mark all for orthogonalization.
        xsa_mask = None
        xsa_action_mask = None
        if self.model_args.xsa:
            xsa_mask = torch.ones([S_a], device=hs_action.device)
            if self.model_args.xsa_va_separate:
                xsa_action_mask = torch.ones([S_a], device=hs_action.device)

        for block in self.blocks:
            _, hs_action = block(None, hs_action, hs_pad, text_hidden_states, None, timestep_proj_action, rotary_emb, update_cache=update_cache, cache_name=cache_name, forward_mode='forward_action_only',
                xsa_mask=xsa_mask, xsa_video_mask=None, xsa_action_mask=xsa_action_mask,
                self_mask=self_mask, cross_mask=cross_mask)

        action_hidden_states = hs_action

        temb_scale_shift_table_action = self.scale_shift_table_action + temb_action[:, None, ...]
        shift, scale = rearrange(temb_scale_shift_table_action, 'l n c -> n l c').chunk(2, dim=0)
        shift = shift.to(hs_action.device)
        scale = scale.to(hs_action.device)
        action_hidden_states = (self.action_norm_out(action_hidden_states.float()) * (1 + scale) + shift).type_as(hs_action)
        action_hidden_states = self.proj_action_out(action_hidden_states)

        if update_cache and clean_window_cache:
            if self.model_args.attn_window > 0:
                next_frame_ids = full_frame_ids.max() + 1
                old_list = (full_frame_ids - next_frame_ids).abs() > self.model_args.attn_window
                survive_list = ~old_list

                full_type_ids = full_type_ids[survive_list]
                full_seq_ids = full_seq_ids[survive_list]
                full_frame_ids = full_frame_ids[survive_list]

                for block in self.blocks:
                    for cache_name in block.attn1.processor.attn_caches:
                        cache = block.attn1.processor.attn_caches[cache_name]
                        if cache.get('k') is None:
                            continue
                        cache['k'] = cache['k'][:, survive_list]
                        cache['v'] = cache['v'][:, survive_list]


        if USE_PEFT_BACKEND:
            # remove `lora_scale` from each PEFT layer
            unscale_lora_layers(self, lora_scale)

        return action_hidden_states, full_type_ids, full_seq_ids, full_frame_ids

    def causal_infer_latent_only(
        self,
        input_dict: Optional[Dict[str, Any]],
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        causal_infer: bool = False,
        update_cache=0,
        cache_name = "pos",
        build_mask=False,
        full_type_ids=None,
        clean_window_cache=False,
    ):
        if attention_kwargs is not None:
            attention_kwargs = attention_kwargs.copy()
            lora_scale = attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0
        if USE_PEFT_BACKEND:
            # weight the lora layers by setting `lora_scale` for each PEFT layer
            scale_lora_layers(self, lora_scale)
        else:
            if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
                print(
                    "Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective."
                )

        history_seq_ids = input_dict['history_seq_ids']
        current_seq_ids = input_dict['current_seq_ids']
        encoder_seq_ids = input_dict['encoder_seq_ids']
        latent_res_lst = input_dict['latent_res_lst']
        history_frame_ids = input_dict['history_frame_ids']
        latent_hidden_states = rearrange(latent_res_lst['noisy_latents'],
                'b c (f p1) (h p2) (w p3) -> b (f h w) (c p1 p2 p3)',
                p1 = self.model_args.patch_size[0],
                p2 = self.model_args.patch_size[1],
                p3 = self.model_args.patch_size[2]
        )

        latent_hidden_states = self.patch_embedding_mlp(latent_hidden_states)
        text_hidden_states = self.condition_embedder.text_embedder(input_dict["text_emb"]) # B L2 C

        latent_grid_id = input_dict['latent_grid_id'].to(latent_hidden_states.device)
        # Compute current_frame_ids from latent_grid_id using inverse_dynamic formula (matching training)
        if self.model_args.inverse_dynamic:
            current_frame_ids = (latent_grid_id[0] // self.model_args.frame_chunk_size) * 2
        else:
            current_frame_ids = input_dict['current_frame_ids']
        rotary_emb = self.rope(latent_grid_id)[None, :, None] # 1 L 1 C
        latent_time_steps = torch.repeat_interleave(
            latent_res_lst['timesteps'],
            (latent_res_lst['noisy_latents'].shape[-2] // self.model_args.patch_size[1]) * (latent_res_lst['noisy_latents'].shape[-1] // self.model_args.patch_size[2])
        ) # L

        temb, timestep_proj = self.condition_embedder(latent_time_steps)
        timestep_proj = timestep_proj.unflatten(1, (6, -1)) # L 6 C

        type_ids = torch.zeros([latent_hidden_states.shape[1]]).to(latent_hidden_states.device).int()
        text_cross_seq_id = torch.zeros([text_hidden_states.shape[1]]).to(latent_hidden_states.device).int()
        seq_ids = torch.zeros([latent_hidden_states.shape[1]]).to(latent_hidden_states.device).int()

        total_length = latent_hidden_states.shape[1]
        padded_length = 128 - total_length % 128
        inner_dim = self.model_args.num_attention_heads * self.model_args.attention_head_dim
        assert padded_length > 0
        hs_latent = latent_hidden_states
        hs_pad = torch.zeros(hs_latent.shape[0], padded_length, inner_dim, device=hs_latent.device, dtype=hs_latent.dtype)
        if padded_length > 0:
            rotary_emb = F.pad(rotary_emb, (0, 0, 0, 0, 0, padded_length))
            type_ids = F.pad(type_ids, (0, padded_length), value=-1)
            seq_ids = F.pad(seq_ids, (0, padded_length), value=-1)
            current_seq_ids = F.pad(current_seq_ids, (0, padded_length), value=-1)
            current_frame_ids = F.pad(current_frame_ids, (0, padded_length), value=-1)

        if full_type_ids is None:
            full_type_ids = type_ids
        else:
            full_type_ids = torch.cat([full_type_ids, type_ids])
        full_seq_ids = torch.cat([history_seq_ids, current_seq_ids])
        full_frame_ids = torch.cat([history_frame_ids, current_frame_ids])
        _assert_attn_cache_len(self, cache_name, update_cache, full_type_ids, type_ids, "forward_latent_only")
        self_mask = build_flex_infer_self_mask(
            type_ids,
            full_type_ids,
            current_seq_ids,
            full_seq_ids,
            current_frame_ids,
            full_frame_ids,
            device=latent_hidden_states.device,
            action_to_video=self.model_args.action_to_video,
            window_size=self.model_args.attn_window if self.model_args.attn_window > 0 else self.model_args.max_attn_window // 2,
            drop_recent_window_prob=self.model_args.drop_recent_window_prob,
        )

        cross_mask = build_flex_cross_mask(
            query_seq_ids=current_seq_ids,
            key_seq_ids=encoder_seq_ids,
            device=latent_hidden_states.device,
        )

        # Build XSA mask: all tokens are noisy in causal inference, so mark all for orthogonalization.
        xsa_mask = None
        if self.model_args.xsa:
            xsa_mask = torch.ones([latent_hidden_states.shape[1]], device=latent_hidden_states.device)

        for block in self.blocks:
            hs_latent, _ = block(hs_latent, None, hs_pad, text_hidden_states, timestep_proj, None, rotary_emb, update_cache=update_cache, cache_name=cache_name,
                forward_mode='forward_latent_only', xsa_mask=xsa_mask,
                self_mask=self_mask, cross_mask=cross_mask)

        latent_hidden_states = hs_latent
        temb_scale_shift_table = self.scale_shift_table + temb[:, None, ...]
        shift, scale = rearrange(temb_scale_shift_table, 'l n c -> n l c').chunk(2, dim=0)
        shift = shift.to(latent_hidden_states.device)
        scale = scale.to(latent_hidden_states.device)
        latent_hidden_states = (self.norm_out(latent_hidden_states.float()) * (1 + scale) + shift).type_as(latent_hidden_states)

        latent_hidden_states = self.proj_video_out(latent_hidden_states)
        latent_hidden_states = rearrange(latent_hidden_states, '1 l (n c) -> 1 (l n) c', n=4)

        if USE_PEFT_BACKEND:
            # remove `lora_scale` from each PEFT layer
            unscale_lora_layers(self, lora_scale)

        if update_cache and clean_window_cache:
            if self.model_args.attn_window > 0:
                next_frame_ids = full_frame_ids.max() + 1
                old_list = (full_frame_ids - next_frame_ids).abs() > self.model_args.attn_window
                survive_list = ~old_list

                full_type_ids = full_type_ids[survive_list]
                full_seq_ids = full_seq_ids[survive_list]
                full_frame_ids = full_frame_ids[survive_list]

                for block in self.blocks:
                    for cache_name in block.attn1.processor.attn_caches:
                        cache = block.attn1.processor.attn_caches[cache_name]
                        if cache.get('k') is None:
                            continue
                        cache['k'] = cache['k'][:, survive_list]
                        cache['v'] = cache['v'][:, survive_list]

        return latent_hidden_states, full_type_ids, full_seq_ids, full_frame_ids

    def causal_infer_action_only_flash(
        self,
        input_dict: Optional[Dict[str, Any]],
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        causal_infer: bool = False,
        update_cache=0,
        cache_name = "pos",
        build_mask=False,
        clean_window_cache=False,
        full_type_ids=None
    ):
        if self.model_args.video_only:
            raise RuntimeError("video_only=True disables the action branch during causal inference.")
        if attention_kwargs is not None:
            attention_kwargs = attention_kwargs.copy()
            lora_scale = attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0
        if USE_PEFT_BACKEND:
            # weight the lora layers by setting `lora_scale` for each PEFT layer
            scale_lora_layers(self, lora_scale)
        else:
            if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
                print(
                    "Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective."
                )
        action_res_lst = input_dict['action_res_lst']
        current_cache_type_ids = action_res_lst['cache_type_ids']
        action_hidden_states = self.embed_action(action_res_lst['noisy_latents'])  # B L1 ad
        inner_dim = self.model_args.num_attention_heads * self.model_args.attention_head_dim
        hs_action = action_hidden_states  # (B, S_a, ad)
        text_hidden_states = self.condition_embedder.text_embedder(action_res_lst["text_emb"].to(self.condition_embedder.text_embedder.linear_1.weight.dtype)) # B L2 C
        action_grid_id = action_res_lst['grid_id'] # 4 L1
        # Compute current_frame_ids from action_grid_id using inverse_dynamic formula (matching training)
        if self.model_args.inverse_dynamic:
            current_frame_ids = (action_grid_id[0] // self.model_args.frame_chunk_size) * 2 + 1
        else:
            current_frame_ids = action_res_lst['frame_ids']
        rotary_emb = self.rope(action_grid_id)[None, :, None] # 1 L1 1 C

        if self.model_args.latent_action:
            # Latent actions already patchified in data loading - no further division
            action_time_steps = torch.repeat_interleave(action_res_lst['timesteps'],
                                                         action_res_lst['noisy_latents'].shape[-2] * action_res_lst['noisy_latents'].shape[-1]
                                                         ) # L1 (token count)
        else:
            action_time_steps = torch.repeat_interleave(action_res_lst['timesteps'],
                                                         action_res_lst['noisy_latents'].shape[-1] * action_res_lst['noisy_latents'].shape[-2]
                                                         ) # L1
        temb_action, timestep_proj_action = self.condition_embedder_action(action_time_steps, dtype=hs_action.dtype)
        timestep_proj_action = timestep_proj_action.unflatten(1, (6, -1)) # L 6 ad

        # No padding needed — flash attention handles variable lengths via KV cache
        hs_pad = torch.zeros(hs_action.shape[0], 0, inner_dim, device=hs_action.device, dtype=hs_action.dtype)

        self.cache_type_ids_cache = torch.zeros([0]).to(current_cache_type_ids) if self.cache_type_ids_cache is None else self.cache_type_ids_cache
        self.frame_ids_cache = torch.zeros([0]).to(current_frame_ids) if self.frame_ids_cache is None else self.frame_ids_cache
        full_cache_type_ids = torch.cat([self.cache_type_ids_cache, current_cache_type_ids])
        full_frame_ids = torch.cat([self.frame_ids_cache, current_frame_ids])
        if update_cache == 1:
            self.cache_type_ids_cache = full_cache_type_ids
            self.frame_ids_cache = full_frame_ids

        _assert_flash_attn_cache_len(
            self, cache_name, update_cache,
            full_cache_type_ids, current_cache_type_ids,
            "forward_action_only_flash",
        )

        current_seq_ids = torch.zeros_like(current_cache_type_ids)
        full_seq_ids = torch.zeros_like(full_cache_type_ids)
        encoder_seq_ids = torch.zeros(
            [text_hidden_states.shape[1]], dtype=torch.int, device=hs_action.device
        )

        self_mask = build_flex_infer_self_mask(
            current_cache_type_ids, full_cache_type_ids,
            current_seq_ids, full_seq_ids,
            current_frame_ids, full_frame_ids,
            device=hs_action.device,
            action_to_video=self.model_args.action_to_video,
            window_size=(self.model_args.attn_window if self.model_args.attn_window > 0
                         else self.model_args.max_attn_window // 2),
            drop_recent_window_prob=self.model_args.drop_recent_window_prob,
        )
        cross_mask = build_flex_cross_mask(
            query_seq_ids=current_seq_ids,
            key_seq_ids=encoder_seq_ids,
            device=hs_action.device,
        )

        # Build XSA mask: all tokens are noisy in causal inference, so mark all for orthogonalization.
        xsa_mask = None
        xsa_action_mask = None
        if self.model_args.xsa:
            xsa_mask = torch.ones([hs_action.shape[1]], device=hs_action.device)
            if self.model_args.xsa_va_separate:
                xsa_action_mask = torch.ones([hs_action.shape[1]], device=hs_action.device)

        for block in self.blocks:
            _, hs_action = block(None, hs_action, hs_pad, text_hidden_states, None, timestep_proj_action, rotary_emb, update_cache=update_cache, cache_name=cache_name, forward_mode='forward_action_only',
                xsa_mask=xsa_mask, xsa_video_mask=None, xsa_action_mask=xsa_action_mask,
                self_mask=self_mask, cross_mask=cross_mask)

        action_hidden_states = hs_action

        temb_scale_shift_table_action = self.scale_shift_table_action + temb_action[:, None, ...]
        shift, scale = rearrange(temb_scale_shift_table_action, 'l n c -> n l c').chunk(2, dim=0)
        shift = shift.to(hs_action.device)
        scale = scale.to(hs_action.device)
        action_hidden_states = (self.action_norm_out(action_hidden_states.float()) * (1 + scale) + shift).type_as(hs_action)
        action_hidden_states = self.proj_action_out(action_hidden_states)

        if USE_PEFT_BACKEND:
            # remove `lora_scale` from each PEFT layer
            unscale_lora_layers(self, lora_scale)

        return action_hidden_states

    def causal_infer_latent_only_flash(
        self,
        input_dict: Optional[Dict[str, Any]],
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        causal_infer: bool = False,
        update_cache=0,
        cache_name = "pos",
        build_mask=False,
        clean_window_cache=False,
        full_type_ids=None
    ):
        if attention_kwargs is not None:
            attention_kwargs = attention_kwargs.copy()
            lora_scale = attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0
        if USE_PEFT_BACKEND:
            # weight the lora layers by setting `lora_scale` for each PEFT layer
            scale_lora_layers(self, lora_scale)
        else:
            if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
                print(
                    "Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective."
                )

        latent_res_lst = input_dict['latent_res_lst']
        current_cache_type_ids = latent_res_lst['cache_type_ids']
        latent_hidden_states = rearrange(latent_res_lst['noisy_latents'],
                'b c (f p1) (h p2) (w p3) -> b (f h w) (c p1 p2 p3)',
                p1 = self.model_args.patch_size[0],
                p2 = self.model_args.patch_size[1],
                p3 = self.model_args.patch_size[2])
        latent_hidden_states = self.patch_embedding_mlp(latent_hidden_states.to(self.patch_embedding_mlp.weight.dtype))
        text_emb_dtype = self.condition_embedder.text_embedder.linear_1.weight.dtype
        text_hidden_states = self.condition_embedder.text_embedder(latent_res_lst["text_emb"].to(text_emb_dtype)) # B L2 C

        latent_grid_id = latent_res_lst['grid_id']
        # Compute current_frame_ids from latent_grid_id using inverse_dynamic formula (matching training)
        if self.model_args.inverse_dynamic:
            current_frame_ids = (latent_grid_id[0] // self.model_args.frame_chunk_size) * 2
        else:
            current_frame_ids = latent_res_lst['frame_ids']
        rotary_emb = self.rope(latent_grid_id)[None, :, None] # 1 L 1 C
        latent_time_steps = torch.repeat_interleave(latent_res_lst['timesteps'],
                                                     (latent_res_lst['noisy_latents'].shape[-2] // self.model_args.patch_size[1]) * (latent_res_lst['noisy_latents'].shape[-1] // self.model_args.patch_size[2])
                                                     ) # L
        temb, timestep_proj = self.condition_embedder(latent_time_steps, dtype=latent_hidden_states.dtype)
        timestep_proj = timestep_proj.unflatten(1, (6, -1)) # L 6 C

        inner_dim = self.model_args.num_attention_heads * self.model_args.attention_head_dim
        hs_latent = latent_hidden_states
        # No padding needed — flash attention handles via KV cache
        hs_pad = torch.zeros(hs_latent.shape[0], 0, inner_dim, device=hs_latent.device, dtype=hs_latent.dtype)

        self.cache_type_ids_cache = torch.zeros([0]).to(current_cache_type_ids) if self.cache_type_ids_cache is None else self.cache_type_ids_cache
        self.frame_ids_cache = torch.zeros([0]).to(current_frame_ids) if self.frame_ids_cache is None else self.frame_ids_cache
        full_cache_type_ids = torch.cat([self.cache_type_ids_cache, current_cache_type_ids])
        full_frame_ids = torch.cat([self.frame_ids_cache, current_frame_ids])
        if update_cache == 1:
            self.cache_type_ids_cache = full_cache_type_ids
            self.frame_ids_cache = full_frame_ids

        _assert_flash_attn_cache_len(
            self, cache_name, update_cache,
            full_cache_type_ids, current_cache_type_ids,
            "forward_latent_only_flash",
        )

        current_seq_ids = torch.zeros_like(current_cache_type_ids)
        full_seq_ids = torch.zeros_like(full_cache_type_ids)
        encoder_seq_ids = torch.zeros(
            [text_hidden_states.shape[1]], dtype=torch.int, device=hs_latent.device
        )

        self_mask = build_flex_infer_self_mask(
            current_cache_type_ids, full_cache_type_ids,
            current_seq_ids, full_seq_ids,
            current_frame_ids, full_frame_ids,
            device=hs_latent.device,
            action_to_video=self.model_args.action_to_video,
            window_size=(self.model_args.attn_window if self.model_args.attn_window > 0
                         else self.model_args.max_attn_window // 2),
            drop_recent_window_prob=self.model_args.drop_recent_window_prob,
        )
        cross_mask = build_flex_cross_mask(
            query_seq_ids=current_seq_ids,
            key_seq_ids=encoder_seq_ids,
            device=hs_latent.device,
        )

        # Build XSA mask: all tokens are noisy in causal inference, so mark all for orthogonalization.
        xsa_mask = None
        if self.model_args.xsa:
            xsa_mask = torch.ones([latent_hidden_states.shape[1]], device=latent_hidden_states.device)

        for block in self.blocks:
            hs_latent, _ = block(hs_latent, None, hs_pad, text_hidden_states, timestep_proj, None, rotary_emb, update_cache=update_cache, cache_name=cache_name,
                forward_mode='forward_latent_only', xsa_mask=xsa_mask,
                self_mask=self_mask, cross_mask=cross_mask)

        latent_hidden_states = hs_latent
        temb_scale_shift_table = self.scale_shift_table + temb[:, None, ...]
        shift, scale = rearrange(temb_scale_shift_table, 'l n c -> n l c').chunk(2, dim=0)
        shift = shift.to(latent_hidden_states.device)
        scale = scale.to(latent_hidden_states.device)
        latent_hidden_states = (self.norm_out(latent_hidden_states.float()) * (1 + scale) + shift).type_as(latent_hidden_states)

        latent_hidden_states = self.proj_video_out(latent_hidden_states)
        latent_hidden_states = rearrange(latent_hidden_states, 'b l (n c) -> b (l n) c', n=4)

        if USE_PEFT_BACKEND:
            # remove `lora_scale` from each PEFT layer
            unscale_lora_layers(self, lora_scale)

        return latent_hidden_states


    def get_mesh_id(self, f, h, w, t):
        f_idx = torch.arange(f)
        h_idx = torch.arange(h)
        w_idx = torch.arange(w)
        ff, hh, ww = torch.meshgrid(f_idx, h_idx, w_idx, indexing='ij')
        grid_id = torch.cat(
            [
                ff.unsqueeze(0),
                hh.unsqueeze(0),
                ww.unsqueeze(0),
            ],
            dim=0,
        ).flatten(1)
        grid_id = torch.cat([grid_id, torch.full_like(grid_id[:1], t)], dim=0)
        return grid_id

    def forward(
        self,
        input_dict: Optional[Dict[str, Any]],
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        causal_infer: bool = False,
        update_cache=0,
        cache_name = "pos",
        build_mask=False,
        full_type_ids=None,
        mode=None,
        clean_window_cache=False
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        if causal_infer:
            if not mode:
                func = self.causal_infer
            else:
                if mode == 'forward_latent_only':
                    func = self.causal_infer_latent_only
                elif mode == 'forward_action_only':
                    func = self.causal_infer_action_only
                elif mode == 'forward_latent_only_flash':
                    func = self.causal_infer_latent_only_flash
                elif mode == 'forward_action_only_flash':
                    func = self.causal_infer_action_only_flash

            if 'latent_res_lst' in input_dict.keys():
                input_dict['latent_res_lst']['noisy_latents'] = input_dict['latent_res_lst']['noisy_latents'].to(torch.bfloat16)
            if 'action_res_lst' in input_dict.keys():
                input_dict['action_res_lst']['noisy_latents'] = input_dict['action_res_lst']['noisy_latents'].to(torch.bfloat16)
            if 'text_emb' in input_dict.keys():
                input_dict['text_emb'] = input_dict['text_emb'].to(torch.bfloat16)

            return func(
                input_dict,
                return_dict,
                attention_kwargs,
                causal_infer,
                update_cache,
                cache_name,
                build_mask,
                full_type_ids=full_type_ids,
                clean_window_cache=clean_window_cache
            )

        latent_res, action_res = assert_single_unpacked_repwam_training_input(
            input_dict,
            self.model_args.patch_size,
            video_only=self.model_args.video_only,
        )
        latent_res['noisy_latents'] = latent_res['noisy_latents'].to(torch.bfloat16)
        latent_res['latent'] = latent_res['latent'].to(torch.bfloat16)
        if action_res is not None:
            action_res['noisy_latents'] = action_res['noisy_latents'].to(torch.bfloat16)
            action_res['latent'] = action_res['latent'].to(torch.bfloat16)
        if attention_kwargs is not None:
            attention_kwargs = attention_kwargs.copy()
            lora_scale = attention_kwargs.pop("scale", 1.0)
        else:
            lora_scale = 1.0

        if USE_PEFT_BACKEND:
            # weight the lora layers by setting `lora_scale` for each PEFT layer
            scale_lora_layers(self, lora_scale)
        else:
            if attention_kwargs is not None and attention_kwargs.get("scale", None) is not None:
                print(
                    "Passing `scale` via `attention_kwargs` when not using the PEFT backend is ineffective."
                )
        use_action_branch = (
            not self.model_args.video_only
            and action_res is not None
        )
        latent_hidden_states = rearrange(latent_res['noisy_latents'],
                'b c (f p1) (h p2) (w p3) -> b (f h w) (c p1 p2 p3)',
                p1 = self.model_args.patch_size[0],
                p2 = self.model_args.patch_size[1],
                p3 = self.model_args.patch_size[2])
        latent_hidden_states = self.patch_embedding_mlp(latent_hidden_states.to(self.patch_embedding_mlp.weight.dtype))

        ori_latent_hidden_states = rearrange(latent_res['latent'],
                'b c (f p1) (h p2) (w p3) -> b (f h w) (c p1 p2 p3)',
                p1 = self.model_args.patch_size[0],
                p2 = self.model_args.patch_size[1],
                p3 = self.model_args.patch_size[2])
        ori_latent_hidden_states = self.patch_embedding_mlp(ori_latent_hidden_states.to(self.patch_embedding_mlp.weight.dtype))
        if torch.rand(1).item() < self.model_args.classifier_free_guidance_prob_img:
            noise_mask = torch.zeros_like(ori_latent_hidden_states).normal_()
            noise_level = torch.rand_like(noise_mask)
            noise_bound = torch.rand(1).item()
            noise_level = noise_level * noise_bound
            if torch.rand(1).item() < 0.5:
                noise_level = 1. - noise_level
            ori_latent_hidden_states = noise_mask * noise_level + ori_latent_hidden_states * (1 - noise_level)

        inner_dim = self.model_args.num_attention_heads * self.model_args.attention_head_dim
        if use_action_branch:
            action_hidden_states = self.embed_action(action_res['noisy_latents'])

            ori_action_hidden_states = self.embed_action(action_res['latent'])
            if torch.rand(1).item() < self.model_args.classifier_free_guidance_prob_action:
                noise_mask = torch.zeros_like(ori_action_hidden_states).normal_()
                noise_level = torch.rand_like(noise_mask)
                noise_bound = torch.rand(1).item()
                noise_level = noise_level * noise_bound
                if torch.rand(1).item() < 0.5:
                    noise_level = 1. - noise_level
                ori_action_hidden_states = noise_mask * noise_level + ori_action_hidden_states * (1 - noise_level)

        # text_res_lst = input_dict['text_res_lst']
        # text_hidden_states = [rearrange(v['noisy_latents'], 'b c f h w -> b (f h w) c') for v in text_res_lst]
        # text_hidden_states = torch.cat(text_hidden_states, dim=1)
        # text_hidden_states = self.condition_embedder.text_embedder(text_hidden_states)
        text_hidden_states = self.condition_embedder.text_embedder(input_dict["text_emb"].to(self.condition_embedder.text_embedder.linear_1.weight.dtype))

        latent_grid_id = input_dict['latent_grid_id'][0]

        if use_action_branch:
            action_grid_id = input_dict['action_grid_id'][0]
            full_grid_id = torch.cat([latent_grid_id, latent_grid_id, action_grid_id, action_grid_id], dim=1)
        else:
            full_grid_id = torch.cat([latent_grid_id, latent_grid_id], dim=1)

        rotary_emb = self.rope(full_grid_id)[None, :, None]

        spatial_patch_count = (
            (latent_res['noisy_latents'].shape[-2] // self.model_args.patch_size[1])
            * (latent_res['noisy_latents'].shape[-1] // self.model_args.patch_size[2])
        )
        latent_time_steps = torch.repeat_interleave(
            latent_res['timesteps'], spatial_patch_count
        )
        latent_cond_time_steps = torch.repeat_interleave(
            latent_res['cond_timesteps'], spatial_patch_count
        )
        # text_time_steps = [torch.repeat_interleave(v['timesteps'],
        #                                              v['noisy_latents'].shape[-1] * v['noisy_latents'].shape[-2]
        #                                              ) for v in text_res_lst]
        # text_time_steps = torch.cat(text_time_steps)

        # all_time_steps = torch.cat([latent_time_steps,
        #                             torch.zeros_like(latent_time_steps),
        #                             action_time_steps,
        #                             torch.zeros_like(action_time_steps)])
        # temb, timestep_proj = self.condition_embedder(all_time_steps, dtype=latent_hidden_states.dtype)
        # timestep_proj = timestep_proj.unflatten(1, (6, -1))

        # VA mode: dual-stream [noisy | clean]
        temb_latent, timestep_proj_latent = self.condition_embedder(torch.cat([latent_time_steps,
                                                                    latent_cond_time_steps
                                                                 ]), dtype=latent_hidden_states.dtype)
        # Unflatten timestep_proj
        timestep_proj_latent = timestep_proj_latent.unflatten(1, (6, -1))  # (S_v, 6, d)
        if use_action_branch:
            if self.model_args.latent_action:
                # Latent actions already patchified in data loading - no further division
                action_time_steps = torch.repeat_interleave(
                    action_res['timesteps'],
                    action_res['noisy_latents'].shape[-2] * action_res['noisy_latents'].shape[-1],
                )
            else:
                action_time_steps = torch.repeat_interleave(
                    action_res['timesteps'],
                    action_res['noisy_latents'].shape[-1] * action_res['noisy_latents'].shape[-2],
                )
            temb_action, timestep_proj_action = self.condition_embedder_action(torch.cat([action_time_steps,
                                                                     torch.zeros_like(action_time_steps)
                                                                     ]), dtype=latent_hidden_states.dtype)
            timestep_proj_action = timestep_proj_action.unflatten(1, (6, -1))  # (S_a, 6, ad)
        else:
            temb_action = None
            timestep_proj_action = None

        # VA mode: dual-stream [noisy_video | clean_video]
        hs_latent = torch.cat([latent_hidden_states, ori_latent_hidden_states], dim=1)  # (B, S_v*2, d)
        latent_hl = latent_hidden_states.shape[1]
        seq_ids = torch.cat([input_dict['latent_seq_id'], input_dict['latent_seq_id']])
        frame_ids = torch.cat([input_dict['latent_frame_id'], input_dict['latent_frame_id']])
        noise_ids = torch.cat([torch.zeros([latent_hl]), torch.ones([latent_hl])]).to(frame_ids)
        type_ids = torch.zeros([latent_hl * 2]).to(frame_ids)
        # VA mode: action also uses dual-stream [noisy_action | clean_action]
        if use_action_branch:
            hs_action = torch.cat([action_hidden_states, ori_action_hidden_states], dim=1)  # (B, S_a*2, ad)
        if use_action_branch:
            action_hl = action_hidden_states.shape[1]
            seq_ids = torch.cat([seq_ids, input_dict['action_seq_id'], input_dict['action_seq_id']])
            frame_ids = torch.cat([frame_ids, input_dict['action_frame_id'], input_dict['action_frame_id']])
            noise_ids = torch.cat([noise_ids, torch.zeros([action_hl], device=frame_ids.device), torch.ones([action_hl], device=frame_ids.device)]).to(frame_ids)
            type_ids = torch.cat([type_ids, torch.ones([action_hl * 2]).to(frame_ids)])
        else:
            action_hl = 0
        text_cross_seq_id = input_dict['text_cross_seq_id']

        total_length = hs_latent.shape[1] + (hs_action.shape[1] if use_action_branch else 0)
        padded_length = 128 - total_length % 128
        assert padded_length > 0
        # Create padding tensor for flash attention alignment (d-dim zeros)
        hs_pad = torch.zeros(hs_latent.shape[0], padded_length, inner_dim, device=hs_latent.device, dtype=hs_latent.dtype)
        if padded_length > 0:
            rotary_emb = F.pad(rotary_emb, (0, 0, 0, 0, 0, padded_length))
            seq_ids = F.pad(seq_ids, (0, padded_length), value=-1)
            frame_ids = F.pad(frame_ids, (0, padded_length), value=-1)
            noise_ids = F.pad(noise_ids, (0, padded_length), value=-1)
            type_ids = F.pad(type_ids, (0, padded_length), value=-1)

        build_causal_atten_mask_v2(
                    seq_ids,
                    frame_ids,
                    noise_ids,
                    type_ids,
                    window_size=self.model_args.attn_window,
                    max_window_size=self.model_args.max_attn_window,
                    drop_recent_window_prob=self.model_args.drop_recent_window_prob if input_dict['attn_mode'] == 'idm' else 0.0,
                    max_drop_recent_window=self.model_args.max_drop_recent_window,
                    attn_mode='flex',
                    attention_op='TF',
                    device=hs_latent.device,
                    use_magi=False,
                    video_only=self.model_args.video_only,
                    genie_like=self.model_args.genie_like,
                    inverse_dynamic=self.model_args.inverse_dynamic,
                    action_to_video=self.model_args.action_to_video,
                    fdm=input_dict['attn_mode'] == 'fdm',
                )

        build_flex_cross_mask(
            query_seq_ids=seq_ids,
            key_seq_ids=text_cross_seq_id,
            device=hs_latent.device,
        )

        # Build XSA mask: 1 for noisy tokens (should be orthogonalized), 0 for clean tokens (teacher signal).
        # Use noise_ids which correctly reflects the token layout for all modes (VA, IDM-clean, IDM-noisy)
        xsa_mask = None
        xsa_video_mask = None
        xsa_action_mask = None
        if self.model_args.xsa:
            # XSA mask: noisy tokens (noise_id=0) should be 1, clean tokens (noise_id=1) should be 0
            # Invert noise_ids: noisy(0)->1, clean(1)->0
            xsa_mask = (1 - noise_ids).float()
            if use_action_branch:
                # xsa_video_mask: video positions (all tokens before action)
                xsa_video_mask = xsa_mask[:hs_latent.shape[1]]
                # xsa_action_mask: action positions
                xsa_action_mask = xsa_mask[hs_latent.shape[1]:]

        # Block loop with separate tensors
        repa_hidden = None
        enable_repa = self.repa_proj_head is not None
        if use_action_branch and torch.is_grad_enabled() and self.gradient_checkpointing:
            for i, block in enumerate(self.blocks):
                hs_latent, hs_action = self._gradient_checkpointing_func(
                    block, hs_latent, hs_action, hs_pad, text_hidden_states, timestep_proj_latent, timestep_proj_action, rotary_emb,
                    xsa_mask=xsa_mask, xsa_video_mask=xsa_video_mask, xsa_action_mask=xsa_action_mask
                )
                if enable_repa and i == self.repa_align_layer:
                    repa_hidden = hs_latent[:, :latent_hl]
        else:
            if use_action_branch:
                for i, block in enumerate(self.blocks):
                    hs_latent, hs_action = block(hs_latent, hs_action, hs_pad, text_hidden_states, timestep_proj_latent, timestep_proj_action, rotary_emb,
                        xsa_mask=xsa_mask, xsa_video_mask=xsa_video_mask, xsa_action_mask=xsa_action_mask)
                    if enable_repa and i == self.repa_align_layer:
                        repa_hidden = hs_latent[:, :latent_hl]
            else:
                for i, block in enumerate(self.blocks):
                    hs_latent, _ = block(hs_latent, None, hs_pad, text_hidden_states, timestep_proj_latent, None, rotary_emb,
                        forward_mode='forward_latent_only', xsa_mask=xsa_mask, xsa_video_mask=xsa_video_mask, xsa_action_mask=xsa_action_mask)
                    if enable_repa and i == self.repa_align_layer:
                        repa_hidden = hs_latent[:, :latent_hl]

        # Split latent back: [noisy, ori] → take noisy
        latent_hidden_states = hs_latent[:, :latent_hl]
        if use_action_branch:
            action_hidden_states = hs_action[:, :action_hl]
        else:
            action_hidden_states = None

        # Output norm and projection (each at native dim)
        temb_scale_shift_table = self.scale_shift_table + temb_latent[:latent_hl, None, ...]
        shift, scale = rearrange(temb_scale_shift_table, 'l n c -> n l c').chunk(2, dim=0)
        shift = shift.to(hs_latent.device)
        scale = scale.to(hs_latent.device)
        latent_hidden_states = (self.norm_out(latent_hidden_states.float()) * (1 + scale) + shift).type_as(hs_latent)


        latent_hidden_states = self.proj_video_out(latent_hidden_states)
        if use_action_branch:
            temb_scale_shift_table_action = self.scale_shift_table_action + temb_action[:action_hl, None, ...]
            shift, scale = rearrange(temb_scale_shift_table_action, 'l n c -> n l c').chunk(2, dim=0)
            shift = shift.to(hs_latent.device)
            scale = scale.to(hs_latent.device)
            action_hidden_states = (self.action_norm_out(action_hidden_states.float()) * (1 + scale) + shift).type_as(hs_latent)
            action_hidden_states = self.proj_action_out(action_hidden_states)
        # action_hidden_states = self.action_proj_out1(action_hidden_states)
        # action_hidden_states = self.action_proj_norm_out(action_hidden_states)
        # action_hidden_states = self.action_proj_out2(action_hidden_states)
        # text_hidden_states = self.text_proj_out(text_hidden_states)
        latent_hidden_states = rearrange(latent_hidden_states, '1 l (n c) -> 1 (l n) c', n=4)

        # RePA: project intermediate features through MLP head
        repa_projected = None
        if repa_hidden is not None and self.repa_proj_head is not None:
            # logger.info(
            #     f"[RePA] DiT intermediate features (layer {self.repa_align_layer}): {repa_hidden.shape}, "
            #     f"latent_hl={latent_hl}"
            # )
            repa_projected = self.repa_proj_head(repa_hidden)
            # logger.info(f"[RePA] projected features: {repa_projected.shape}")

        if USE_PEFT_BACKEND:
            # remove `lora_scale` from each PEFT layer
            unscale_lora_layers(self, lora_scale)

        if not return_dict:
            if repa_projected is not None:
                return (latent_hidden_states, action_hidden_states, repa_projected)
            return (latent_hidden_states, action_hidden_states)

        return Transformer2DModelOutput(sample=(latent_hidden_states, action_hidden_states))
