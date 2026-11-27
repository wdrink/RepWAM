# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
"""Flat RepViTok implementation used by LingBot-VA and RepWAM."""
from __future__ import annotations
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from functools import partial
from typing import Any, Dict, List, Optional, Tuple, Union
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers.norm_act import _create_act
from timm.models._manipulate import checkpoint_seq, named_apply
from timm.models.layers import DropPath as TimmDropPath, create_conv2d, get_norm_act_layer, make_divisible
from torch.utils.checkpoint import checkpoint

__all__ = ["Config", "RepViTok"]


# -----------------------------------------------------------------------------
# Projection and quantization layers
# -----------------------------------------------------------------------------

class PlainAttention(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, num_heads: int, is_causal: bool = False):
        super().__init__()
        if in_dim > out_dim:
            self.head_dim = in_dim // num_heads
            self.qkv = nn.Linear(in_dim, in_dim * 3, bias=False)
            self.q_bias = nn.Parameter(torch.zeros(in_dim))
            self.v_bias = nn.Parameter(torch.zeros(in_dim))
            self.register_buffer("zero_k_bias", torch.zeros(in_dim))
        else:
            self.head_dim = out_dim // num_heads
            self.qkv = nn.Linear(in_dim, out_dim * 3, bias=False)
            self.q_bias = nn.Parameter(torch.zeros(out_dim))
            self.v_bias = nn.Parameter(torch.zeros(out_dim))
            self.register_buffer("zero_k_bias", torch.zeros(out_dim))

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.scale = self.head_dim ** -0.5
        self.proj = nn.Linear(out_dim, out_dim)
        self.is_causal = is_causal

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, num_tokens, _ = x.shape
        qkv = F.linear(
            input=x,
            weight=self.qkv.weight,
            bias=torch.cat((self.q_bias, self.zero_k_bias, self.v_bias)),
        )
        q, k, v = qkv.reshape(batch_size, num_tokens, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)

        if attn_mask is not None:
            x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        else:
            x = F.scaled_dot_product_attention(q, k, v, is_causal=self.is_causal)

        if self.in_dim > self.out_dim:
            x = torch.mean(x, dim=1)
            if self.in_dim // self.num_heads != self.out_dim:
                x = F.adaptive_avg_pool1d(x, self.out_dim)
        else:
            x = x.transpose(1, 2).reshape(batch_size, num_tokens, -1)
        x = self.proj(x)
        return x


class GeGluMlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int):
        super().__init__()
        self.norm = nn.LayerNorm(in_features, eps=1e-6)
        self.act = nn.GELU(approximate="tanh")
        self.w0 = nn.Linear(in_features, hidden_features)
        self.w1 = nn.Linear(in_features, hidden_features)
        self.w2 = nn.Linear(hidden_features, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # target_dtype = self.norm.weight.dtype
        # if x.dtype != target_dtype:
        #     x = x.to(target_dtype)
        x = self.norm(x)
        x = self.act(self.w0(x)) * self.w1(x)
        x = self.w2(x)
        return x


class AttnProjection(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_heads: int,
        norm_layer: type[nn.Module] = nn.LayerNorm,
        mlp_ratio: int = 2,
        is_causal: bool = False,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.norm1 = norm_layer(in_dim)
        self.attn = PlainAttention(in_dim, out_dim, num_heads, is_causal=is_causal)
        self.proj = nn.Linear(in_dim, out_dim)
        self.norm3 = norm_layer(in_dim)

        self.norm2 = norm_layer(out_dim)
        hidden_dim = int(out_dim * mlp_ratio)
        self.mlp = GeGluMlp(in_features=out_dim, hidden_features=hidden_dim)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        target_dtype = self.norm1.weight.dtype
        if x.dtype != target_dtype:
            x = x.to(target_dtype)
        x = self.proj(self.norm3(x)) + self.attn(self.norm1(x), attn_mask=attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class LNQuantizer(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.width = int(width)
        self.norm = nn.LayerNorm(self.width)

    def init_vocab(self, eini: float) -> None:
        del eini

    def forward(self, features: torch.Tensor, stochastic: bool = False):
        del stochastic
        target_dtype = self.norm.weight.dtype
        if features.dtype != target_dtype:
            features = features.to(target_dtype)
        out = self.norm(features)

        zero = out.new_zeros(())
        usage = out.new_full((), 100.0)
        entropy = out.new_zeros(())
        indices = None
        return out, zero, zero, zero, usage, entropy, indices


# -----------------------------------------------------------------------------
# 3-D rotary position embeddings
# -----------------------------------------------------------------------------

def _build_freqs_1d(
    positions: torch.Tensor, dim: int, theta: float = 10000.0,
) -> torch.Tensor:
    """Compute rotary angles for one axis.

    Args:
        positions: (N,) integer position indices.
        dim: number of head_dim dimensions allocated to this axis (must be even).
        theta: base frequency.

    Returns:
        (N, dim // 2) angle values.
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32) / dim))
    return positions.float().unsqueeze(1) * freqs.unsqueeze(0)  # (N, dim // 2)


def build_rope_3d(
    grid: Tuple[int, int, int],
    head_dim: int,
    theta_t: float = 10000.0,
    theta_h: float = 10000.0,
    theta_w: float = 10000.0,
    device: torch.device = None,
) -> torch.Tensor:
    """Build a 3-D RoPE frequency table.

    Args:
        grid: (T_tok, H_tok, W_tok) token grid shape.
        head_dim: per-head dimension (must be even).
        theta_t, theta_h, theta_w: base frequencies for each axis.
        device: target device.

    Returns:
        (T_tok * H_tok * W_tok, head_dim // 2) angle values.
    """
    T, H, W = grid
    N = T * H * W

    # Auto-split head_dim across 3 axes (all portions must be even).
    # Temporal gets ~25 %, spatial H and W split the rest evenly.
    dim_t = max(2, head_dim // 4 // 2 * 2)
    dim_remaining = head_dim - dim_t
    dim_h = dim_remaining // 2 // 2 * 2
    dim_w = head_dim - dim_t - dim_h
    if dim_w % 2 != 0:
        dim_h -= 2
        dim_w += 2

    # Position indices — (N,) each.
    t_pos = torch.arange(T, device=device).view(T, 1, 1).expand(T, H, W).reshape(N)
    h_pos = torch.arange(H, device=device).view(1, H, 1).expand(T, H, W).reshape(N)
    w_pos = torch.arange(W, device=device).view(1, 1, W).expand(T, H, W).reshape(N)

    freqs_t = _build_freqs_1d(t_pos, dim_t, theta_t)  # (N, dim_t // 2)
    freqs_h = _build_freqs_1d(h_pos, dim_h, theta_h)  # (N, dim_h // 2)
    freqs_w = _build_freqs_1d(w_pos, dim_w, theta_w)  # (N, dim_w // 2)

    return torch.cat([freqs_t, freqs_h, freqs_w], dim=-1)  # (N, head_dim // 2)


def apply_rope(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding to q or k.

    Args:
        x: (B, num_heads, N, head_dim) query or key tensor.
        freqs: (N, head_dim // 2) precomputed angle values.

    Returns:
        Tensor of same shape as *x* with rotary encoding applied.
    """
    cos_ = freqs.cos().unsqueeze(0).unsqueeze(0).to(x.dtype)  # (1, 1, N, D//2)
    sin_ = freqs.sin().unsqueeze(0).unsqueeze(0).to(x.dtype)

    x1 = x[..., 0::2]  # (B, H, N, D//2)
    x2 = x[..., 1::2]

    o1 = x1 * cos_ - x2 * sin_
    o2 = x1 * sin_ + x2 * cos_

    return torch.stack([o1, o2], dim=-1).flatten(-2)


# -----------------------------------------------------------------------------
# ViT encoder
# -----------------------------------------------------------------------------

@dataclass
class PlainViTConfig:
    hidden_size: int = 768
    intermediate_size: int = 3072
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    num_channels: int = 3
    image_size: int = 224
    patch_size: int = 16
    layer_norm_eps: float = 1e-6
    attention_dropout: float = 0.0
    drop_path_rate: float = 0.0
    model_type: str = 'image'  # 'image' (2D only), 'shared' (3D for all), 'separate' (2D image + 3D video)
    fpn_indices: Optional[List[int]] = None  # block indices to fuse, e.g. [3, 6, 9]; None = disabled

    temporal_kernel_size: int = 1  # CausalConv3d temporal kernel (1 = frame-independent)
    temporal_stride: int = 1       # temporal downsampling factor
    temporal_pos_embed: bool = False  # learned per-frame temporal embedding
    max_temporal_tokens: int = 16    # size of temporal embedding table
    use_rope: bool = False            # 3D Rotary Position Embedding
    rope_theta: float = 10000.0      # RoPE base frequency


# Standard ViT model sizes (patch_size=16, following the original ViT paper)
_SIZE_CONFIGS = {
    'tiny':  dict(hidden_size=192,  intermediate_size=768,   num_attention_heads=3,  num_hidden_layers=12),
    'small': dict(hidden_size=384,  intermediate_size=1536,  num_attention_heads=6,  num_hidden_layers=12),
    'base':  dict(hidden_size=768,  intermediate_size=3072,  num_attention_heads=12, num_hidden_layers=12),
    'large': dict(hidden_size=1024, intermediate_size=4096,  num_attention_heads=16, num_hidden_layers=24),
}


def vit_config(size: str, **kwargs) -> PlainViTConfig:
    """Return a PlainViTConfig for the given size string.

    Any extra kwargs override the defaults (e.g. patch_size=8, drop_path_rate=0.1).
    """
    if size not in _SIZE_CONFIGS:
        raise ValueError(f'Unknown encoder size "{size}". Choose from: {list(_SIZE_CONFIGS)}')
    return PlainViTConfig(**{**_SIZE_CONFIGS[size], **kwargs})


# ---------------------------------------------------------------------------
# Stochastic Depth (RepViTokDropPath)
# ---------------------------------------------------------------------------

def drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    # Per-sample mask; broadcasts over spatial/sequence dimensions
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep_prob) / keep_prob
    return x * mask


class RepViTokDropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return drop_path(x, self.drop_prob, self.training)


class CausalConv3d(nn.Module):
    """Conv3d with causal (left-only) padding on the temporal axis.

    Temporal axis is padded with (kt - 1) zeros on the left, so output token j
    only depends on input frames <= j * stride_t.

    Spatial axes use no padding here.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int, int],  # (kt, kh, kw)
        stride: Tuple[int, int, int],       # (st, sh, sw)
        bias: bool = True,
    ):
        super().__init__()
        kt = kernel_size[0]
        self.kernel_size = kernel_size
        self.stride = stride
        self.time_pad = kt - 1

        self.conv = nn.Conv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T, H, W)
        if self.time_pad > 0:
            # Replicate the first frame
            x = torch.cat([x[:, :, :1].expand(-1, -1, self.time_pad, -1, -1), x], dim=2)
        return self.conv(x)


def make_temporal_causal_mask(
    T_tok: int,
    N_spatial: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    """Build a block-causal **boolean** mask of shape (T_tok*N_spatial, T_tok*N_spatial).

    Tokens are assumed to be flattened in time-major order:
        [frame0 spatial tokens][frame1 spatial tokens]...

    Returns:
        None if T_tok == 1
        else **bool** attention mask (True = attend, False = blocked).
        Using bool instead of float saves 4x GPU memory — critical for
        large videos where the N×N float mask would OOM.
        ``F.scaled_dot_product_attention`` natively handles bool masks.
    """
    if T_tok == 1:
        return None

    N = T_tok * N_spatial
    t_row = torch.arange(N, device=device) // N_spatial
    t_col = torch.arange(N, device=device) // N_spatial

    # Bool mask: True = allowed, False = blocked.  ~5.7 GiB vs ~22.7 GiB for float at N≈78k.
    return t_col.unsqueeze(0) <= t_row.unsqueeze(1)


class PatchEmbed(nn.Module):
    """Causal 3D patch embedding for images and videos.

    Input:
        image: (B, C, H, W)
        video: (B, C, T, H, W)

    Output:
        image -> (B, H_tok * W_tok, hidden_size)
        video -> (B, T_tok * H_tok * W_tok, hidden_size)
    """

    def __init__(self, config):
        super().__init__()

        p = config.patch_size
        kt = getattr(config, "temporal_kernel_size", 1)
        t_s = getattr(config, "temporal_stride", 1)

        self.patch_size = p
        self.temporal_stride = t_s
        self.temporal_kernel_size = kt
        self.model_type = getattr(config, 'model_type', 'shared')
        self.num_channels = config.num_channels
        self.hidden_size = config.hidden_size

        self.num_patches = (config.image_size // p) ** 2

        if self.model_type == 'image':
            self.proj = nn.Conv2d(
                config.num_channels, config.hidden_size,
                kernel_size=(p, p), stride=(p, p), bias=True,
            )
        elif self.model_type == 'shared':
            self.proj = CausalConv3d(
                in_channels=config.num_channels,
                out_channels=config.hidden_size,
                kernel_size=(kt, p, p),
                stride=(t_s, p, p),
                bias=True,
            )
        elif self.model_type == 'separate':
            self.proj_image = nn.Conv2d(
                config.num_channels, config.hidden_size,
                kernel_size=(p, p), stride=(p, p), bias=True,
            )
            self.proj_video = CausalConv3d(
                in_channels=config.num_channels,
                out_channels=config.hidden_size,
                kernel_size=(kt, p, p),
                stride=(t_s, p, p),
                bias=True,
            )
        else:
            raise ValueError(f'Unknown model_type: {self.model_type}')

        self.position_embedding = nn.Embedding(self.num_patches, config.hidden_size)
        self.register_buffer(
            "position_ids",
            torch.arange(self.num_patches).unsqueeze(0),
            persistent=False,
        )

        if getattr(config, "temporal_pos_embed", False):
            max_t = getattr(config, "max_temporal_tokens", 16)
            self.temporal_embedding = nn.Embedding(max_t, config.hidden_size)
        else:
            self.temporal_embedding = None

    def _interpolate_pos_encoding(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """Interpolate spatial position embeddings for variable resolution."""
        num_positions = self.position_ids.shape[1]
        new_h = H // self.patch_size
        new_w = W // self.patch_size

        if x.shape[1] == num_positions and new_h * new_w == num_positions:
            return self.position_embedding(self.position_ids)

        dim = x.shape[-1]
        grid = int(num_positions ** 0.5)
        pos = self.position_embedding.weight
        pos = pos.reshape(1, grid, grid, dim).permute(0, 3, 1, 2)  # (1, D, Gh, Gw)
        pos = F.interpolate(
            pos.float(),
            size=(new_h, new_w),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        pos = pos.to(dtype=x.dtype).permute(0, 2, 3, 1).reshape(1, new_h * new_w, dim)
        return pos

    def _check_input_size(self, pixel_values: torch.Tensor) -> None:
        if pixel_values.ndim not in (4, 5):
            raise ValueError(
                f"PatchEmbed expects 4D image or 5D video tensor, got shape {tuple(pixel_values.shape)}"
            )

        if pixel_values.ndim == 4:
            _, _, H, W = pixel_values.shape
        else:
            _, _, _, H, W = pixel_values.shape

        if H % self.patch_size != 0 or W % self.patch_size != 0:
            raise ValueError(
                f"Input spatial size (H={H}, W={W}) must be divisible by patch_size={self.patch_size}"
            )

    def forward(
        self,
        pixel_values: torch.Tensor,
        interpolate_pos_encoding: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            pixel_values:
                image -> (B, C, H, W)
                video -> (B, C, T, H, W)

        Returns:
            tokens:
                image -> (B, H_tok * W_tok, D)
                video -> (B, T_tok * H_tok * W_tok, D)
        """
        self._check_input_size(pixel_values)

        p = self.patch_size
        t_s = self.temporal_stride

        is_video = pixel_values.ndim == 5
        if not is_video:
            pixel_values = pixel_values.unsqueeze(2)  # (B, C, H, W) → (B, C, 1, H, W)

        B, C, T, H, W = pixel_values.shape
        H_tok = H // p
        W_tok = W // p
        N_spatial = H_tok * W_tok

        if self.model_type == 'image':
            # Frame-by-frame Conv2d: no temporal compression, T_tok = T
            T_tok = T
            frames = pixel_values.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
            x = self.proj(frames)  # (B*T, D, H_tok, W_tok)
            x = x.permute(0, 2, 3, 1).reshape(B * T_tok, N_spatial, self.hidden_size)
        elif self.model_type == 'shared':
            feat = self.proj(pixel_values)  # CausalConv3d: (B, D, T_tok, H_tok, W_tok)
            T_tok = feat.shape[2]
            x = feat.permute(0, 2, 3, 4, 1).reshape(B * T_tok, N_spatial, self.hidden_size)
        elif self.model_type == 'separate':
            if not is_video:
                x_2d = pixel_values[:, :, 0]  # (B, C, H, W)
                x_2d = self.proj_image(x_2d)  # (B, D, H_tok, W_tok)
                T_tok = 1
                x = x_2d.permute(0, 2, 3, 1).reshape(B, N_spatial, self.hidden_size)
            else:
                feat = self.proj_video(pixel_values)  # CausalConv3d
                T_tok = feat.shape[2]
                x = feat.permute(0, 2, 3, 4, 1).reshape(B * T_tok, N_spatial, self.hidden_size)
        else:
            raise ValueError(f'Unknown model_type: {self.model_type}')

        # Spatial position embedding, applied frame-by-frame.
        if interpolate_pos_encoding:
            x = x + self._interpolate_pos_encoding(x, H, W)
        else:
            if N_spatial != self.num_patches:
                # For variable resolution without interpolation, this would mismatch.
                raise ValueError(
                    f"Number of spatial patches ({N_spatial}) != trained num_patches ({self.num_patches}). "
                    f"Set interpolate_pos_encoding=True for variable-resolution inputs."
                )
            x = x + self.position_embedding(self.position_ids)

        # Temporal position embedding.
        if self.temporal_embedding is not None:
            t_ids = torch.arange(T_tok, device=x.device)
            t_ids = t_ids.clamp(max=self.temporal_embedding.num_embeddings - 1)
            t_emb = self.temporal_embedding(t_ids)              # (T_tok, D)
            t_emb = t_emb.repeat(B, 1).unsqueeze(1)                # (B*T_tok, 1, D)
            x = x + t_emb

        # Flatten as time-major tokens:
        # [frame0 spatial tokens][frame1 spatial tokens]...
        x = x.reshape(B, T_tok * N_spatial, self.hidden_size)
        return x

# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------

class Attention(nn.Module):
    """Multi-head self-attention using torch's fused scaled_dot_product_attention."""

    def __init__(self, config: PlainViTConfig):
        super().__init__()
        assert config.hidden_size % config.num_attention_heads == 0
        self.num_heads = config.num_attention_heads
        self.head_dim = config.hidden_size // config.num_attention_heads
        self.attn_drop = config.attention_dropout

        self.qkv = nn.Linear(config.hidden_size, config.hidden_size * 3, bias=True)
        self.proj = nn.Linear(config.hidden_size, config.hidden_size, bias=True)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None,
                rope_freqs: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)                                   # each (B, H, N, head_dim)
        if rope_freqs is not None:
            q = apply_rope(q, rope_freqs)
            k = apply_rope(k, rope_freqs)
        x = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.attn_drop if self.training else 0.0
        )
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


# ---------------------------------------------------------------------------
# MLP
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    """Position-wise feed-forward: Linear -> GELU -> Linear."""

    def __init__(self, config: PlainViTConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


# ---------------------------------------------------------------------------
# Transformer Block
# ---------------------------------------------------------------------------

class Block(nn.Module):
    """Pre-norm ViT block: LN → Attn → residual (+droppath) → LN → MLP → residual (+droppath)."""

    def __init__(self, config: PlainViTConfig, drop_path_rate: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.attn = Attention(config)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = MLP(config)
        self.drop_path = RepViTokDropPath(drop_path_rate) if drop_path_rate > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None,
                rope_freqs: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), attn_mask=attn_mask, rope_freqs=rope_freqs))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

class PlainViTEncoder(nn.Module):
    """Randomly-initialised plain ViT encoder.

    Forward interface mirrors SiglipVisionModel / CustomSiglipEncoder so
    vqvae.py needs no changes beyond swapping the encoder object.

    hidden_states indexing:
        index 0  : output of block 0
        index 1  : output of block 1
        ...
        index N-1: output of block N-1  (= last_hidden_state, before final norm)
    So [-2] gives the penultimate block output, matching the SigLIP convention.
    """

    def __init__(self, config: PlainViTConfig):
        super().__init__()
        self.config = config
        self.patch_embed = PatchEmbed(config)

        # Linearly-increasing stochastic depth schedule (timm convention)
        dpr = [x.item() for x in torch.linspace(0, config.drop_path_rate, config.num_hidden_layers)]
        self.blocks = nn.ModuleList([
            Block(config, drop_path_rate=dpr[i]) for i in range(config.num_hidden_layers)
        ])
        self._grad_ckpt = False

        # FPN: fuse intermediate block outputs into the final features.
        # Negative indices are resolved relative to num_hidden_layers.
        if config.fpn_indices is not None:
            n = config.num_hidden_layers
            self.fpn_indices = sorted(set(i % n for i in config.fpn_indices))
            print(f'Using FPN with block indices: {self.fpn_indices}')
            self.fpn_projs = nn.ModuleList([
                nn.Linear(config.hidden_size, config.hidden_size, bias=True)
                for _ in self.fpn_indices
            ])
            # Zero-init so FPN adds nothing at the start of training
            for proj in self.fpn_projs:
                nn.init.zeros_(proj.weight)
                nn.init.zeros_(proj.bias)
            self.fpn_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        else:
            self.fpn_indices = None
            self.fpn_projs = None
            self.fpn_norm = None

    def set_grad_checkpointing(self, enable: bool = True):
        self._grad_ckpt = enable

    def forward(
        self,
        pixel_values: torch.Tensor,
        interpolate_pos_encoding: bool = False,
        grid: Optional[tuple] = None,
        causal: bool = True,
        **kwargs,
    ):
        x = self.patch_embed(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding)

        # Build block-causal mask for video (T_tok > 1); None for images / non-causal.
        if grid is not None:
            T_tok = grid[0]
            N_spatial = grid[1] * grid[2]
        else:
            p  = self.config.patch_size
            t_s = getattr(self.config, 'temporal_stride', 1)
            if pixel_values.ndim == 5:
                _, _, T, H, W = pixel_values.shape
            else:
                T = 1
                _, _, H, W = pixel_values.shape
            T_tok     = -(-T // t_s)  # ceil div
            N_spatial = (H // p) * (W // p)
        attn_mask = make_temporal_causal_mask(T_tok, N_spatial, x.device, x.dtype) if causal else None

        # 3D RoPE: compute per-token (t, h, w) rotary frequencies.
        rope_freqs = None
        if getattr(self.config, 'use_rope', False):
            H_tok = grid[1] if grid is not None else (H // self.config.patch_size)
            W_tok = grid[2] if grid is not None else (W // self.config.patch_size)
            rope_freqs = build_rope_3d(
                grid=(T_tok, H_tok, W_tok),
                head_dim=self.config.hidden_size // self.config.num_attention_heads,
                theta_t=self.config.rope_theta, theta_h=self.config.rope_theta,
                theta_w=self.config.rope_theta, device=x.device,
            ).to(x.dtype)

        hidden_list = []
        fpn_cache = {}
        for i, block in enumerate(self.blocks):
            if self._grad_ckpt and self.training:
                x = checkpoint(block, x, attn_mask, rope_freqs, use_reentrant=False)
            else:
                x = block(x, attn_mask=attn_mask, rope_freqs=rope_freqs)

            hidden_list.append(x)
            if self.fpn_indices is not None and i in self.fpn_indices:
                fpn_cache[i] = x

        if self.fpn_indices is not None:
            fused = x
            for idx, proj in zip(self.fpn_indices, self.fpn_projs):
                fused = fused + proj(fpn_cache[idx])
            features = self.fpn_norm(fused)
        else:
            features = x

        return {'features': features, 'hidden_states': hidden_list}


# -----------------------------------------------------------------------------
# ViT decoder
# -----------------------------------------------------------------------------

SUPPORTED_MODELS = [
    'vit_tiny_patch16_224',
    'vit_small_patch16_224',
    'vit_base_patch16_224',
    'vit_large_patch16_224',
    'vit_huge_patch14_224',
]

# (transformer_embed_dim, mid_dim, small_dim) for the CNN unpatchify stages.
CNN_UNPATCHIFY_DIMS = {
    'vit_tiny_patch16_224':   (192, 64, 32),
    'vit_small_patch16_224':  (384, 128, 64),
    'vit_base_patch16_224':   (768, 256, 128),
    'vit_large_patch16_224':  (1024, 320, 160),
    'vit_huge_patch14_224':   (1280, 384, 192),
}


# --------------------------------------------------------------------------
# CNN unpatchify building blocks (mirrored from vitamin.py)
# --------------------------------------------------------------------------

class ChannelLastLayerNorm(nn.Module):
    """LayerNorm for Conv3d outputs that operates on channel dimension.

    Conv3d outputs (N, C, D, H, W) are permuted to (N, D, H, W, C),
    normalized, then permuted back. This is equivalent to LayerNorm and
    avoids GroupNorm's per-group statistics that can cause temporal artifacts.
    """
    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x):
        # x: (N, C, D, H, W)
        x = x.permute(0, 2, 3, 4, 1)  # (N, D, H, W, C)
        x = self.norm(x)
        x = x.permute(0, 4, 1, 2, 3)  # (N, C, D, H, W)
        return x


def _init_conv(module, name, scheme=''):
    if isinstance(module, nn.Conv2d):
        fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
        fan_out //= module.groups
        nn.init.normal_(module.weight, 0, math.sqrt(2.0 / fan_out))
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class Upsample2d(nn.Module):
    """Nearest-neighbor 2x upsample followed by a 3x3 conv."""

    def __init__(self, dim, dim_out):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim_out, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        x = self.conv(x)
        return x


class InvMbConvLNBlock(nn.Module):
    """Inverted MobileConv block with optional 2x upsampling.

    Pre-Norm Conv Block: 1x1 expand -> (upsample) -> kxk depthwise -> 1x1 project,
    with residual shortcut. When stride=2 the block upsamples 2x.
    """

    def __init__(
        self,
        in_chs: int,
        out_chs: int,
        stride: int = 1,
        drop_path: float = 0.,
        kernel_size: int = 3,
        norm_layer: str = 'layernorm2d',
        norm_eps: float = 1e-6,
        act_layer: str = 'gelu',
        expand_ratio: float = 4.0,
    ):
        super().__init__()
        self.stride, self.in_chs, self.out_chs = stride, in_chs, out_chs
        mid_chs = make_divisible(out_chs * expand_ratio)
        prenorm_act_layer = partial(get_norm_act_layer(norm_layer, act_layer), eps=norm_eps)

        if stride == 2:
            self.shortcut = Upsample2d(in_chs, out_chs)
        elif in_chs != out_chs:
            self.shortcut = nn.Conv2d(in_chs, out_chs, 1, bias=True)
        else:
            self.shortcut = nn.Identity()

        self.pre_norm = prenorm_act_layer(in_chs, apply_act=False)

        self.conv1_1x1 = create_conv2d(in_chs, mid_chs, 1, stride=1, bias=True)
        self.act1 = _create_act(act_layer, inplace=True)
        self.act2 = _create_act(act_layer, inplace=True)

        self.up = Upsample2d(mid_chs, mid_chs) if stride == 2 else nn.Identity()
        self.conv2_kxk = create_conv2d(mid_chs, mid_chs, kernel_size, stride=1, dilation=1, groups=mid_chs, bias=True)
        self.conv3_1x1 = create_conv2d(mid_chs, out_chs, 1, bias=True)
        self.drop_path = TimmDropPath(drop_path) if drop_path > 0. else nn.Identity()

    def init_weights(self, scheme=''):
        named_apply(partial(_init_conv, scheme=scheme), self)

    def forward(self, x):
        shortcut = self.shortcut(x)
        x = self.pre_norm(x)

        x = self.conv1_1x1(x)
        x = self.act1(x)
        x = self.up(x)

        x = self.conv2_kxk(x)
        x = self.act2(x)

        x = self.conv3_1x1(x)
        x = self.drop_path(x) + shortcut

        return x


class InvStem(nn.Module):
    """Final upsampling stage: Upsample2d -> norm+act -> 3x3 conv to output channels."""

    def __init__(
        self,
        in_chs: int,
        out_chs: int,
        act_layer: str = 'gelu',
        norm_layer: str = 'layernorm2d',
        norm_eps: float = 1e-6,
        bias: bool = True,
    ):
        super().__init__()
        self.grad_checkpointing = False
        norm_act_layer = partial(get_norm_act_layer(norm_layer, act_layer), eps=norm_eps)
        self.out_chs = out_chs
        self.conv1 = Upsample2d(in_chs, in_chs)
        self.norm1 = norm_act_layer(in_chs)
        self.conv2 = create_conv2d(in_chs, out_chs, 3, stride=1, bias=bias)
        named_apply(_init_conv, self)

    def forward(self, x):
        if self.grad_checkpointing:
            x = checkpoint(self.conv1, x)
            x = self.norm1(x)
            x = checkpoint(self.conv2, x)
        else:
            x = self.conv1(x)
            x = self.norm1(x)
            x = self.conv2(x)
        return x


class CNNUnpatchify(nn.Module):
    """ViTamin-style progressive CNN upsampler (4 stages, 16x total).

    Stage 1: Upsample2d                             (2x, channel reduction)
    Stage 2: InvMbConvLNBlock x depths[0]            (2x via first block)
    Stage 3: InvMbConvLNBlock x depths[1]            (2x via first block, channel reduction)
    Stage 4: InvStem                                 (2x, output to RGB)

    Args:
        embed_dim:    input channel dimension (from transformer output).
        mid_dim:      channel dim after stage 1 (used through stage 2).
        small_dim:    channel dim after stage 3 (input to InvStem).
        out_channels: number of output image channels.
        depths:       number of InvMbConvLNBlock in stage 2 and stage 3.
    """

    def __init__(
        self,
        embed_dim: int,
        mid_dim: int,
        small_dim: int,
        out_channels: int = 3,
        depths: tuple = (4, 2),
    ):
        super().__init__()
        self.up_conv1 = Upsample2d(embed_dim, mid_dim)
        self.up_conv2 = nn.Sequential(*[
            InvMbConvLNBlock(
                in_chs=mid_dim,
                out_chs=mid_dim,
                stride=2 if d == 0 else 1)
            for d in range(depths[0])])
        self.up_conv3 = nn.Sequential(*[
            InvMbConvLNBlock(
                in_chs=mid_dim if d == 0 else small_dim,
                out_chs=small_dim,
                stride=2 if d == 0 else 1)
            for d in range(depths[1])])
        self.up_conv4 = InvStem(in_chs=small_dim, out_chs=out_channels)

    def forward(self, x):
        x = self.up_conv1(x)
        x = self.up_conv2(x)
        x = self.up_conv3(x)
        x = self.up_conv4(x)
        return x


class CNNUnpatchify3d(nn.Module):
    """Progressive 3D CNN unpatchify with learned 2x upsampling stages.

    Replaces ConvTranspose3d (large stride) with stacked 2x upsampling stages
    to eliminate checkerboard artifacts in video reconstruction.

    Architecture for patch_size=16, temporal_stride=4 (total 1024x):
        Stage 1: Conv3d proj + multiple 2x spatial upsample stages
        Stage 2: Interleaved spatial/temporal upsample stages
        Stage 3: Final projection to RGB

    Each 2x stage: nearest-neighbor upsample + 3x3x3 conv + activation
    """

    def __init__(
        self,
        embed_dim: int,
        out_channels: int = 3,
        temporal_stride: int = 4,
        patch_size: int = 16,
        stage_dims: tuple = (256, 128, 64),
    ):
        super().__init__()
        self.temporal_stride = temporal_stride
        self.patch_size = patch_size

        # Calculate number of 2x stages needed
        self.t_stages = int(math.log2(temporal_stride)) if temporal_stride > 1 else 0
        self.s_stages = int(math.log2(patch_size)) if patch_size > 1 else 0  # spatial is 2D, so this is per-dim

        # Initial projection
        self.proj = nn.Conv3d(embed_dim, stage_dims[0], kernel_size=1)

        # Build progressive upsampling stages
        # Strategy: alternate spatial and temporal upsampling
        # For 16x16 spatial + 4x temporal: ~8 stages total
        stages = []
        in_ch = stage_dims[0]

        # Stage 1: Pure spatial upsampling (2x2 per stage, 4 stages for 16x)
        for i in range(min(2, self.s_stages)):
            out_ch = stage_dims[1] if i == 1 else in_ch
            stages.append(self._make_upsample_stage(in_ch, out_ch, spatial=True))
            in_ch = out_ch

        # Stage 2: Mix of spatial and temporal
        for i in range(self.t_stages):
            # Temporal upsample
            stages.append(self._make_upsample_stage(in_ch, in_ch, temporal=True))
            # Spatial upsample (if still needed)
            if self.s_stages > 2 + i:
                out_ch = stage_dims[2] if len(stages) > 4 else in_ch
                stages.append(self._make_upsample_stage(in_ch, out_ch, spatial=True))
                in_ch = out_ch

        # Remaining spatial stages
        remaining_s = self.s_stages - 2 - self.t_stages
        for i in range(max(0, remaining_s)):
            out_ch = stage_dims[2] if i == 0 and in_ch != stage_dims[2] else in_ch
            stages.append(self._make_upsample_stage(in_ch, out_ch, spatial=True))
            in_ch = out_ch

        self.stages = nn.ModuleList(stages)

        # Final output projection with replication padding
        self.final_conv = nn.Sequential(
            nn.ReplicationPad3d((1, 1, 1, 1, 1, 1)),
            nn.Conv3d(in_ch, out_channels, kernel_size=3, padding=0),
        )

    def _make_upsample_stage(self, in_ch, out_ch, spatial=False, temporal=False):
        """Create a 2x upsampling stage."""
        if spatial and not temporal:
            scale = (1, 2, 2)  # 2x spatial only
        elif temporal and not spatial:
            scale = (2, 1, 1)  # 2x temporal only
        else:
            scale = (2, 2, 2)  # 2x all dims

        stage = nn.Sequential(
            # Nearest neighbor upsample (no parameters, no checkerboard)
            nn.Upsample(scale_factor=scale, mode='nearest'),
            # Learned convolution with replication padding to avoid boundary artifacts
            nn.ReplicationPad3d((1, 1, 1, 1, 1, 1)),  # (W_left, W_right, H_top, H_bottom, T_front, T_back)
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=0),
            # LayerNorm in channel-last format: (N, C, D, H, W) -> (N, D, H, W, C) -> norm -> back
            ChannelLastLayerNorm(out_ch),
            nn.GELU(),
        )
        return stage

    def forward(self, x):
        x = self.proj(x)
        for stage in self.stages:
            x = stage(x)
        return self.final_conv(x)


# --------------------------------------------------------------------------
# Temporal-causal attention helpers for timm blocks
# --------------------------------------------------------------------------


def _attn_forward_with_mask(attn, x: torch.Tensor, attn_mask=None, rope_freqs=None) -> torch.Tensor:
    """Run a timm Attention module forward with an optional additive attn_mask."""
    B, N, C = x.shape
    qkv = attn.qkv(x).reshape(B, N, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    q = attn.q_norm(q)
    k = attn.k_norm(k)
    if rope_freqs is not None:
        q = apply_rope(q, rope_freqs)
        k = apply_rope(k, rope_freqs)
    drop_p = attn.attn_drop.p if attn.training else 0.0
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop_p)
    out = out.transpose(1, 2).reshape(B, N, C)
    out = attn.proj(out)
    out = attn.proj_drop(out)
    return out


def _block_forward_with_mask(block, x: torch.Tensor, attn_mask=None, rope_freqs=None) -> torch.Tensor:
    """Run a timm Block forward with an optional temporal causal mask and/or RoPE."""
    x = x + block.drop_path1(block.ls1(_attn_forward_with_mask(block.attn, block.norm1(x), attn_mask, rope_freqs)))
    x = x + block.drop_path2(block.ls2(block.mlp(block.norm2(x))))
    return x


# --------------------------------------------------------------------------
# PlainViTDecoder
# --------------------------------------------------------------------------

class PlainViTDecoder(nn.Module):
    """Plain ViT-based decoder with optional CNN unpatchify.

    Uses timm ViT transformer blocks as the decoder body, then projects
    tokens back to pixel space via either a linear layer or a progressive
    CNN upsampler.

    Args:
        model:          timm model name (e.g. 'vit_base_patch16_224').
        out_channels:   number of output image channels.
        patch_size:     decoder patch size (pixels per token side).
        drop_path:      stochastic depth rate for the transformer blocks.
        grad_ckpt:      enable gradient checkpointing during training.
        model_type:     'image' (2D), 'shared' (3D), 'separate' (2D image + 3D video).
        depths:     number of InvMbConvLNBlock per stage in CNN unpatchify.
    """

    def __init__(
        self,
        model: str,
        out_channels: int = 3,
        patch_size: int = 16,
        drop_path: float = 0.,
        grad_ckpt: bool = False,
        model_type: str = 'shared',
        temporal_stride: int = 1,
        depths: tuple = (4, 2),
        use_rope: bool = False,
        rope_theta: float = 10000.0,
        use_cnn_unpatchify: bool = False,
        stage_dims: tuple = (256, 128, 64),
    ):
        super().__init__()

        assert model in SUPPORTED_MODELS, (
            f"Unsupported model '{model}'. "
            f"Choose from: {SUPPORTED_MODELS}"
        )

        self.patch_size = patch_size
        self.out_channels = out_channels
        self.grad_ckpt = grad_ckpt

        vit = timm.create_model(
            model,
            fc_norm=False,
            patch_size=1,
            drop_rate=0.0,
            num_classes=0,
            global_pool='',
            pos_embed='none',
            class_token=False,
            drop_path_rate=drop_path,
        )

        self.blocks = vit.blocks
        self.norm_pre = getattr(vit, 'norm_pre', nn.Identity())
        self.norm = vit.norm
        self.embed_dim = vit.embed_dim
        self.use_rope = use_rope
        self.rope_theta = rope_theta

        self.temporal_stride = temporal_stride
        self.model_type = model_type
        self.use_cnn_unpatchify = use_cnn_unpatchify

        assert model_type == 'shared', "Only 'shared' model_type is currently implemented for ViT decoder."
        if use_cnn_unpatchify:
            # Progressive 3D CNN unpatchify
            self.unpatchify_proj = CNNUnpatchify3d(
                embed_dim=self.embed_dim,
                out_channels=out_channels,
                temporal_stride=temporal_stride,
                patch_size=patch_size,
                stage_dims=stage_dims,
            )
        else:
            self.unpatchify_proj = nn.ConvTranspose3d(
                self.embed_dim, out_channels,
                kernel_size=(temporal_stride, patch_size, patch_size),
                stride=(temporal_stride, patch_size, patch_size),
                bias=True,
            )

    def _forward_blocks(self, x: torch.Tensor, attn_mask=None, rope_freqs=None):
        """Run transformer blocks, optionally collecting skip features."""
        if attn_mask is None and rope_freqs is None:
            # Fast path: let timm run the full block sequence natively.
            if self.grad_ckpt and self.training:
                x = checkpoint_seq(self.blocks, x)
            else:
                x = self.blocks(x)
            return x

        for i, block in enumerate(self.blocks):
            if self.grad_ckpt and self.training:
                x = checkpoint(_block_forward_with_mask, block, x, attn_mask, rope_freqs, use_reentrant=False)
            else:
                x = _block_forward_with_mask(block, x, attn_mask, rope_freqs)

        return x

    def _unpatchify_2d(self, x: torch.Tensor, B: int, T_tok: int, H: int, W: int, proj: nn.Module):
        """Per-frame 2D ConvTranspose unpatchify.

        x: (B, T_tok*H*W, embed_dim)
        Returns: (B, C_out, T_tok, H*p, W*p)  — no temporal upsampling.
        """
        p = self.patch_size
        x = x.reshape(B * T_tok, H, W, self.embed_dim).permute(0, 3, 1, 2).contiguous()
        x = proj(x)  # (B*T_tok, C_out, H*p, W*p)
        x = x.reshape(B, T_tok, self.out_channels, H * p, W * p)
        x = x.permute(0, 2, 1, 3, 4).contiguous()  # (B, C_out, T_tok, H*p, W*p)
        return x

    def _unpatchify_3d(self, x: torch.Tensor, B: int, T_tok: int, H: int, W: int, proj: nn.Module):
        """3D ConvTranspose unpatchify — inverse of CausalConv3d.

        x: (B, T_tok*H*W, embed_dim)
        Returns: (B, C_out, T_tok*temporal_stride, H*p, W*p)
        """
        x = x.reshape(B, T_tok, H, W, self.embed_dim).permute(0, 4, 1, 2, 3).contiguous()
        x = proj(x)  # ConvTranspose3d
        return x

    def forward(
        self,
        x: torch.Tensor,
        grid: Tuple[int, int, int] = (1, 1, 1),
        causal: bool = True,
        is_video: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            x:        latent tokens, shape [B, T_tok*H_tok*W_tok, C]
            grid:     (T_tok, H_tok, W_tok) token grid dimensions
            causal:   whether to apply temporal-causal attention mask
            is_video: whether the input is a video (used by 'separate' model_type)
        Returns:
            [B, C_out, T_out, H_tok*p, W_tok*p]
            T_out = T_tok for 'image' mode; T_tok*temporal_stride for 'shared'/'separate'.
        """
        B, L, C = x.shape
        T_tok, H, W = grid
        N_spatial = H * W
        assert T_tok * N_spatial == L, (
            f"grid {grid} implies {T_tok*N_spatial} tokens but got L={L}"
        )

        attn_mask = make_temporal_causal_mask(T_tok, N_spatial, x.device, x.dtype) if causal else None

        # 3D RoPE for decoder attention.
        rope_freqs = None
        if self.use_rope:
            rope_freqs = build_rope_3d(
                grid=(T_tok, H, W),
                head_dim=self.embed_dim // self.blocks[0].attn.num_heads,
                theta_t=self.rope_theta, theta_h=self.rope_theta,
                theta_w=self.rope_theta, device=x.device,
            ).to(x.dtype)

        x = self.norm_pre(x)
        x = self._forward_blocks(x, attn_mask=attn_mask, rope_freqs=rope_freqs)
        x = self.norm(x)  # [B, T_tok*H*W, embed_dim]

        self._last_is_video = is_video
        if self.model_type == 'image':
            x = self._unpatchify_2d(x, B, T_tok, H, W, self.unpatchify_proj)
        elif self.model_type == 'shared':
            x = self._unpatchify_3d(x, B, T_tok, H, W, self.unpatchify_proj)
        elif self.model_type == 'separate':
            if is_video:
                x = self._unpatchify_3d(x, B, T_tok, H, W, self.unpatchify_proj_video)
            else:
                x = self._unpatchify_2d(x, B, T_tok, H, W, self.unpatchify_proj_image)

        return x


# -----------------------------------------------------------------------------
# Latent dynamics
# -----------------------------------------------------------------------------

def _build_output_mlp(in_dim: int, hidden_dim: int, out_dim: int, depth: int) -> nn.Sequential:
    depth = int(depth)
    if depth < 1:
        raise ValueError(f'depth must be >= 1, got {depth}')
    if depth == 1:
        return nn.Sequential(nn.Linear(in_dim, out_dim))

    layers = [
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
    ]
    for _ in range(depth - 2):
        layers.extend([
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        ])
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


def _validate_odd_positive(name: str, value: int) -> int:
    value = int(value)
    if value <= 0 or value % 2 == 0:
        raise ValueError(f'{name} must be a positive odd integer, got {value}')
    return value


def _validate_token_grid(token_grid_shape: tuple[int, int], num_tokens: int) -> tuple[int, int]:
    token_h, token_w = int(token_grid_shape[0]), int(token_grid_shape[1])
    if token_h <= 0 or token_w <= 0:
        raise ValueError(f'token_grid_shape must be positive, got {token_grid_shape}')

    expected_tokens = token_h * token_w
    if num_tokens != expected_tokens:
        raise ValueError(
            f'Expected {expected_tokens} tokens from token_grid_shape={token_grid_shape}, got {num_tokens}'
        )
    return token_h, token_w


def _tokens_to_nchw(latents: torch.Tensor, token_grid_shape: tuple[int, int]) -> tuple[torch.Tensor, tuple[int, ...], int]:
    if latents.dim() < 3:
        raise ValueError(f'Expected latents with shape (..., N, D), got {tuple(latents.shape)}')

    leading_shape = latents.shape[:-2]
    num_tokens = latents.shape[-2]
    token_dim = latents.shape[-1]
    token_h, token_w = _validate_token_grid(token_grid_shape, num_tokens)
    flat_latents = latents.reshape(-1, token_h, token_w, token_dim).permute(0, 3, 1, 2).contiguous()
    return flat_latents, leading_shape, token_dim


def _nchw_to_tokens(features: torch.Tensor, leading_shape: tuple[int, ...]) -> torch.Tensor:
    if features.dim() != 4:
        raise ValueError(f'Expected NCHW features, got {tuple(features.shape)}')
    batch_size, channels, token_h, token_w = features.shape
    del batch_size
    return features.permute(0, 2, 3, 1).reshape(*leading_shape, token_h * token_w, channels)


def _build_transport_index_map(
    token_grid_shape: tuple[int, int],
    kernel_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    token_h, token_w = int(token_grid_shape[0]), int(token_grid_shape[1])
    radius = kernel_size // 2
    num_tokens = token_h * token_w

    offset_y, offset_x = torch.meshgrid(
        torch.arange(-radius, radius + 1, device=device),
        torch.arange(-radius, radius + 1, device=device),
        indexing='ij',
    )
    offset_y = offset_y.reshape(-1)
    offset_x = offset_x.reshape(-1)
    kernel_area = kernel_size * kernel_size

    target_y = torch.arange(token_h, device=device).view(token_h, 1, 1).expand(token_h, token_w, kernel_area)
    target_x = torch.arange(token_w, device=device).view(1, token_w, 1).expand(token_h, token_w, kernel_area)
    target_y = target_y.reshape(num_tokens, kernel_area)
    target_x = target_x.reshape(num_tokens, kernel_area)

    source_y = target_y + offset_y.view(1, kernel_area)
    source_x = target_x + offset_x.view(1, kernel_area)
    valid_mask = (source_y >= 0) & (source_y < token_h) & (source_x >= 0) & (source_x < token_w)

    source_y = source_y.clamp(0, token_h - 1)
    source_x = source_x.clamp(0, token_w - 1)
    source_idx = source_y * token_w + source_x

    reverse_idx = torch.arange(kernel_area, device=device).reshape(kernel_size, kernel_size)
    reverse_idx = torch.flip(reverse_idx, dims=[0, 1]).reshape(-1)
    return source_idx.to(dtype=torch.long), valid_mask, reverse_idx.to(dtype=torch.long)


class LocalMotionBlock(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.norm = nn.GroupNorm(1, hidden_dim)
        self.conv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.act(self.conv(self.norm(x)))


class DenseMotionIDM(nn.Module):
    def __init__(
        self,
        token_dim: int,
        action_dim: int,
        depth: int = 2,
        idm_hidden_dim: int = 0,
        use_local_matching: bool = False,
        matching_kernel_size: int = 3,
    ):
        super().__init__()
        self.depth = int(depth)
        if self.depth < 1:
            raise ValueError(f'depth must be >= 1, got {self.depth}')
        self.idm_hidden_dim = int(idm_hidden_dim)
        if self.idm_hidden_dim < 0:
            raise ValueError(f'idm_hidden_dim must be >= 0, got {self.idm_hidden_dim}')
        self.use_local_matching = bool(use_local_matching)
        self.matching_kernel_size = _validate_odd_positive('matching_kernel_size', matching_kernel_size)

        hidden_dim = self.idm_hidden_dim if self.idm_hidden_dim > 0 else max(token_dim, action_dim * 4, 32)
        input_channels = token_dim * 2
        if self.use_local_matching:
            input_channels += self.matching_kernel_size * self.matching_kernel_size
        self.input_proj = nn.Conv2d(input_channels, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList([LocalMotionBlock(hidden_dim) for _ in range(self.depth)])
        self.output_norm = nn.GroupNorm(1, hidden_dim)
        self.output_proj = nn.Conv2d(hidden_dim, action_dim, kernel_size=1)

    def _build_matching_features(
        self,
        flat_current: torch.Tensor,
        flat_next: torch.Tensor,
    ) -> torch.Tensor | None:
        if not self.use_local_matching:
            return None

        batch_size, token_dim, token_h, token_w = flat_current.shape
        kernel_size = self.matching_kernel_size
        current_norm = F.normalize(flat_current, dim=1, eps=1e-6)
        next_norm = F.normalize(flat_next, dim=1, eps=1e-6)

        neighborhood = F.unfold(next_norm, kernel_size=kernel_size, padding=kernel_size // 2)
        neighborhood = neighborhood.reshape(batch_size, token_dim, kernel_size * kernel_size, token_h, token_w)
        similarity = (current_norm.unsqueeze(2) * neighborhood).sum(dim=1)
        return similarity

    def forward(
        self,
        latents_t: torch.Tensor,
        latents_tp1: torch.Tensor,
        token_grid_shape: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        if latents_t.shape != latents_tp1.shape:
            raise ValueError(
                f'Expected latents_t and latents_tp1 to have the same shape, '
                f'got {tuple(latents_t.shape)} vs {tuple(latents_tp1.shape)}'
            )

        flat_current, leading_shape, _ = _tokens_to_nchw(latents_t, token_grid_shape)
        flat_next, _, _ = _tokens_to_nchw(latents_tp1, token_grid_shape)

        idm_inputs = [flat_current, flat_next]
        matching_features = self._build_matching_features(flat_current, flat_next)
        if matching_features is not None:
            idm_inputs.append(matching_features)

        hidden = self.input_proj(torch.cat(idm_inputs, dim=1))
        for block in self.blocks:
            hidden = block(hidden)

        action_features = self.output_norm(hidden)
        actions = self.output_proj(action_features)
        return {
            'posterior_features': _nchw_to_tokens(action_features, leading_shape),
            'actions': _nchw_to_tokens(actions, leading_shape),
        }


class BaseFDM(nn.Module):
    def __init__(
        self,
        token_dim: int,
        action_dim: int,
        latent_mask_axis: str = 'token',
        latent_mask_p: float = 0.0,
        latent_mask_max_ratio: float = 0.0,
    ):
        super().__init__()
        latent_mask_axis = str(latent_mask_axis).lower()
        if latent_mask_axis not in {'token', 'channel'}:
            raise ValueError(f'Unsupported latent_mask_axis: {latent_mask_axis}')
        self.latent_mask_axis = latent_mask_axis
        self.latent_mask_p = min(max(float(latent_mask_p), 0.0), 1.0)
        self.latent_mask_max_ratio = min(max(float(latent_mask_max_ratio), 0.0), 1.0)
        self.token_dim = int(token_dim)
        self.action_dim = int(action_dim)

    def mask_latents(self, latents_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if (not self.training) or self.latent_mask_p <= 0.0 or self.latent_mask_max_ratio <= 0.0:
            return latents_t, latents_t.new_zeros(())
        if latents_t.dim() < 3:
            raise ValueError(f'Expected latents_t with shape (..., N, D), got {tuple(latents_t.shape)}')

        leading_shape = latents_t.shape[:-2]
        num_tokens = latents_t.shape[-2]
        token_dim = latents_t.shape[-1]
        flat_latents = latents_t.reshape(-1, num_tokens, token_dim)

        num_transitions = flat_latents.shape[0]
        apply_mask = (torch.rand(num_transitions, device=flat_latents.device) < self.latent_mask_p)
        sampled_ratio = torch.rand(num_transitions, device=flat_latents.device) * self.latent_mask_max_ratio
        sampled_ratio = sampled_ratio * apply_mask.to(dtype=flat_latents.dtype)

        if self.latent_mask_axis == 'channel':
            num_mask = torch.floor(sampled_ratio * token_dim).to(dtype=torch.long)
            if int(num_mask.max().item()) == 0:
                return latents_t, latents_t.new_zeros(())

            random_order = torch.rand(num_transitions, token_dim, device=flat_latents.device).argsort(dim=1)
            ordered_mask = torch.arange(token_dim, device=flat_latents.device).unsqueeze(0) < num_mask.unsqueeze(1)
            channel_mask = torch.zeros(num_transitions, token_dim, dtype=torch.bool, device=flat_latents.device)
            channel_mask.scatter_(1, random_order, ordered_mask)

            masked_latents = flat_latents.masked_fill(channel_mask.unsqueeze(1), 0.0)
            latent_mask_ratio = channel_mask.to(dtype=flat_latents.dtype).mean()
        else:
            num_mask = torch.floor(sampled_ratio * num_tokens).to(dtype=torch.long)
            if int(num_mask.max().item()) == 0:
                return latents_t, latents_t.new_zeros(())

            random_order = torch.rand(num_transitions, num_tokens, device=flat_latents.device).argsort(dim=1)
            ordered_mask = torch.arange(num_tokens, device=flat_latents.device).unsqueeze(0) < num_mask.unsqueeze(1)
            token_mask = torch.zeros(num_transitions, num_tokens, dtype=torch.bool, device=flat_latents.device)
            token_mask.scatter_(1, random_order, ordered_mask)

            masked_latents = flat_latents.masked_fill(token_mask.unsqueeze(-1), 0.0)
            latent_mask_ratio = token_mask.to(dtype=flat_latents.dtype).mean()
        return masked_latents.reshape(*leading_shape, num_tokens, token_dim), latent_mask_ratio


class TransportFDM(BaseFDM):
    def __init__(
        self,
        token_dim: int,
        action_dim: int,
        kernel_size: int = 3,
        depth: int = 2,
        fdm_hidden_dim: int = 0,
        num_transport_groups: int = 1,
        shared_transport: bool = False,
        disable_innovation_gate: bool = False,
        fixed_innovation_scale: float = 0.05,
        latent_mask_axis: str = 'token',
        latent_mask_p: float = 0.0,
        latent_mask_max_ratio: float = 0.0,
    ):
        super().__init__(
            token_dim=token_dim,
            action_dim=action_dim,
            latent_mask_axis=latent_mask_axis,
            latent_mask_p=latent_mask_p,
            latent_mask_max_ratio=latent_mask_max_ratio,
        )
        self.depth = int(depth)
        self.kernel_size = _validate_odd_positive('kernel_size', kernel_size)
        self.fdm_hidden_dim = int(fdm_hidden_dim)
        self.num_transport_groups = int(num_transport_groups)
        self.shared_transport = bool(shared_transport)
        self.disable_innovation_gate = bool(disable_innovation_gate)
        self.fixed_innovation_scale = float(fixed_innovation_scale)
        if self.depth < 1:
            raise ValueError(f'depth must be >= 1, got {self.depth}')
        if self.fdm_hidden_dim < 0:
            raise ValueError(f'fdm_hidden_dim must be >= 0, got {self.fdm_hidden_dim}')
        if self.num_transport_groups < 1:
            raise ValueError(f'num_transport_groups must be >= 1, got {self.num_transport_groups}')
        if token_dim % self.num_transport_groups != 0:
            raise ValueError(
                f'token_dim={token_dim} must be divisible by num_transport_groups={self.num_transport_groups}'
            )

        self.group_dim = token_dim // self.num_transport_groups
        self.kernel_param_dim = self.kernel_size * self.kernel_size

        # Transport parameter dimensions depend on shared_transport mode
        if self.shared_transport:
            # Shared kernel + per-group residual offsets
            # Shared: kernel_params (K*K) + transport_gate (1)
            # Per-group: residual offsets (2) for dx, dy
            self.shared_param_dim = self.kernel_param_dim + 1
            self.per_group_param_dim = 2  # dx, dy residual offsets
            self.transport_param_dim = self.shared_param_dim + self.num_transport_groups * self.per_group_param_dim
        else:
            # Original: per-group kernel + transport_gate
            self.per_group_param_dim = self.kernel_param_dim + 1
            self.transport_param_dim = self.num_transport_groups * self.per_group_param_dim

        # Add innovation gate parameter (1) if not disabled
        if not self.disable_innovation_gate:
            self.transport_param_dim += 1

        innovation_hidden = self.fdm_hidden_dim if self.fdm_hidden_dim > 0 else max(token_dim // 2, action_dim * 2, 8)
        self.transport_param_proj = nn.Linear(action_dim, self.transport_param_dim)
        self.innovation_norm = nn.LayerNorm(token_dim + action_dim)
        self.innovation_mlp = _build_output_mlp(
            token_dim + action_dim,
            innovation_hidden,
            token_dim,
            self.depth,
        )
        # Legacy scale for gated mode
        self.innovation_scale = 0.1

    def _shift_transport_kernel(
        self,
        kernel: torch.Tensor,
        offsets: torch.Tensor,
    ) -> torch.Tensor:
        leading_shape = kernel.shape[:-2]
        kernel_size = self.kernel_size
        num_groups = offsets.shape[-2]

        flat_kernel = kernel.reshape(-1, kernel_size, kernel_size)
        flat_offsets = offsets.reshape(-1, num_groups, 2)
        num_samples = flat_kernel.shape[0] * num_groups

        expanded_kernel = flat_kernel.unsqueeze(1).expand(-1, num_groups, -1, -1)
        expanded_kernel = expanded_kernel.reshape(num_samples, 1, kernel_size, kernel_size)
        flat_offsets = torch.tanh(flat_offsets).reshape(num_samples, 2)

        coords = torch.linspace(-1.0, 1.0, kernel_size, device=kernel.device, dtype=kernel.dtype)
        grid_y, grid_x = torch.meshgrid(coords, coords, indexing='ij')
        base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(num_samples, -1, -1, -1).clone()

        if kernel_size > 1:
            offset_scale = 2.0 / float(kernel_size - 1)
            base_grid[..., 0] = base_grid[..., 0] - flat_offsets[:, 0].view(-1, 1, 1) * offset_scale
            base_grid[..., 1] = base_grid[..., 1] - flat_offsets[:, 1].view(-1, 1, 1) * offset_scale

        shifted = F.grid_sample(
            expanded_kernel,
            base_grid,
            mode='bilinear',
            padding_mode='zeros',
            align_corners=True,
        )
        shifted = shifted.reshape(-1, num_groups, kernel_size, kernel_size).clamp_min(0.0)
        shifted = shifted / shifted.sum(dim=(-1, -2), keepdim=True).clamp_min(1e-8)
        return shifted.reshape(*leading_shape, num_groups, kernel_size, kernel_size)

    def _normalize_transport_kernel(
        self,
        kernel: torch.Tensor,
        token_grid_shape: tuple[int, int],
    ) -> torch.Tensor:
        num_tokens = kernel.shape[-4]
        _validate_token_grid(token_grid_shape, num_tokens)
        source_idx, valid_mask, _ = _build_transport_index_map(token_grid_shape, self.kernel_size, kernel.device)
        del source_idx

        kernel_flat = kernel.reshape(-1, num_tokens, self.num_transport_groups, self.kernel_param_dim)
        valid_flat = valid_mask.view(1, num_tokens, 1, self.kernel_param_dim).to(dtype=kernel.dtype)
        kernel_flat = kernel_flat * valid_flat
        kernel_flat = kernel_flat / kernel_flat.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return kernel_flat.reshape_as(kernel)

    def _decode_transport(
        self,
        actions_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        transport_params = self.transport_param_proj(actions_t)
        leading_shape = actions_t.shape[:-1]

        if self.shared_transport:
            # Shared kernel for all groups
            shared_params = transport_params[..., :self.shared_param_dim]
            kernel_logits = shared_params[..., :self.kernel_param_dim]
            transport_gate = torch.sigmoid(shared_params[..., self.kernel_param_dim:(self.kernel_param_dim + 1)])

            # Per-group residual offsets (dx, dy)
            residual_start = self.shared_param_dim
            residual_end = residual_start + self.num_transport_groups * 2
            group_residuals = transport_params[..., residual_start:residual_end].reshape(
                *leading_shape,
                self.num_transport_groups,
                2,
            )

            shared_kernel = F.softmax(kernel_logits, dim=-1).reshape(
                *leading_shape,
                self.kernel_size,
                self.kernel_size,
            )
            kernel = self._shift_transport_kernel(shared_kernel, group_residuals)
            transport_gate = transport_gate.unsqueeze(-1).expand(*leading_shape, self.num_transport_groups, 1)
        else:
            # Original: per-group independent kernels
            group_param_width = self.num_transport_groups * self.per_group_param_dim
            group_params = transport_params[..., :group_param_width].reshape(
                *leading_shape,
                self.num_transport_groups,
                self.per_group_param_dim,
            )
            kernel_logits = group_params[..., :self.kernel_param_dim]
            transport_gate = torch.sigmoid(group_params[..., self.kernel_param_dim:(self.kernel_param_dim + 1)])

            kernel = F.softmax(kernel_logits, dim=-1).reshape(
                *leading_shape,
                self.num_transport_groups,
                self.kernel_size,
                self.kernel_size,
            )

        # Innovation gate
        if self.disable_innovation_gate:
            innovation_gate = torch.ones(*leading_shape, 1, device=actions_t.device, dtype=actions_t.dtype)
        else:
            innovation_gate = torch.sigmoid(transport_params[..., -1:])

        return kernel, transport_gate, innovation_gate

    def _apply_transport_kernel(
        self,
        latents_t: torch.Tensor,
        kernel: torch.Tensor,
        token_grid_shape: tuple[int, int],
    ) -> torch.Tensor:
        flat_latents, leading_shape, token_dim = _tokens_to_nchw(latents_t, token_grid_shape)
        num_tokens = latents_t.shape[-2]
        batch_size = flat_latents.shape[0]
        kernel_area = self.kernel_size * self.kernel_size

        unfolded = F.unfold(flat_latents, kernel_size=self.kernel_size, padding=self.kernel_size // 2)
        unfolded = unfolded.reshape(batch_size, self.num_transport_groups, self.group_dim, kernel_area, num_tokens)
        unfolded = unfolded.permute(0, 4, 1, 2, 3)

        flat_kernel = kernel.reshape(batch_size, num_tokens, self.num_transport_groups, kernel_area).unsqueeze(3)
        transported = (unfolded * flat_kernel).sum(dim=-1).reshape(batch_size, num_tokens, token_dim)
        return transported.reshape(*leading_shape, num_tokens, token_dim)

    def predict(
        self,
        latents_t: torch.Tensor,
        actions_t: torch.Tensor,
        token_grid_shape: tuple[int, int],
    ) -> dict[str, torch.Tensor]:
        if latents_t.dim() < 3:
            raise ValueError(f'Expected latents_t with shape (..., N, D), got {tuple(latents_t.shape)}')
        if actions_t.shape[:-1] != latents_t.shape[:-1]:
            raise ValueError(
                f'Expected actions_t to match latents_t except for the channel dim, got '
                f'{tuple(actions_t.shape)} vs {tuple(latents_t.shape)}'
            )

        leading_shape = latents_t.shape[:-2]
        num_tokens = latents_t.shape[-2]
        token_dim = latents_t.shape[-1]

        kernel, transport_gate, innovation_gate = self._decode_transport(actions_t)
        kernel = self._normalize_transport_kernel(kernel, token_grid_shape)
        warped_latents = self._apply_transport_kernel(latents_t, kernel, token_grid_shape)
        transported_latents = latents_t.reshape(*leading_shape, num_tokens, self.num_transport_groups, self.group_dim)
        warped_grouped = warped_latents.reshape(*leading_shape, num_tokens, self.num_transport_groups, self.group_dim)
        transported_latents = transported_latents + transport_gate * (warped_grouped - transported_latents)
        transported_latents = transported_latents.reshape(*leading_shape, num_tokens, token_dim)

        innovation_input = torch.cat([transported_latents, actions_t], dim=-1)
        innovation = self.innovation_mlp(self.innovation_norm(innovation_input))
        if self.disable_innovation_gate:
            # Fixed scale, no gate - prevents bypassing transport
            innovation = self.fixed_innovation_scale * torch.tanh(innovation)
        else:
            # Original gated innovation
            innovation = self.innovation_scale * innovation_gate * torch.tanh(innovation)
        pred_next_latents = transported_latents + innovation

        # Squeeze group dimension for output if single group
        out_kernel = kernel.squeeze(-3) if self.num_transport_groups == 1 else kernel
        out_transport_gate = transport_gate.squeeze(-2) if self.num_transport_groups == 1 else transport_gate

        return {
            'pred_next_latents': pred_next_latents,
            'transported_latents': transported_latents,
            'warped_latents': warped_latents,
            'innovation': innovation,
            'transport_kernel': out_kernel,
            'transport_gate': out_transport_gate,
            'innovation_gate': innovation_gate,
        }

    def forward(
        self,
        latents_t: torch.Tensor,
        actions_t: torch.Tensor,
        token_grid_shape: tuple[int, int],
    ) -> torch.Tensor:
        return self.predict(latents_t, actions_t, token_grid_shape)['pred_next_latents']


class LatentDynamicsModel(nn.Module):
    def __init__(
        self,
        token_dim: int,
        action_dim: int,
        idm_depth: int = 2,
        fdm_depth: int = 2,
        idm_hidden_dim: int = 0,
        fdm_hidden_dim: int = 0,
        idm_use_local_matching: bool = False,
        idm_matching_kernel_size: int = 3,
        fdm_num_transport_groups: int = 1,
        fdm_shared_transport: bool = False,
        fdm_disable_innovation_gate: bool = False,
        fdm_fixed_innovation_scale: float = 0.05,
        transport_kernel_size: int = 3,
        latent_mask_axis: str = 'token',
        latent_mask_p: float = 0.0,
        latent_mask_max_ratio: float = 0.0,
        # Loss weights for content preservation and action consistency
        mass_conservation_weight: float = 0.0,
        kernel_sharpness_weight: float = 0.0,
        action_consistency_weight: float = 0.0,
    ):
        super().__init__()
        self.action_dim = int(action_dim)
        self.idm_depth = int(idm_depth)
        self.fdm_depth = int(fdm_depth)
        self.idm_hidden_dim = int(idm_hidden_dim)
        self.fdm_hidden_dim = int(fdm_hidden_dim)
        self.idm_use_local_matching = bool(idm_use_local_matching)
        self.idm_matching_kernel_size = int(idm_matching_kernel_size)
        self.fdm_num_transport_groups = int(fdm_num_transport_groups)
        self.fdm_shared_transport = bool(fdm_shared_transport)
        self.fdm_disable_innovation_gate = bool(fdm_disable_innovation_gate)
        self.fdm_fixed_innovation_scale = float(fdm_fixed_innovation_scale)
        self.transport_kernel_size = int(transport_kernel_size)
        self.fdm_type = 'transport'
        self.latent_mask_axis = str(latent_mask_axis).lower()

        # Loss weights
        self.mass_conservation_weight = float(mass_conservation_weight)
        self.kernel_sharpness_weight = float(kernel_sharpness_weight)
        self.action_consistency_weight = float(action_consistency_weight)

        self.idm = DenseMotionIDM(
            token_dim=token_dim,
            action_dim=self.action_dim,
            depth=self.idm_depth,
            idm_hidden_dim=self.idm_hidden_dim,
            use_local_matching=self.idm_use_local_matching,
            matching_kernel_size=self.idm_matching_kernel_size,
        )
        self.fdm = TransportFDM(
            token_dim=token_dim,
            action_dim=self.action_dim,
            kernel_size=self.transport_kernel_size,
            depth=self.fdm_depth,
            fdm_hidden_dim=self.fdm_hidden_dim,
            num_transport_groups=self.fdm_num_transport_groups,
            shared_transport=self.fdm_shared_transport,
            disable_innovation_gate=self.fdm_disable_innovation_gate,
            fixed_innovation_scale=self.fdm_fixed_innovation_scale,
            latent_mask_axis=self.latent_mask_axis,
            latent_mask_p=latent_mask_p,
            latent_mask_max_ratio=latent_mask_max_ratio,
        )

    @staticmethod
    def reshape_tokens(features_quant: torch.Tensor, grid: tuple[int, int, int]) -> torch.Tensor:
        if features_quant.dim() != 3:
            raise ValueError(f'Expected features_quant with shape (B, K*N, D), got {tuple(features_quant.shape)}')
        k_tok, h_tok, w_tok = grid
        spatial_tokens = h_tok * w_tok
        batch_size, num_tokens, token_dim = features_quant.shape
        expected_tokens = k_tok * spatial_tokens
        if num_tokens != expected_tokens:
            raise ValueError(
                f'Expected {expected_tokens} tokens from grid={grid}, got {num_tokens}'
            )
        return features_quant.view(batch_size, k_tok, spatial_tokens, token_dim)

    @staticmethod
    def _flatten_kernel_groups(
        kernel: torch.Tensor,
        num_tokens_expected: int,
    ) -> tuple[torch.Tensor, int, int]:
        if kernel.dim() >= 5 and kernel.shape[-3] == num_tokens_expected:
            num_tokens, kernel_size, _ = kernel.shape[-3:]
            return kernel.reshape(-1, num_tokens, 1, kernel_size * kernel_size), 1, kernel_size
        if kernel.dim() >= 6 and kernel.shape[-4] == num_tokens_expected:
            num_tokens, num_groups, kernel_size, _ = kernel.shape[-4:]
            return kernel.reshape(-1, num_tokens, num_groups, kernel_size * kernel_size), num_groups, kernel_size
        if kernel.dim() == 4 and kernel.shape[-3] == num_tokens_expected:
            num_tokens, kernel_size, _ = kernel.shape[-3:]
            return kernel.reshape(-1, num_tokens, 1, kernel_size * kernel_size), 1, kernel_size
        raise ValueError(f'Unsupported kernel shape for num_tokens={num_tokens_expected}: {tuple(kernel.shape)}')

    def _compute_mass_conservation_loss(
        self,
        kernel: torch.Tensor,
        token_grid_shape: tuple[int, int],
    ) -> torch.Tensor:
        """Penalize total source usage away from 1 using differentiable kernel weights."""
        H, W = token_grid_shape
        num_tokens_expected = H * W
        kernel_flat, num_groups, kernel_size = self._flatten_kernel_groups(kernel, num_tokens_expected)
        source_idx, valid_mask, _ = _build_transport_index_map(token_grid_shape, kernel_size, kernel.device)
        batch_size = kernel_flat.shape[0]
        kernel_area = kernel_size * kernel_size

        valid_weight = valid_mask.view(1, num_tokens_expected, 1, kernel_area).to(dtype=kernel.dtype)
        weighted_kernel = kernel_flat * valid_weight

        batch_idx = torch.arange(batch_size, device=kernel.device).view(batch_size, 1, 1, 1)
        group_idx = torch.arange(num_groups, device=kernel.device).view(1, 1, num_groups, 1)
        flat_source_idx = source_idx.view(1, num_tokens_expected, 1, kernel_area)
        scatter_idx = batch_idx * (num_groups * num_tokens_expected) + group_idx * num_tokens_expected + flat_source_idx

        incoming_mass = torch.zeros(
            batch_size * num_groups * num_tokens_expected,
            device=kernel.device,
            dtype=kernel.dtype,
        )
        incoming_mass.scatter_add_(0, scatter_idx.reshape(-1), weighted_kernel.reshape(-1))
        incoming_mass = incoming_mass.reshape(batch_size, num_groups, num_tokens_expected)
        return (incoming_mass - 1.0).pow(2).mean()

    def _compute_kernel_sharpness_loss(self, kernel: torch.Tensor) -> torch.Tensor:
        """Compute entropy-based loss to encourage sharp (low-entropy) kernels.

        Sharp kernels mean each source token sends content to one target location.

        Args:
            kernel: Transport kernel with shape (..., K, K)

        Returns:
            Scalar loss value (entropy to minimize)
        """
        # kernel shape: (..., K, K) or (..., num_groups, K, K)
        # Flatten the kernel dimensions for entropy computation
        kernel_flat = kernel.reshape(-1, kernel.shape[-2] * kernel.shape[-1])

        # Entropy: -sum(p * log(p))
        # We want to minimize entropy (sharper kernels)
        eps = 1e-8
        entropy = -(kernel_flat * torch.log(kernel_flat + eps)).sum(dim=-1).mean()

        return entropy

    def _compute_action_consistency_loss(
        self,
        forward_kernel: torch.Tensor,
        backward_kernel: torch.Tensor,
        token_grid_shape: tuple[int, int],
    ) -> torch.Tensor:
        """Encourage backward transport to read from the forward target under the reverse offset."""
        num_tokens_expected = int(token_grid_shape[0]) * int(token_grid_shape[1])
        forward_flat, forward_groups, kernel_size = self._flatten_kernel_groups(forward_kernel, num_tokens_expected)
        backward_flat, backward_groups, backward_kernel_size = self._flatten_kernel_groups(backward_kernel, num_tokens_expected)
        if forward_groups != backward_groups or kernel_size != backward_kernel_size:
            raise ValueError('Forward and backward kernels must have matching group and kernel shapes')

        source_idx, valid_mask, reverse_idx = _build_transport_index_map(token_grid_shape, kernel_size, forward_kernel.device)
        kernel_area = kernel_size * kernel_size

        def _directional_consistency(primary: torch.Tensor, mirror: torch.Tensor) -> torch.Tensor:
            valid_weight = valid_mask.view(1, num_tokens_expected, 1, kernel_area).to(dtype=primary.dtype)
            source_idx_exp = source_idx.view(1, num_tokens_expected, 1, kernel_area).expand_as(primary)
            reverse_idx_exp = reverse_idx.view(1, 1, 1, kernel_area).expand_as(primary)

            mirrored = mirror.gather(dim=1, index=source_idx_exp)
            mirrored = mirrored.gather(dim=-1, index=reverse_idx_exp)
            primary_weight = primary * valid_weight
            return -(primary_weight * torch.log(mirrored.clamp_min(1e-8))).sum() / primary_weight.sum().clamp_min(1e-8)

        return 0.5 * (
            _directional_consistency(forward_flat, backward_flat)
            + _directional_consistency(backward_flat, forward_flat)
        )

    def forward(
        self,
        features_quant: torch.Tensor,
        grid: tuple[int, int, int],
    ) -> dict[str, torch.Tensor]:
        latents = self.reshape_tokens(features_quant, grid)
        token_grid_shape = (int(grid[1]), int(grid[2]))

        latents_t = latents[:, :-1]
        target_next_latents = latents[:, 1:].detach()
        delta_latents = target_next_latents - latents_t

        idm_out = self.idm(latents_t, target_next_latents, token_grid_shape)
        token_actions = idm_out['actions']
        masked_latents_t, latent_mask_ratio = self.fdm.mask_latents(latents_t)

        forward_out = self.fdm.predict(masked_latents_t, token_actions, token_grid_shape)
        pred_next_latents = forward_out['pred_next_latents']
        pred_delta_latents = pred_next_latents - latents_t

        backward_idm_out = self.idm(target_next_latents, latents_t, token_grid_shape)
        backward_actions = backward_idm_out['actions']
        backward_out = self.fdm.predict(target_next_latents, backward_actions, token_grid_shape)
        pred_prev_latents = backward_out['pred_next_latents']

        transition_mask = torch.ones(
            features_quant.shape[0],
            latents.shape[1] - 1,
            device=features_quant.device,
            dtype=features_quant.dtype,
        )

        # Compute auxiliary losses
        loss_mass_conservation = features_quant.new_zeros(())
        loss_kernel_sharpness = features_quant.new_zeros(())
        loss_action_consistency = features_quant.new_zeros(())

        forward_kernel = forward_out['transport_kernel']
        backward_kernel = backward_out['transport_kernel']

        # Kernel sharpness loss (encourage sharp kernels for better content preservation)
        if self.kernel_sharpness_weight > 0:
            loss_kernel_sharpness = self._compute_kernel_sharpness_loss(forward_kernel)
            # Also apply to backward kernel
            loss_kernel_sharpness = loss_kernel_sharpness + self._compute_kernel_sharpness_loss(backward_kernel)

        # Action consistency loss (forward and backward kernels should be inverses)
        if self.action_consistency_weight > 0:
            loss_action_consistency = self._compute_action_consistency_loss(
                forward_kernel,
                backward_kernel,
                token_grid_shape,
            )

        # Mass conservation loss
        if self.mass_conservation_weight > 0:
            loss_mass_conservation = self._compute_mass_conservation_loss(forward_kernel, token_grid_shape)

        rollout_quant = torch.cat([latents[:, :1], pred_next_latents], dim=1)

        result = {
            'delta_latents': delta_latents,
            'transition_mask': transition_mask,
            'rollout_quant': rollout_quant,
            'latents_t': latents_t,
            'target_next_latents': target_next_latents,
            'pred_next_latents': pred_next_latents,
            'pred_prev_latents': pred_prev_latents,
            'pred_delta_latents': pred_delta_latents,
            'token_actions': token_actions,
            'actions': token_actions,
            'backward_actions': backward_actions,
            'latent_mask_ratio': latent_mask_ratio,
            # Auxiliary losses
            'loss_mass_conservation': loss_mass_conservation,
            'loss_kernel_sharpness': loss_kernel_sharpness,
            'loss_action_consistency': loss_action_consistency,
            **idm_out,
            **{f'forward_{key}': value for key, value in forward_out.items() if key != 'pred_next_latents'},
            **{f'backward_{key}': value for key, value in backward_out.items() if key != 'pred_next_latents'},
        }

        return result


# -----------------------------------------------------------------------------
# RepViTok autoencoder
# -----------------------------------------------------------------------------

GridShape = Tuple[int, int, int]
EncodedLatents = torch.Tensor
_SUPPORTED_MODES = {"encode", "decode", "reconstruct"}


def _to_dict(source: Any) -> Dict[str, Any]:
    if source is None:
        return {}
    if isinstance(source, Mapping):
        return dict(source)
    state_dict_fn = getattr(source, "state_dict", None)
    if callable(state_dict_fn):
        state_dict = state_dict_fn()
        if isinstance(state_dict, Mapping):
            return dict(state_dict)
    if hasattr(source, "__dict__"):
        return dict(vars(source))
    raise TypeError(f"Cannot convert object of type {type(source).__name__} to a config dict")


def transform_image(
    image: Any,
    resolution: int = 256,
    resize_ratio: float = 1.0,
    add_batch_dim: bool = True,
) -> torch.Tensor:
    from pathlib import Path

    import numpy as np
    from PIL import Image
    import torch.nn.functional as F

    if isinstance(image, (str, Path)):
        image = Image.open(image).convert("RGB")
    elif isinstance(image, Image.Image):
        image = image.convert("RGB")
    else:
        raise TypeError("transform_image expects a file path or a PIL image")

    tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).float().div_(255.0)
    _, height, width = tensor.shape
    if resolution and resolution > 0:
        scale = float(resolution) / float(min(height, width)) * float(resize_ratio)
    else:
        scale = 1.0
    target_height = max(16, int(round(height * scale / 16.0)) * 16)
    target_width = max(16, int(round(width * scale / 16.0)) * 16)
    if target_height != height or target_width != width:
        tensor = F.interpolate(
            tensor.unsqueeze(0),
            size=(target_height, target_width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )[0]
    tensor = tensor.mul(2.0).sub(1.0)

    if add_batch_dim:
        tensor = tensor.unsqueeze(0)
    return tensor


def transform_video(
    video: Any,
    resolution: int = 256,
    num_frames: int = 101,
    add_batch_dim: bool = True,
) -> torch.Tensor:
    from pathlib import Path

    import numpy as np
    import torch.nn.functional as F

    if num_frames <= 0:
        raise ValueError(f"num_frames must be positive, got {num_frames}")

    def _sample_indices(total_frames: int) -> np.ndarray:
        if total_frames <= 0:
            raise ValueError("Video has no frames")
        if total_frames >= num_frames:
            start = max((total_frames - num_frames) // 2, 0)
            return np.arange(start, start + num_frames, dtype=np.int64)

        indices = np.arange(total_frames, dtype=np.int64)
        pad = np.full(num_frames - total_frames, total_frames - 1, dtype=np.int64)
        return np.concatenate((indices, pad), axis=0)

    if not isinstance(video, (str, Path)):
        raise TypeError("transform_video expects a file path")

    video_path = str(video)
    frames = None
    decord_error = None
    try:
        from decord import VideoReader

        reader = VideoReader(video_path)
        print(len(reader))
        frames = reader.get_batch(_sample_indices(len(reader))).asnumpy()
    except Exception as exc:
        decord_error = exc

    if frames is None:
        try:
            import imageio.v2 as imageio

            reader = imageio.get_reader(video_path)
            all_frames = [frame for frame in reader]
            reader.close()
            all_frames = np.stack(all_frames, axis=0)
            frames = all_frames[_sample_indices(all_frames.shape[0])]
        except Exception as exc:
            raise RuntimeError(f"Failed to load video: {video_path}") from (decord_error or exc)

    video_tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div_(255.0)
    _, _, height, width = video_tensor.shape
    if resolution and resolution > 0:
        scale = float(resolution) / float(min(height, width))
    else:
        scale = 1.0
    new_height = max(16, int(round(height * scale / 16.0)) * 16)
    new_width = max(16, int(round(width * scale / 16.0)) * 16)

    if new_height != height or new_width != width:
        video_tensor = F.interpolate(
            video_tensor,
            size=(new_height, new_width),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )

    video_tensor = video_tensor.mul(2.0).sub(1.0)

    if add_batch_dim:
        video_tensor = video_tensor.unsqueeze(0)
    return video_tensor


def _to_uint8_image(image: torch.Tensor) -> Any:
    if image.ndim == 4:
        image = image[0]
    if image.ndim != 3:
        raise ValueError(f"Expected image tensor with shape [C, H, W], got {tuple(image.shape)}")

    image = image.detach().float().cpu().clamp(-1.0, 1.0)
    image = image.add(1.0).mul(0.5).mul(255.0).round().to(torch.uint8)
    return image.permute(1, 2, 0).numpy()


def _to_uint8_video(video: torch.Tensor) -> Any:
    if video.ndim == 5:
        video = video[0]
    if video.ndim != 4:
        raise ValueError(f"Expected video tensor with shape [T, C, H, W], got {tuple(video.shape)}")

    video = video.detach().float().cpu().clamp(-1.0, 1.0)
    video = video.add(1.0).mul(0.5).mul(255.0).round().to(torch.uint8)
    return video.permute(0, 2, 3, 1).numpy()


def save_image(image: torch.Tensor, save_path: Any) -> None:
    from pathlib import Path

    from PIL import Image

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(_to_uint8_image(image)).save(save_path)


def save_video(video: torch.Tensor, save_path: Any, fps: int = 8) -> None:
    from pathlib import Path

    import imageio.v2 as imageio

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    frames = _to_uint8_video(video)

    try:
        imageio.mimwrite(save_path, frames, fps=fps)
    except Exception:
        fallback_path = save_path.with_suffix(".gif")
        imageio.mimsave(fallback_path, frames, duration=1000 / max(fps, 1), loop=0)


@dataclass
class Config:
    encoder_size: str = "small"
    decoder_model: str = "vit_small_patch16_224"
    model_type: str = "shared"
    vocab_width: int = 96
    temporal_kernel_size: int = 4
    temporal_stride: int = 4
    causal_in_encoder: bool = True
    causal_in_decoder: bool = True

    proj_num_heads: int = 12
    use_cnn_unpatchify: bool = True

    # --- fields required by the RepWAM runtime ---
    z_dim: int = 96  # must equal vocab_width; set automatically in __post_init__
    scale_factor_spatial: int = 16   # = patch_size
    scale_factor_temporal: int = 4   # = temporal_stride

    # -- fields for latent dynamic model --
    dynamics_enable: bool = False
    action_dim: int = 4
    idm_depth: int = 4
    fdm_depth: int = 4
    idm_hidden_dim: int = 0
    fdm_hidden_dim: int = 0
    idm_use_local_matching: bool = True
    idm_matching_kernel_size: int = 5
    fdm_num_transport_groups: int = 4
    transport_kernel_size: int = 5

    latents_mean: List[float] = field(default_factory=lambda: [0.0] * 96)
    latents_std: List[float] = field(default_factory=lambda: [1.0] * 96)

    def __post_init__(self):
        # keep z_dim in sync with vocab_width
        self.z_dim = self.vocab_width
        # ensure latents_mean/std have the right length
        if len(self.latents_mean) != self.vocab_width:
            self.latents_mean = [0.0] * self.vocab_width
        if len(self.latents_std) != self.vocab_width:
            self.latents_std = [1.0] * self.vocab_width

    @classmethod
    def from_source(cls, source: Any = None) -> "Config":
        if isinstance(source, cls):
            return source

        data = _to_dict(source)
        if "encoder_model" in data and "encoder_size" not in data:
            data["encoder_size"] = data.pop("encoder_model")

        config_kwargs = {}
        for field in fields(cls):
            if field.name not in data:
                continue
            config_kwargs[field.name] = data[field.name]
        return cls(**config_kwargs)



class RepViTok(nn.Module):
    config_class = Config

    def __init__(
        self,
        config: Optional[Union[Config, Mapping[str, Any]]] = None,
        **kwargs: Any,
    ):
        super().__init__()

        config_data = _to_dict(config)
        config_data.update(kwargs)
        self.config = Config.from_source(config_data)

        if self.config.model_type not in {"image", "shared", "separate"}:
            raise ValueError(f"Unsupported model_type: {self.config.model_type}")

        source_quantizer = config_data.get("quantizer_type", "ln")
        if source_quantizer != "ln":
            raise NotImplementedError("The standalone VAE only supports quantizer_type='ln'")

        enc_cfg = vit_config(
            self.config.encoder_size,
            model_type=self.config.model_type,
            fpn_indices=None,
        )
        enc_cfg.temporal_kernel_size = self.config.temporal_kernel_size
        enc_cfg.temporal_stride = self.config.temporal_stride
        enc_cfg.temporal_pos_embed = False
        enc_cfg.use_rope = True
        enc_cfg.rope_theta = 10000.0

        self.encoder = PlainViTEncoder(enc_cfg)
        vit_dim = self.encoder.config.hidden_size
        self.student_patch_size = int(self.encoder.config.patch_size)

        self.decoder = PlainViTDecoder(
            self.config.decoder_model,
            out_channels=3,
            patch_size=self.student_patch_size,
            depths=(4, 2),
            drop_path=0.0,
            grad_ckpt=False,
            model_type=self.encoder.config.model_type,
            temporal_stride=self.encoder.config.temporal_stride,
            use_rope=True,
            rope_theta=self.encoder.config.rope_theta,
            use_cnn_unpatchify=self.config.use_cnn_unpatchify,
            stage_dims=[256, 128, 64]
        )
        self.causal_in_encoder = self.config.causal_in_encoder
        self.causal_in_decoder = self.config.causal_in_decoder
        self.quantizer_type = "ln"

        self.dynamics_enable = self.config.dynamics_enable
        if self.dynamics_enable:
            self.latent_dynamics = LatentDynamicsModel(
                token_dim=self.config.vocab_width,
                action_dim=self.config.action_dim,
                idm_depth=self.config.idm_depth,
                fdm_depth=self.config.fdm_depth,
                idm_hidden_dim=self.config.idm_hidden_dim,
                fdm_hidden_dim=self.config.fdm_hidden_dim,
                idm_use_local_matching=self.config.idm_use_local_matching,
                idm_matching_kernel_size=self.config.idm_matching_kernel_size,
                fdm_num_transport_groups=self.config.fdm_num_transport_groups,
                transport_kernel_size=self.config.transport_kernel_size,
            )

        vit_heads = max(1, vit_dim // 64)
        dec_heads = max(1, self.decoder.embed_dim // 64)
        self.quant_proj = nn.ModuleList([
            AttnProjection(vit_dim, vit_dim, vit_heads),
            AttnProjection(vit_dim, self.config.vocab_width, self.config.proj_num_heads),
        ])
        self.post_quant_proj = nn.ModuleList([
            AttnProjection(self.config.vocab_width, self.decoder.embed_dim, self.config.proj_num_heads),
            AttnProjection(self.decoder.embed_dim, self.decoder.embed_dim, dec_heads),
        ])

        self.quantizer = LNQuantizer(width=self.config.vocab_width)

    def _apply_proj(
        self,
        proj: Union[nn.Module, nn.ModuleList],
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if isinstance(proj, nn.ModuleList):
            for module in proj:
                x = module(x, attn_mask=attn_mask)
            return x
        return proj(x)

    def _get_grid(self, num_frames: int, height: int, width: int, is_video: bool) -> GridShape:
        patch_size = self.student_patch_size
        if height % patch_size != 0 or width % patch_size != 0:
            raise ValueError(
                f"Input size (H={height}, W={width}) must be divisible by patch_size={patch_size}"
            )

        if not is_video:
            return (1, height // patch_size, width // patch_size)
        if self.encoder.config.model_type == "image":
            return (num_frames, height // patch_size, width // patch_size)
        temporal_stride = getattr(self.encoder.config, "temporal_stride", 1)
        return ((num_frames - 1) // temporal_stride + 1, height // patch_size, width // patch_size)

    def _prepare_inputs(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, GridShape, int, bool]:
        if pixel_values.ndim == 4:
            _, _, height, width = pixel_values.shape
            grid = self._get_grid(num_frames=1, height=height, width=width, is_video=False)
            return pixel_values, grid, 1, False

        if pixel_values.ndim != 5:
            raise ValueError(
                "Expected image input [B, C, H, W] or video input [B, T, C, H, W]"
            )

        _, num_frames, _, height, width = pixel_values.shape
        pixel_values = pixel_values.permute(0, 2, 1, 3, 4).contiguous()
        grid = self._get_grid(num_frames=num_frames, height=height, width=width, is_video=True)
        return pixel_values, grid, num_frames, True

    def _make_projection_mask(
        self,
        grid: GridShape,
        device: torch.device,
        dtype: torch.dtype,
        causal: bool,
        use_attn_proj: bool,
    ) -> Optional[torch.Tensor]:
        if not use_attn_proj or grid[0] == 1:
            return None
        if not causal:
            return None
        return make_temporal_causal_mask(grid[0], grid[1] * grid[2], device, dtype)

    @staticmethod
    def _normalize_grid(grid: Any) -> GridShape:
        if grid is None:
            raise ValueError("decode requires grid=(T_tokens, H_tokens, W_tokens)")
        if len(grid) != 3:
            raise ValueError(f"grid must have length 3, got {grid}")
        return tuple(int(value) for value in grid)

    def _pack_latents(self, latents: torch.Tensor, grid: GridShape) -> EncodedLatents:
        batch_size, num_tokens, width = latents.shape
        t_tokens, h_tokens, w_tokens = grid

        if num_tokens != t_tokens * h_tokens * w_tokens:
            raise ValueError(f"Latent token count {num_tokens} does not match grid {grid}")
        if width != self.config.vocab_width:
            raise ValueError(
                f"Latent width {width} does not match vocab_width {self.config.vocab_width}"
            )

        latents = latents.view(batch_size, t_tokens, h_tokens, w_tokens, width)
        latents = latents.permute(0, 1, 4, 2, 3).reshape(batch_size, t_tokens * width, h_tokens, w_tokens)
        return latents.contiguous()

    def _unpack_latents(self, latents: EncodedLatents) -> Tuple[torch.Tensor, GridShape]:
        if latents.ndim != 4:
            raise ValueError(f"Latents must have shape [B, C, H, W], got {tuple(latents.shape)}")

        batch_size, channels, h_tokens, w_tokens = latents.shape
        width = self.config.vocab_width
        if channels % width != 0:
            raise ValueError(
                f"Latent channel count {channels} must be divisible by vocab_width {width}"
            )

        t_tokens = channels // width
        latents = latents.view(batch_size, t_tokens, width, h_tokens, w_tokens)
        latents = latents.permute(0, 1, 3, 4, 2).reshape(batch_size, t_tokens * h_tokens * w_tokens, width)
        return latents.contiguous(), (t_tokens, h_tokens, w_tokens)

    @staticmethod
    def _grid_is_video(grid: GridShape) -> bool:
        return int(grid[0]) > 1

    def _infer_num_frames(
        self,
        grid: GridShape,
        is_video: bool,
        num_frames: Optional[int] = None,
    ) -> int:
        if num_frames is not None:
            return int(num_frames)
        if not is_video:
            return 1
        if self.encoder.config.model_type == "image":
            return int(grid[0])
        temporal_stride = int(self.encoder.config.temporal_stride)
        return 1 + (int(grid[0]) - 1) * temporal_stride

    def _format_decoder_output(
        self,
        decoded: torch.Tensor,
        is_video: bool,
        num_frames: int,
    ) -> torch.Tensor:
        if is_video:
            decoded = decoded[:, :, :num_frames]
            return decoded.permute(0, 2, 1, 3, 4).contiguous()
        return decoded[:, :, -1]

    def _encode_latents(
        self,
        pixel_values: torch.Tensor,
        grid: GridShape,
        is_video: bool,
    ) -> torch.Tensor:
        enc_out = self.encoder(
            pixel_values,
            interpolate_pos_encoding=True,
            grid=grid,
            causal=self.causal_in_encoder,
        )
        enc_features = enc_out["features"]
        enc_mask = self._make_projection_mask(
            grid,
            enc_features.device,
            enc_features.dtype,
            causal=self.causal_in_encoder,
            use_attn_proj=is_video and isinstance(self.quant_proj, nn.ModuleList),
        )

        with torch.amp.autocast(device_type=enc_features.device.type, enabled=False):
            features_pre = self._apply_proj(self.quant_proj, enc_features, enc_mask)
            return self.quantizer(features_pre, False)[0]

    def encode(self, pixel_values: torch.Tensor) -> EncodedLatents:
        pixel_values, grid, _, is_video = self._prepare_inputs(pixel_values)
        latents = self._encode_latents(pixel_values, grid, is_video)
        return self._pack_latents(latents, grid)

    def _encode(self, pixel_values: torch.Tensor, **kwargs) -> torch.Tensor:
        """Encode interface expected by the RepWAM runtime.

        Args:
            pixel_values: (B, C, T, H, W) — channel-first video tensor.

        Returns:
            (B, vocab_width, T', H', W') tensor — the quantised latent.
            Unlike WAN VAE (which returns 2*z_dim for mu+logvar), RepViTok
            is an AE and returns the latent directly.
        """
        _, _, num_frames, height, width = pixel_values.shape
        grid = self._get_grid(num_frames=num_frames, height=height, width=width, is_video=True)
        latents = self._encode_latents(pixel_values, grid, is_video=True)

        # latents: (B, T'*H'*W', vocab_width) — reshape to 5D
        t_tok, h_tok, w_tok = grid
        batch_size = latents.shape[0]
        latents_5d = latents.view(batch_size, t_tok, h_tok, w_tok, self.config.vocab_width)
        latents_5d = latents_5d.permute(0, 4, 1, 2, 3).contiguous()  # (B, vocab_width, T', H', W')
        return latents_5d

    @property
    def dtype(self) -> torch.dtype:
        """Return the dtype of the first parameter (matches diffusers convention)."""
        return next(self.parameters()).dtype

    def clear_cache(self):
        """No-op — ViT encoder has no temporal cache to clear."""
        pass

    def _decode_latents(
        self,
        latents: torch.Tensor,
        grid: GridShape,
        is_video: Optional[bool] = None,
        num_frames: Optional[int] = None,
    ) -> torch.Tensor:
        grid = self._normalize_grid(grid)
        if is_video is None:
            is_video = self._grid_is_video(grid)
        num_frames = self._infer_num_frames(grid, is_video, num_frames)

        dec_mask = self._make_projection_mask(
            grid,
            latents.device,
            latents.dtype,
            causal=self.causal_in_decoder,
            use_attn_proj=isinstance(self.post_quant_proj, nn.ModuleList),
        )

        with torch.amp.autocast(device_type=latents.device.type, enabled=False):
            features_post = self._apply_proj(self.post_quant_proj, latents, dec_mask)

        decoded = self.decoder(
            features_post,
            grid=grid,
            causal=self.causal_in_decoder,
            is_video=is_video,
        ).float()
        return self._format_decoder_output(decoded, is_video=is_video, num_frames=num_frames)

    def decode(
        self,
        latents: EncodedLatents,
        return_dict: bool = True,
        **kwargs: Any,
    ) -> torch.Tensor | Tuple[torch.Tensor]:
        del kwargs
        if latents.ndim == 5:
            batch_size, channels, t_tokens, h_tokens, w_tokens = latents.shape
            if channels != self.config.vocab_width:
                raise ValueError(
                    f"Latent channel count {channels} does not match vocab_width {self.config.vocab_width}"
                )
            latents = latents.permute(0, 2, 1, 3, 4).reshape(
                batch_size,
                t_tokens * channels,
                h_tokens,
                w_tokens,
            )

        latents, grid = self._unpack_latents(latents)
        decoded = self._decode_latents(latents, grid)
        if return_dict:
            return decoded
        if decoded.ndim == 5:
            decoded = decoded.permute(0, 2, 1, 3, 4).contiguous()
        return (decoded,)

    def _decode(
        self,
        latents: EncodedLatents,
        **kwargs: Any,
    ) -> torch.Tensor | Tuple[torch.Tensor]:
        return self.decode(latents, **kwargs)

    def reconstruct(self, pixel_values: torch.Tensor) -> torch.Tensor:
        pixel_values, grid, num_frames, is_video = self._prepare_inputs(pixel_values)
        latents = self._encode_latents(pixel_values, grid, is_video)
        return self._decode_latents(latents, grid, is_video=is_video, num_frames=num_frames)

    def _encode_decode(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.reconstruct(pixel_values)

    @staticmethod
    def _looks_like_state_dict(candidate: Any) -> bool:
        if not isinstance(candidate, Mapping) or not candidate:
            return False
        return all(isinstance(key, str) for key in candidate.keys()) and any(
            torch.is_tensor(value) for value in candidate.values()
        )

    @classmethod
    def _extract_state_dict(cls, checkpoint: Mapping[str, Any], use_ema: bool) -> Dict[str, torch.Tensor]:
        if cls._looks_like_state_dict(checkpoint):
            return dict(checkpoint)

        preferred_keys = ["vae_ema", "vae", "state_dict", "model", "model_state_dict"]
        if not use_ema:
            preferred_keys[0], preferred_keys[1] = preferred_keys[1], preferred_keys[0]

        for key in preferred_keys:
            value = checkpoint.get(key)
            if cls._looks_like_state_dict(value):
                return dict(value)

        available = ", ".join(sorted(checkpoint.keys()))
        raise KeyError(
            f"Could not find a VAE state dict in checkpoint. Available top-level keys: {available}"
        )

    @staticmethod
    def _strip_known_prefixes(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        stripped = dict(state_dict)
        for prefix in ("vae.", "vae_ema.", "model."):
            if stripped and all(key.startswith(prefix) for key in stripped):
                stripped = {key[len(prefix):]: value for key, value in stripped.items()}
                break

        ignored_prefixes = (
            "teacher.",
            "distill_proj.",
            "deep_distill_proj.",
            "latent_dit.",
        )
        cleaned = {}
        for key, value in stripped.items():
            key = key.replace("._checkpoint_wrapped_module.", ".")
            while key.startswith("module.") or key.startswith("_orig_mod."):
                key = key.split(".", 1)[1]
            if key.startswith(ignored_prefixes):
                continue
            if key in {"encoder.norm.weight", "encoder.norm.bias"}:
                continue
            cleaned[key] = value
        return cleaned

    @classmethod
    def from_pretrained(
        cls,
        pretrained_path: str,
        config: Optional[Config] = None,
        use_ema: bool = False,
        torch_dtype: Optional[torch.dtype] = None,
        torch_device: Optional[torch.device] = None,
    ) -> "RepViTok":
        checkpoint = torch.load(pretrained_path, map_location="cpu")

        resolved_config = Config.from_source(config)

        print(f"Loading VAE from '{pretrained_path}' with config: {resolved_config}, use_ema={use_ema}.")
        model = cls(resolved_config)
        state_dict = cls._strip_known_prefixes(cls._extract_state_dict(checkpoint, use_ema=use_ema))

        if resolved_config.dynamics_enable:
            has_dynamics = any(k.startswith("latent_dynamics.") for k in state_dict)
            if not has_dynamics:
                raise ValueError(
                    f"extract_action_latents=True but checkpoint '{pretrained_path}' "
                    f"does not contain latent_dynamics weights"
                )
            model.load_state_dict(state_dict, strict=False)
        else:
            state_dict = {k: v for k, v in state_dict.items() if not k.startswith("latent_dynamics.")}
            model.load_state_dict(state_dict, strict=True)
        model.eval()

        if torch_dtype is not None:
            model = model.to(dtype=torch_dtype)
        if torch_device is not None:
            model = model.to(device=torch_device)

        return model

    def forward(
        self,
        x: Union[torch.Tensor, EncodedLatents],
        mode: str = "reconstruct",
    ):
        mode = mode.lower()
        if mode not in _SUPPORTED_MODES:
            supported = ", ".join(sorted(_SUPPORTED_MODES))
            raise ValueError(f"Unsupported mode '{mode}'. Supported modes: {supported}")

        if mode == "encode":
            return self.encode(x)
        if mode == "decode":
            return self.decode(x)
        return self.reconstruct(x)
