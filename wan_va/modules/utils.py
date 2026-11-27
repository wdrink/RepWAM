# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
import json
import warnings
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import (
    AutoModel,
    AutoTokenizer,
    T5TokenizerFast,
    UMT5EncoderModel,
)

from .model import RepWAMModelArgs, RepWAMTransformer3DModel
from .vae import Config as RepViTokConfig, RepViTok


def load_vae(
    vae_path,
    torch_dtype,
    torch_device,
    vae_type="wan",
    **kwargs,
):
    if vae_type.lower() == "repvitok":
        config = RepViTokConfig(
            vocab_width=kwargs.get("repvitok_vocab_width", 96),
            proj_num_heads=kwargs.get("repvitok_proj_num_heads", 12),
            use_cnn_unpatchify=kwargs.get(
                "repvitok_use_cnn_unpatchify", True
            ),
            temporal_stride=4,
            scale_factor_spatial=16,
        )
        return RepViTok.from_pretrained(
            vae_path,
            config=config,
            torch_dtype=torch_dtype,
            torch_device=torch_device,
        )
    if vae_type.lower() != "wan":
        raise ValueError(f"Unsupported vae_type={vae_type!r}")
    from diffusers import AutoencoderKLWan

    vae = AutoencoderKLWan.from_pretrained(
        vae_path,
        torch_dtype=torch_dtype,
    )
    return vae.to(torch_device)


def load_text_encoder(
    text_encoder_path,
    torch_dtype,
    torch_device,
    text_encoder_type="umt5",
):
    if text_encoder_type.lower() == "plm3b":
        return load_plm3b(text_encoder_path, torch_dtype, torch_device)
    if text_encoder_type.lower() != "umt5":
        raise ValueError(
            f"Unsupported text_encoder_type={text_encoder_type!r}"
        )
    text_encoder = UMT5EncoderModel.from_pretrained(
        text_encoder_path,
        torch_dtype=torch_dtype,
    )
    return text_encoder.to(torch_device)


def load_tokenizer(tokenizer_path, text_encoder_type="umt5"):
    if text_encoder_type.lower() == "plm3b":
        return load_plm3b_tokenizer(tokenizer_path)
    if text_encoder_type.lower() != "umt5":
        raise ValueError(
            f"Unsupported text_encoder_type={text_encoder_type!r}"
        )
    tokenizer = T5TokenizerFast.from_pretrained(tokenizer_path, )
    return tokenizer


def load_transformer(
    transformer_path,
    torch_dtype,
    torch_device,
    model_flavor=None,
    **kwargs
):
    if model_flavor in {"repwam_1_3b", "repwam_5b"}:
        overrides = {
            key: kwargs.pop(key)
            for key in list(kwargs)
            if key in {
                "attn_window",
                "frame_chunk_size",
                "fully_share",
                "attn_moe",
                "action_dim",
            }
        }
        # RepWAM migration intentionally supports FlexAttention only.
        attn_mode = kwargs.pop("attn_mode", "flex")
        if attn_mode != "flex":
            raise ValueError("RepWAM transformer requires attn_mode='flex'")
        if kwargs:
            raise TypeError(
                f"Unexpected RepWAM loader arguments: {sorted(kwargs)}"
            )
        return load_repwam_checkpoint(
            transformer_path,
            model_flavor,
            torch_dtype=torch_dtype,
            torch_device=torch_device,
            overrides=overrides,
        )
    from .model import WanTransformer3DModel

    model = WanTransformer3DModel.from_pretrained(
        transformer_path,
        torch_dtype=torch_dtype,
        **kwargs
    )
    return model.to(torch_device)


def patchify(x, patch_size):
    if patch_size is None or patch_size == 1:
        return x
    batch_size, channels, frames, height, width = x.shape
    x = x.view(batch_size, channels, frames, height // patch_size, patch_size,
               width // patch_size, patch_size)
    x = x.permute(0, 1, 6, 4, 2, 3, 5).contiguous()
    x = x.view(batch_size, channels * patch_size * patch_size, frames,
               height // patch_size, width // patch_size)
    return x


class WanVAEStreamingWrapper:

    def __init__(self, vae_model):
        self.vae = vae_model
        self.encoder = vae_model.encoder
        self.quant_conv = vae_model.quant_conv

        if hasattr(self.vae, "_cached_conv_counts"):
            self.enc_conv_num = self.vae._cached_conv_counts["encoder"]
        else:
            count = 0
            for m in self.encoder.modules():
                if m.__class__.__name__ == "WanCausalConv3d":
                    count += 1
            self.enc_conv_num = count

        self.clear_cache()

    def clear_cache(self):
        self.feat_cache = [None] * self.enc_conv_num

    def encode_chunk(self, x_chunk):
        if hasattr(self.vae.config,
                   "patch_size") and self.vae.config.patch_size is not None:
            x_chunk = patchify(x_chunk, self.vae.config.patch_size)
        feat_idx = [0]
        out = self.encoder(x_chunk,
                           feat_cache=self.feat_cache,
                           feat_idx=feat_idx)
        enc = self.quant_conv(out)
        return enc


# -----------------------------------------------------------------------------
# RepWAM checkpoint loading
# -----------------------------------------------------------------------------

MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "repwam_1_3b": {
        "patch_size": (1, 2, 2),
        "num_attention_heads": 12,
        "attention_head_dim": 128,
        "in_channels": 96,
        "out_channels": 96,
        "text_dim": 3072,
        "ffn_dim": 8960,
        "num_layers": 30,
        "action_dim": 30,
        "fully_share": False,
        "attn_moe": False,
        "video_only": False,
        "attn_mode": "flex",
    },
    "repwam_5b": {
        "patch_size": (1, 2, 2),
        "num_attention_heads": 24,
        "attention_head_dim": 128,
        "in_channels": 96,
        "out_channels": 96,
        "text_dim": 3072,
        "ffn_dim": 14336,
        "num_layers": 30,
        "action_dim": 30,
        "fully_share": False,
        "attn_moe": False,
        "video_only": False,
        "attn_mode": "flex",
    },
}


def build_repwam_model(
    model_flavor: str,
    *,
    device: str | torch.device | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> RepWAMTransformer3DModel:
    if model_flavor not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown RepWAM model flavor {model_flavor!r}; "
            f"available: {sorted(MODEL_CONFIGS)}"
        )
    values = dict(MODEL_CONFIGS[model_flavor])
    if overrides:
        values.update(overrides)
    args = RepWAMModelArgs(**values)
    if device is None:
        return RepWAMTransformer3DModel(args)
    with torch.device(device):
        return RepWAMTransformer3DModel(args)


def _checkpoint_files(checkpoint_dir: Path) -> tuple[list[Path], set[str]]:
    index_path = checkpoint_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text())
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid or empty weight_map in {index_path}")
        names = sorted(set(weight_map.values()))
        files = [checkpoint_dir / name for name in names]
        expected = set(weight_map)
    else:
        candidates = sorted(checkpoint_dir.glob("*.safetensors"))
        if len(candidates) != 1:
            raise FileNotFoundError(
                f"Expected a sharded index or one safetensors file in {checkpoint_dir}"
            )
        files = candidates
        state = load_file(str(candidates[0]), device="cpu")
        expected = set(state)
        del state
    missing_files = [str(path) for path in files if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(f"Checkpoint shards are missing: {missing_files}")
    return files, expected


def infer_checkpoint_overrides(indexed_keys: set[str]) -> dict[str, Any]:
    """Infer structural toggles that differ across released checkpoints."""
    return {
        # The base 1.3B/5B releases have a bias-free action embedder, while
        # RobotWin 2.0 fine-tunes contain the bias parameter.
        "action_embedder_bias": "action_embedder.bias" in indexed_keys,
    }


def load_repwam_checkpoint(
    checkpoint_dir: str | Path,
    model_flavor: str,
    *,
    torch_dtype: torch.dtype | None = None,
    torch_device: str | torch.device = "cpu",
    overrides: Mapping[str, Any] | None = None,
) -> RepWAMTransformer3DModel:
    """Load an internal model-only checkpoint with exact key validation.

    Construction happens on ``meta`` so loading 5B does not allocate an extra
    randomly initialized copy. Shards are assigned one at a time on CPU and
    the completed model is converted only once to the requested dtype/device.
    """

    root = Path(checkpoint_dir)
    files, indexed_keys = _checkpoint_files(root)
    resolved_overrides = infer_checkpoint_overrides(indexed_keys)
    if overrides:
        resolved_overrides.update(overrides)
    model = build_repwam_model(
        model_flavor, device="meta", overrides=resolved_overrides
    )
    model_keys = set(model.state_dict())
    missing = model_keys - indexed_keys
    unexpected = indexed_keys - model_keys
    if missing or unexpected:
        raise RuntimeError(
            "RepWAM checkpoint key mismatch before loading: "
            f"missing={sorted(missing)[:20]} ({len(missing)} total), "
            f"unexpected={sorted(unexpected)[:20]} ({len(unexpected)} total)"
        )

    loaded: set[str] = set()
    for shard in files:
        shard_state = load_file(str(shard), device="cpu")
        duplicate = loaded.intersection(shard_state)
        if duplicate:
            raise RuntimeError(f"Duplicate checkpoint keys: {sorted(duplicate)[:20]}")
        result = model.load_state_dict(shard_state, strict=False, assign=True)
        shard_unexpected = set(result.unexpected_keys)
        if shard_unexpected:
            raise RuntimeError(
                f"Unexpected keys in {shard.name}: {sorted(shard_unexpected)[:20]}"
            )
        loaded.update(shard_state)
        del shard_state

    if loaded != model_keys:
        remaining = model_keys - loaded
        raise RuntimeError(f"Checkpoint did not populate keys: {sorted(remaining)[:20]}")
    if any(parameter.is_meta for parameter in model.parameters()):
        raise RuntimeError("Checkpoint load left meta parameters in the model")

    # RoPE frequency bases are non-persistent buffers, so they correctly do
    # not appear in the checkpoint index. Recreate them after meta loading.
    with torch.device("cpu"):
        rope_buffers = model.rope._precompute_freqs_base()
    model.rope.f_freqs_base = rope_buffers[0]
    model.rope.h_freqs_base = rope_buffers[1]
    model.rope.w_freqs_base = rope_buffers[2]
    remaining_meta_buffers = [
        name for name, value in model.named_buffers() if value.is_meta
    ]
    if remaining_meta_buffers:
        raise RuntimeError(
            f"Checkpoint load left meta buffers: {remaining_meta_buffers}"
        )

    if torch_dtype is not None:
        model = model.to(dtype=torch_dtype)
    model = model.to(torch_device)
    return model


# -----------------------------------------------------------------------------
# PLM3B text encoder
# -----------------------------------------------------------------------------

class HFTextEncoderWrapper(torch.nn.Module):
    def __init__(self, model_path, dtype=None, device=None):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )
        self.model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=dtype,
        )
        if device is not None:
            self.model = self.model.to(device)

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)


def load_plm3b(model_path, torch_dtype=None, torch_device=None):
    return HFTextEncoderWrapper(model_path, torch_dtype, torch_device)


def load_plm3b_tokenizer(model_path):
    return AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)



# -----------------------------------------------------------------------------
# RepViTok evaluation preprocessing
# -----------------------------------------------------------------------------

_warned_aspect_keys: set = set()
_logged_native_hw_keys: set = set()
# issues.md #18: also warn when the camera's native (H,W) CHANGES between
# calls (e.g., client swapped resolution mid-trajectory). Same-aspect but
# wrong absolute geometry won't trip the aspect warning, but a per-camera
# (H,W) consistency check catches it. Maps camera_key -> first-seen (H, W).
_first_native_hw: dict = {}


def _shape_normalize(x: torch.Tensor, camera_key: str) -> torch.Tensor:
    """Coerce accepted layouts into [1, C, T, H, W] with strict C==3 check.

    Accepted: HWC (3D), THWC (4D), CTHW (4D), BCTHW (5D, B==1).
    3D CHW is NOT accepted — callers must add the missing dim explicitly.
    """
    nd = x.ndim
    if nd == 3:
        # HWC: last dim must be 3.
        if x.shape[-1] != 3:
            raise ValueError(
                f"[prepare_vae_input/{camera_key}] 3D input must be HWC with C=3, "
                f"got shape {tuple(x.shape)} (3D CHW is not an accepted layout)"
            )
        x = x.permute(2, 0, 1).unsqueeze(0).unsqueeze(2)  # -> [1, C, 1, H, W]
    elif nd == 4:
        # Disambiguate THWC vs CTHW by checking the C position. C must be 3
        # in exactly one of the two candidate positions; ambiguity raises.
        is_thwc = (x.shape[-1] == 3)
        is_cthw = (x.shape[0] == 3)
        if is_thwc and not is_cthw:
            x = x.permute(3, 0, 1, 2).unsqueeze(0)  # THWC -> [1, C, T, H, W]
        elif is_cthw and not is_thwc:
            x = x.unsqueeze(0)  # CTHW -> [1, C, T, H, W]
        else:
            raise ValueError(
                f"[prepare_vae_input/{camera_key}] 4D input must be THWC (last=3) "
                f"or CTHW (first=3), unambiguously; got shape {tuple(x.shape)}"
            )
    elif nd == 5:
        # BCTHW with B==1 and C==3.
        if x.shape[0] != 1:
            raise ValueError(
                f"[prepare_vae_input/{camera_key}] 5D input must have B==1, "
                f"got shape {tuple(x.shape)}"
            )
        if x.shape[1] != 3:
            raise ValueError(
                f"[prepare_vae_input/{camera_key}] 5D input must be BCTHW with C=3, "
                f"got shape {tuple(x.shape)}"
            )
    else:
        raise ValueError(
            f"[prepare_vae_input/{camera_key}] unsupported ndim={nd}, shape="
            f"{tuple(x.shape)}; accepted: HWC, THWC, CTHW, BCTHW(B=1)"
        )
    return x


def prepare_vae_input(
    x,
    H_tgt: int,
    W_tgt: int,
    device,
    dtype,
    camera_key: str,
) -> torch.Tensor:
    """Normalize layout + range, then bilinear-resize to (H_tgt, W_tgt).

    Accepts uint8 in [H,W,C], [T,H,W,C], [C,T,H,W], or [B,C,T,H,W] with B==1.
    Returns float [1, C, T, H_tgt, W_tgt] in [-1, 1] on (device, dtype).
    Resize is `F.interpolate(..., mode='bilinear', align_corners=False)` to the
    exact target — no aspect-preserving short-side fit, no center crop. Off-
    aspect inputs are silently warped; callers are responsible for matching
    camera geometry to (H_tgt, W_tgt).
    Raises (with camera_key in the message) on: non-uint8 dtype, B>1, or
    channel dim != 3 in the inferred layout.
    """
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    if not isinstance(x, torch.Tensor):
        raise ValueError(
            f"[prepare_vae_input/{camera_key}] expected np.ndarray or torch.Tensor, "
            f"got {type(x).__name__}"
        )
    if x.dtype != torch.uint8:
        raise ValueError(
            f"[prepare_vae_input/{camera_key}] dtype must be uint8, got {x.dtype}; "
            f"clients must cast upstream"
        )

    x = _shape_normalize(x, camera_key)  # -> [1, C, T, H, W], uint8
    _, C, T, H, W = x.shape

    # Log native (incoming) resolution once per camera so launch-time parameter
    # mistakes (wrong camera config / wrong target H/W) surface immediately.
    if camera_key not in _logged_native_hw_keys:
        print(
            f"[prepare_vae_input/{camera_key}] native_hw=({H}, {W}) "
            f"target_hw=({H_tgt}, {W_tgt}) "
            f"resize={'no-op' if (H == H_tgt and W == W_tgt) else 'bilinear stretch'}",
            flush=True,
        )
        _logged_native_hw_keys.add(camera_key)

    # issues.md #18: same-aspect but wrong absolute geometry won't trip the
    # aspect check below (e.g., 448x640 vs 224x320 both have ratio 1.43).
    # Pin the first observed (H, W) per camera and warn if it ever changes.
    first_hw = _first_native_hw.get(camera_key)
    if first_hw is None:
        _first_native_hw[camera_key] = (H, W)
    elif first_hw != (H, W):
        warnings.warn(
            f"[prepare_vae_input/{camera_key}] native_hw changed from "
            f"{first_hw} to ({H}, {W}) mid-session. Reproducibility requires "
            f"a constant client camera geometry; check whether the client "
            f"swapped resolution or sent a wrong-stream frame.",
            stacklevel=2,
        )
        _first_native_hw[camera_key] = (H, W)

    x = x.to(device=device, dtype=dtype) / 127.5 - 1.0
    if H != H_tgt or W != W_tgt:
        # Warn once per camera_key when aspect ratio drifts materially from
        # target — direct stretch silently warps off-aspect geometry.
        in_ratio = W / H
        tgt_ratio = W_tgt / H_tgt
        if camera_key not in _warned_aspect_keys and abs(in_ratio - tgt_ratio) / tgt_ratio > 0.05:
            warnings.warn(
                f"[prepare_vae_input/{camera_key}] input aspect {W}x{H} "
                f"(ratio={in_ratio:.3f}) differs from target {W_tgt}x{H_tgt} "
                f"(ratio={tgt_ratio:.3f}) by >5%; bilinear resize will warp "
                f"camera geometry. Match client camera to target aspect for "
                f"best eval fidelity.",
                stacklevel=2,
            )
            _warned_aspect_keys.add(camera_key)
        # F.interpolate on a 5D tensor doesn't support bilinear; fold T into batch.
        x = x.permute(0, 2, 1, 3, 4).reshape(T, C, H, W)
        x = F.interpolate(x, size=(H_tgt, W_tgt), mode="bilinear", align_corners=False)
        x = x.reshape(1, T, C, H_tgt, W_tgt).permute(0, 2, 1, 3, 4).contiguous()
    return x


# -----------------------------------------------------------------------------
# RepViTok streaming wrappers
# -----------------------------------------------------------------------------

def is_repvitok_config(jc) -> bool:
    """Substring match mirrors `load_vae` semantics in models/base/vdm_utils.py."""
    vt = getattr(getattr(jc, "vdm", None), "vae_type", None) or ""
    return "repvitok" in vt.lower()


def vae_encode_to_latent(vae, enc_out: torch.Tensor) -> torch.Tensor:
    """Return RepViTok latents, accepting older 2*z tensors defensively."""
    z = int(vae.config.z_dim)
    c = int(enc_out.shape[1])
    if c == 2 * z:
        mu, _ = torch.chunk(enc_out, 2, dim=1)
        return mu
    if c == z:
        return enc_out
    raise ValueError(
        f"unexpected VAE output channels {c}; expected {z} (AE) or {2*z} (Gaussian)"
    )


class RepViTokFullWrapper:
    """Re-encode full pixel history every call; emit only the newest latent.

    Contract: requires a causal encoder (`vae.causal_in_encoder=True`). Under
    that contract, the returned latent equals a one-shot encode of the same
    prefix at the same time index. This is NOT pixel-lossless and NOT a
    rolling oracle over all latents — only the newest emitted latent is
    prefix-consistent.
    """

    def __init__(self, vae):
        if not getattr(vae, "causal_in_encoder", False):
            raise ValueError(
                "RepViTokFullWrapper requires a causal encoder "
                "(vae.causal_in_encoder=True); got False. With a non-causal "
                "encoder, earlier latents would silently change as history "
                "grows and the newest-latent-of-prefix invariant breaks."
            )
        self.vae = vae
        self._buf: list[torch.Tensor] = []

    def clear_cache(self) -> None:
        self._buf = []

    @torch.no_grad()
    def encode_chunk(self, x_chunk: torch.Tensor) -> torch.Tensor:
        for t in range(x_chunk.shape[2]):
            self._buf.append(x_chunk[:, :, t:t + 1])
        full = torch.cat(self._buf, dim=2)
        return self.vae._encode(full)[:, :, -1:]

    @torch.no_grad()
    def encode_correction_chunk(
        self, x_chunk: torch.Tensor, frame_chunk_size: int
    ) -> torch.Tensor:
        """Re-encode buffer including x_chunk and return last `frame_chunk_size` latents.

        Used by sync `compute_kv_cache=True` correction, which calls
        `update_cache=3` to replace the predicted chunk in KV cache with a real
        observed chunk. Replacement requires exactly `frame_chunk_size` latent
        frames — the newest-only output of `encode_chunk` would violate the
        same-length invariant and crash inside flex_attention.

        Causal-encoder contract still holds: the returned latents equal a
        one-shot encode of the same prefix at the same time indices.
        """
        for t in range(x_chunk.shape[2]):
            self._buf.append(x_chunk[:, :, t:t + 1])
        full = torch.cat(self._buf, dim=2)
        encoded = self.vae._encode(full)
        if encoded.shape[2] < frame_chunk_size:
            raise ValueError(
                f"encode_correction_chunk: buffer produced {encoded.shape[2]} "
                f"latent frames, need >= {frame_chunk_size}. Feed more pixel "
                f"history before requesting correction, or reduce frame_chunk_size."
            )
        return encoded[:, :, -frame_chunk_size:]


class RepViTokSlidingWrapper(RepViTokFullWrapper):
    """Bounded-memory: keep the last W raw frames; emit newest latent only.

    Window invariant: 1 <= W <= 100 and (W - 1) % 4 == 0 (matches RepViTok
    temporal_stride=4).
    """

    def __init__(self, vae, window_len: int):
        if not (1 <= window_len <= 100 and (window_len - 1) % 4 == 0):
            raise ValueError(
                f"window_len must be 1..100 and (W-1)%4==0; got {window_len}"
            )
        super().__init__(vae)
        self.W = window_len

    @torch.no_grad()
    def encode_chunk(self, x_chunk: torch.Tensor) -> torch.Tensor:
        for t in range(x_chunk.shape[2]):
            self._buf.append(x_chunk[:, :, t:t + 1])
        if len(self._buf) > self.W:
            self._buf = self._buf[-self.W:]
        window = torch.cat(self._buf, dim=2)
        return self.vae._encode(window)[:, :, -1:]

    @torch.no_grad()
    def encode_correction_chunk(
        self, x_chunk: torch.Tensor, frame_chunk_size: int
    ) -> torch.Tensor:
        """Sliding variant of correction-chunk encode; see RepViTokFullWrapper."""
        for t in range(x_chunk.shape[2]):
            self._buf.append(x_chunk[:, :, t:t + 1])
        if len(self._buf) > self.W:
            self._buf = self._buf[-self.W:]
        window = torch.cat(self._buf, dim=2)
        encoded = self.vae._encode(window)
        if encoded.shape[2] < frame_chunk_size:
            raise ValueError(
                f"encode_correction_chunk (sliding W={self.W}): window produced "
                f"{encoded.shape[2]} latent frames, need >= {frame_chunk_size}. "
                f"Increase repvitok_window_len or reduce frame_chunk_size."
            )
        return encoded[:, :, -frame_chunk_size:]


def validate_assembled_latent(
    latent: torch.Tensor, per_cam_w: int, n_cams: int, z_dim: int, env_type: str
) -> None:
    """Validate a multi-camera assembled RepViTok latent.

    Expected layout after width-concat of N camera latents on `[B,C,T,H,W]`:
    rank-5, batch=1, channels=z_dim, width=per_cam_w * N. Raises ValueError
    on mismatch. No-op for n_cams == 1.
    """
    if n_cams <= 1:
        return
    expected_w = per_cam_w * n_cams
    if (
        latent.dim() != 5 or latent.shape[0] != 1
        or latent.shape[1] != z_dim or latent.shape[-1] != expected_w
    ):
        raise ValueError(
            f"assembled RepViTok latent shape {tuple(latent.shape)} disagrees "
            f"with expected (1,{z_dim},T,H,{expected_w}) for env_type={env_type!r} "
            f"with {n_cams} cameras"
        )


def unpatchify(x, patch_size):
    """
    Args:
        x: [B, C * P * P, T, H // P, W // P]
        patch_size: P
    Returns:
        x: [B, C, T, H, W]
    """
    if patch_size is None or patch_size == 1:
        return x

    batch_size, channels, frames, height, width = x.shape

    orig_channels = channels // (patch_size * patch_size)
    x = x.view(batch_size, orig_channels, patch_size, patch_size, frames, height, width)
    x = x.permute(0, 1, 4, 5, 3, 6, 2).contiguous()
    x = x.view(batch_size, orig_channels, frames, height * patch_size, width * patch_size)

    return x


def build_streaming_vae(vae, config=None, *, mode=None, window_len=None):
    """Pick a RepViTok streaming wrapper from a LingBot-VA config.

    Explicit keyword arguments are useful for tests and small integrations;
    otherwise flat ``repvitok_streaming_*`` config fields are used.
    """
    if mode is None:
        mode = getattr(config, "repvitok_streaming_mode", "full")
    if window_len is None:
        window_len = getattr(config, "repvitok_window_len", 97)
    if mode == "full":
        return RepViTokFullWrapper(vae)
    if mode == "sliding":
        return RepViTokSlidingWrapper(vae, window_len)
    raise ValueError(f"bad repvitok_streaming_mode={mode!r}")
