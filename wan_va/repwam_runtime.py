# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
"""RepWAM inference with causal video and action caches."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from einops import rearrange

try:
    from .modules.utils import (
        build_streaming_vae,
        load_text_encoder,
        load_tokenizer,
        load_transformer,
        load_vae,
        prepare_vae_input,
    )
    from .utils import FlowMatchScheduler, data_seq_to_patch, get_mesh_id
except ImportError:  # direct ``python wan_va/wan_va_server.py`` execution
    from modules.utils import (
        build_streaming_vae,
        load_text_encoder,
        load_tokenizer,
        load_transformer,
        load_vae,
        prepare_vae_input,
    )
    from utils import FlowMatchScheduler, data_seq_to_patch, get_mesh_id


class RepWAMRuntime:
    def __init__(self, config):
        self.config = config
        self.device = torch.device(f"cuda:{getattr(config, 'local_rank', 0)}")
        self.dtype = config.param_dtype
        self.transformer = load_transformer(
            config.transformer_path,
            torch_dtype=self.dtype,
            torch_device=self.device,
            model_flavor=config.model_flavor,
            attn_mode="flex",
            attn_window=config.attn_window,
            frame_chunk_size=config.frame_chunk_size,
            fully_share=config.share_weights,
            attn_moe=config.attn_moe,
            action_dim=config.action_dim,
        ).eval()
        self.vae = load_vae(
            config.vae_path,
            self.dtype,
            self.device,
            vae_type=config.vae_type,
            repvitok_vocab_width=config.repvitok_vocab_width,
            repvitok_proj_num_heads=config.repvitok_proj_num_heads,
            repvitok_use_cnn_unpatchify=config.repvitok_use_cnn_unpatchify,
        ).eval()
        self.tokenizer = load_tokenizer(
            config.tokenizer_path,
            text_encoder_type=config.text_encoder_type,
        )
        self.text_encoder = load_text_encoder(
            config.text_encoder_path,
            self.dtype,
            self.device,
            text_encoder_type=config.text_encoder_type,
        ).eval()
        self.streaming_vaes = {
            key: build_streaming_vae(self.vae, config)
            for key in config.obs_cam_keys
        }
        self.video_scheduler = FlowMatchScheduler(shift=config.snr_shift)
        self.action_scheduler = FlowMatchScheduler(shift=config.action_snr_shift)
        self.condition_latents = None
        self.prompt_embeds = None

    @classmethod
    def from_components(cls, config, transformer, vae=None, tokenizer=None, text_encoder=None):
        runtime = cls.__new__(cls)
        runtime.config = config
        runtime.device = next(transformer.parameters()).device
        runtime.dtype = next(transformer.parameters()).dtype
        runtime.transformer = transformer
        runtime.vae = vae
        runtime.tokenizer = tokenizer
        runtime.text_encoder = text_encoder
        runtime.streaming_vaes = (
            {key: build_streaming_vae(vae, config) for key in config.obs_cam_keys}
            if vae is not None
            else {}
        )
        runtime.video_scheduler = FlowMatchScheduler(shift=config.snr_shift)
        runtime.action_scheduler = FlowMatchScheduler(shift=config.action_snr_shift)
        runtime.condition_latents = None
        runtime.prompt_embeds = None
        return runtime

    def reset(self):
        for wrapper in self.streaming_vaes.values():
            wrapper.clear_cache()
        if hasattr(self.transformer, "clean_cache"):
            self.transformer.clean_cache()
        elif hasattr(self.transformer, "clear_cache"):
            self.transformer.clear_cache("pos")
            if getattr(self, "negative_prompt_embeds", None) is not None:
                self.transformer.clear_cache("neg")
        self.prompt_embeds = None
        self.negative_prompt_embeds = None
        self.video_guidance_scale = getattr(self.config, "guidance_scale", 1.0)
        self.action_guidance_scale = getattr(self.config, "action_guidance_scale", 1.0)
        self.condition_latents = None
        self.latents = None
        self.actions = None
        self.chunk_idx = 0
        self.full_type_ids = None
        self.full_seq_ids = torch.zeros(0, dtype=torch.int, device=self.device)
        self.full_frame_ids = torch.zeros(0, dtype=torch.int, device=self.device)
        self.full_type_ids_last = None
        self.full_seq_ids_last = torch.zeros(
            0, dtype=torch.int, device=self.device
        )
        self.full_frame_ids_last = torch.zeros(
            0, dtype=torch.int, device=self.device
        )
        self._state = "READY_FOR_ACTION"

    @torch.no_grad()
    def encode_prompt(self, prompt):
        tokenizer = getattr(self.text_encoder, "tokenizer", self.tokenizer)
        model = getattr(self.text_encoder, "model", self.text_encoder)
        encoded = tokenizer(
            [prompt],
            padding="max_length",
            truncation=True,
            max_length=self.config.text_seq_len,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        output = model(**encoded, output_hidden_states=True)
        hidden = output.hidden_states[-1].to(self.device, self.dtype)
        return hidden

    @torch.no_grad()
    def encode_cameras(
        self,
        observations: Mapping[str, np.ndarray],
        *,
        correction: bool = False,
    ):
        latents = []
        camera_keys = self.config.obs_cam_keys
        if self.config.env_type == "robotwin_tshape" and len(camera_keys) != 3:
            raise ValueError(
                "robotwin_tshape expects head, left-wrist and right-wrist cameras"
            )
        for camera_index, camera_key in enumerate(camera_keys):
            if camera_key not in observations:
                raise KeyError(f"Missing camera observation {camera_key!r}")
            if self.config.env_type == "robotwin_tshape" and camera_index > 0:
                target_height = self.config.height // 2
                target_width = self.config.width // 2
            else:
                target_height = self.config.height
                target_width = self.config.width
            pixels = prepare_vae_input(
                observations[camera_key],
                target_height,
                target_width,
                self.device,
                self.dtype,
                camera_key,
            )
            wrapper = self.streaming_vaes[camera_key]
            if correction:
                latent = wrapper.encode_correction_chunk(
                    pixels, self.config.frame_chunk_size
                )
            else:
                latent = wrapper.encode_chunk(pixels)
            mean = torch.as_tensor(
                self.vae.config.latents_mean, device=latent.device, dtype=latent.dtype
            ).view(1, -1, 1, 1, 1)
            std = torch.as_tensor(
                self.vae.config.latents_std, device=latent.device, dtype=latent.dtype
            ).view(1, -1, 1, 1, 1)
            latents.append((latent - mean) / std)

        if self.config.env_type == "robotwin_tshape":
            # Place the two half-resolution wrist views above the head view.
            wrist_latent = torch.cat(latents[1:], dim=-1)
            return torch.cat([wrist_latent, latents[0]], dim=-2)

        # Other multi-camera environments concatenate full-resolution streams
        # horizontally, matching their training-time layout.
        return torch.cat(latents, dim=-1)

    def _joint_input(
        self,
        noisy_latents,
        condition_latents,
        noisy_actions,
        condition_actions,
        text_emb,
        video_timestep,
        action_timestep,
    ):
        if noisy_latents.shape[0] != 1:
            raise ValueError("RepWAM FlexAttention inference requires batch_size=1")
        patch = self.transformer.model_args.patch_size
        _, _, frames, height, width = noisy_latents.shape
        _, _, action_frames, action_height, action_width = noisy_actions.shape
        latent_grid = get_mesh_id(
            frames // patch[0], height // patch[1], width // patch[2], 0
        ).to(self.device).int()
        action_grid = get_mesh_id(
            action_frames,
            action_height,
            action_width,
            1,
        ).to(self.device).int()
        video_timestep = torch.as_tensor(video_timestep, device=self.device).float()
        action_timestep = torch.as_tensor(action_timestep, device=self.device).float()
        video_timestep = video_timestep.expand(frames)
        action_timestep = action_timestep.expand(action_frames)
        zeros_video = torch.zeros_like(video_timestep)
        zeros_action = torch.zeros_like(action_timestep)
        return {
            "latent_res_lst": [{
                "noisy_latents": noisy_latents,
                "latent": condition_latents,
                "timesteps": video_timestep,
                "cond_timesteps": zeros_video,
            }],
            "action_res_lst": [{
                "noisy_latents": noisy_actions,
                "latent": condition_actions,
                "timesteps": action_timestep,
                "cond_timesteps": zeros_action,
            }],
            "latent_grid_id": [latent_grid],
            "action_grid_id": [action_grid],
            "latent_seq_id": torch.zeros(latent_grid.shape[1], dtype=torch.int, device=self.device),
            "action_seq_id": torch.zeros(action_grid.shape[1], dtype=torch.int, device=self.device),
            "latent_frame_id": (latent_grid[0] // self.config.frame_chunk_size) * 2,
            "action_frame_id": (action_grid[0] // self.config.frame_chunk_size) * 2 + 1,
            "text_cross_seq_id": torch.zeros(text_emb.shape[1], dtype=torch.int, device=self.device),
            "text_emb": text_emb,
            "attn_mode": "idm",
        }

    @torch.no_grad()
    def predict_flow(self, **kwargs):
        return self.transformer(self._joint_input(**kwargs), return_dict=False)

    def _set_guidance(self, request):
        video = float(request.get("video_guidance_scale", self.video_guidance_scale))
        action = float(request.get("action_guidance_scale", self.action_guidance_scale))
        if not all(math.isfinite(x) and x >= 0 for x in (video, action)):
            raise ValueError("Guidance scales must be finite and non-negative")
        if self.chunk_idx and self.negative_prompt_embeds is None and (video, action) != (1, 1):
            raise ValueError("Enable guidance on reset or before the first chunk")
        self.video_guidance_scale, self.action_guidance_scale = video, action

    def _empty_prompt(self, text_emb):
        path = getattr(self.config, "empty_text_emb_path", None)
        if path and Path(path).is_file():
            empty = torch.load(path, map_location="cpu", weights_only=True)
            if empty.ndim == 2:
                empty = empty.unsqueeze(0)
        else:
            empty = self.encode_prompt("")
        if empty.shape != text_emb.shape:
            raise ValueError(f"Empty prompt shape {empty.shape} differs from {text_emb.shape}")
        return empty.to(text_emb)

    def _guided_forward(self, inputs, *, scale=1.0, clean_window_cache=False, **kwargs):
        kwargs.update(return_dict=False, causal_infer=True)
        # Keep both caches in sync even when only one modality uses guidance.
        if scale != 1.0 or (self.negative_prompt_embeds is not None and kwargs["update_cache"]):
            uncond, *_ = self.transformer(
                {**inputs, "text_emb": self.negative_prompt_embeds},
                cache_name="neg", **kwargs,
            )
        # Window eviction trims all named caches, once both have been updated.
        pred, types, seq, frames = self.transformer(
            inputs, cache_name="pos", clean_window_cache=clean_window_cache, **kwargs,
        )
        if scale != 1.0:
            pred = uncond + scale * (pred - uncond)
        return pred, types, seq, frames

    @torch.no_grad()
    def sample_chunk(self, condition_latents, text_emb, num_steps=None):
        """Denoise video, commit its cache, then denoise actions."""
        if self.negative_prompt_embeds is None and (
            self.video_guidance_scale != 1.0 or self.action_guidance_scale != 1.0
        ):
            self.negative_prompt_embeds = self._empty_prompt(text_emb)
        frames = self.config.frame_chunk_size
        latent_height, latent_width = condition_latents.shape[-2:]
        latents = torch.randn(
            1,
            self.config.in_channels,
            frames,
            latent_height,
            latent_width,
            device=self.device,
            dtype=self.dtype,
        )
        actions = torch.randn(
            1,
            self.config.action_dim,
            frames,
            self.config.action_per_frame,
            1,
            device=self.device,
            dtype=self.dtype,
        )
        action_mask = torch.zeros(
            self.config.action_dim, dtype=torch.bool, device=self.device
        )
        action_mask[self.config.used_action_channel_ids] = True
        pad_noise = torch.randn_like(actions)[:, ~action_mask]
        if getattr(self.config, "zero_action_noise", False):
            actions.zero_()
            pad_noise.zero_()
        if getattr(self.config, "zero_action_padding", True):
            pad_noise.zero_()

        video_steps = num_steps or self.config.num_inference_steps
        self.video_scheduler.set_timesteps(video_steps)
        self.action_scheduler.set_timesteps(
            self.config.action_num_inference_steps
        )
        video_timesteps = torch.cat(
            [
                self.video_scheduler.timesteps,
                torch.zeros(1, dtype=self.video_scheduler.timesteps.dtype),
            ]
        )
        patch = self.transformer.model_args.patch_size

        for step_index, timestep in enumerate(video_timesteps):
            last_step = step_index == len(video_timesteps) - 1
            input_dict = {
                "latent_res_lst": {
                    "noisy_latents": latents,
                    "timesteps": timestep
                    * torch.ones(frames, dtype=torch.float32, device=self.device),
                }
            }
            if self.chunk_idx == 0:
                latent_cond = condition_latents[:, :, :1].to(self.dtype)
                input_dict["latent_res_lst"]["noisy_latents"][:, :, :1] = (
                    latent_cond
                )
                input_dict["latent_res_lst"]["timesteps"][:1].zero_()

            grid = get_mesh_id(
                frames // patch[0],
                latent_height // patch[1],
                latent_width // patch[2],
                0,
                1,
                frames * self.chunk_idx,
            ).to(self.device)
            input_dict["latent_grid_id"] = grid
            self._set_causal_metadata(
                input_dict,
                grid,
                self.full_seq_ids,
                self.full_frame_ids,
                2 * self.chunk_idx,
                text_emb,
            )
            video_pred, type_ids, seq_ids, frame_ids = self._guided_forward(
                input_dict,
                scale=1.0 if last_step else self.video_guidance_scale,
                full_type_ids=self.full_type_ids,
                update_cache=int(last_step),
                mode="forward_latent_only",
            )
            video_pred = data_seq_to_patch(
                patch,
                video_pred,
                frames,
                latent_height,
                latent_width,
            )
            if not last_step:
                latents = self.video_scheduler.step(
                    video_pred, timestep, latents
                )
            if self.chunk_idx == 0:
                latents[:, :, :1] = latent_cond

        self.full_type_ids_last = (
            None if self.full_type_ids is None else self.full_type_ids.clone()
        )
        self.full_seq_ids_last = self.full_seq_ids.clone()
        self.full_frame_ids_last = self.full_frame_ids.clone()
        self.full_type_ids = type_ids
        self.full_seq_ids = seq_ids
        self.full_frame_ids = frame_ids

        for timestep in self.action_scheduler.timesteps:
            action_input = actions
            action_input[:, ~action_mask] = self.action_scheduler.add_noise(
                torch.zeros_like(action_input[:, ~action_mask]),
                pad_noise,
                timestep,
                t_dim=2,
            )
            input_dict = {
                "action_res_lst": {
                    "noisy_latents": action_input,
                    "timesteps": timestep
                    * torch.ones(frames, dtype=torch.float32, device=self.device),
                }
            }
            grid = get_mesh_id(
                frames,
                self.config.action_per_frame,
                1,
                1,
                1,
                frames * self.chunk_idx,
            ).to(self.device)
            input_dict["action_grid_id"] = grid
            self._set_causal_metadata(
                input_dict,
                grid,
                self.full_seq_ids,
                self.full_frame_ids,
                2 * self.chunk_idx + 1,
                text_emb,
            )
            action_pred, _, _, _ = self._guided_forward(
                input_dict,
                scale=self.action_guidance_scale,
                full_type_ids=self.full_type_ids,
                update_cache=0,
                mode="forward_action_only",
            )
            action_pred = rearrange(
                action_pred, "b (f n) c -> b c f n 1", f=frames
            )
            actions = self.action_scheduler.step(
                action_pred, timestep, actions
            )

        self.latents = latents.clone()
        self.actions = actions.clone()
        if self.chunk_idx == 0:
            self.actions[:, :, 0].zero_()
        self.actions[:, ~action_mask].zero_()
        return self.latents, self.actions

    def _set_causal_metadata(
        self,
        input_dict,
        grid,
        history_seq_ids,
        history_frame_ids,
        current_frame_id,
        text_emb,
    ):
        current_seq_ids = torch.zeros(
            grid.shape[1], dtype=torch.int, device=self.device
        )
        input_dict["history_seq_ids"] = history_seq_ids
        input_dict["encoder_seq_ids"] = torch.zeros(
            text_emb.shape[1], dtype=torch.int, device=self.device
        )
        input_dict["current_seq_ids"] = current_seq_ids
        input_dict["history_frame_ids"] = history_frame_ids
        input_dict["current_frame_ids"] = (
            torch.ones_like(current_seq_ids) * current_frame_id
        )
        input_dict["text_emb"] = text_emb

    @torch.no_grad()
    def apply_correction(self, observations, text_emb):
        if self.actions is None:
            raise ValueError("correction requested before an action chunk")
        camera_video = {
            key: np.stack([frame[key] for frame in observations], axis=0)
            for key in self.config.obs_cam_keys
        }
        corrected = self.encode_cameras(camera_video, correction=True)
        frames = self.config.frame_chunk_size
        if corrected.shape[2] != frames:
            raise ValueError(
                f"correction produced {corrected.shape[2]} latent frames; "
                f"expected {frames}"
            )
        patch = self.transformer.model_args.patch_size
        latent_grid = get_mesh_id(
            frames // patch[0],
            corrected.shape[-2] // patch[1],
            corrected.shape[-1] // patch[2],
            0,
            1,
            frames * self.chunk_idx,
        ).to(self.device)
        action_grid = get_mesh_id(
            frames,
            self.config.action_per_frame,
            1,
            1,
            1,
            frames * self.chunk_idx,
        ).to(self.device)
        input_dict = {
            "latent_res_lst": {
                "noisy_latents": corrected,
                "timesteps": torch.zeros(
                    frames, dtype=torch.float32, device=self.device
                ),
            },
            "action_res_lst": {
                "noisy_latents": self.actions,
                "timesteps": torch.zeros(
                    frames, dtype=torch.float32, device=self.device
                ),
            },
            "latent_grid_id": latent_grid,
            "action_grid_id": action_grid,
        }
        self._set_causal_metadata(
            input_dict,
            latent_grid,
            self.full_seq_ids_last,
            self.full_frame_ids_last,
            2 * self.chunk_idx,
            text_emb,
        )
        _, type_ids, seq_ids, frame_ids = self._guided_forward(
            input_dict,
            full_type_ids=self.full_type_ids_last,
            update_cache=3,
            mode="forward_latent_only",
        )
        self.full_type_ids = type_ids
        self.full_seq_ids = seq_ids
        self.full_frame_ids = frame_ids

        self._set_causal_metadata(
            input_dict,
            action_grid,
            self.full_seq_ids,
            self.full_frame_ids,
            2 * self.chunk_idx + 1,
            text_emb,
        )
        _, type_ids, seq_ids, frame_ids = self._guided_forward(
            input_dict,
            full_type_ids=self.full_type_ids,
            update_cache=1,
            mode="forward_action_only",
            clean_window_cache=True,
        )
        self.full_type_ids = type_ids
        self.full_seq_ids = seq_ids
        self.full_frame_ids = frame_ids
        self.chunk_idx += 1
        self._state = "READY_FOR_ACTION"

    def _postprocess_action(self, actions):
        actions = actions[0, ..., 0].float().cpu()
        q01 = torch.as_tensor(self.config.norm_stat["q01"]).view(-1, 1, 1)
        q99 = torch.as_tensor(self.config.norm_stat["q99"]).view(-1, 1, 1)
        actions = (actions + 1) * 0.5 * (q99 - q01 + 1e-6) + q01
        return actions[self.config.used_action_channel_ids].numpy()

    @torch.no_grad()
    def infer(self, request):
        """Websocket-policy compatible inference entrypoint."""
        if request.get("reset", False):
            self.reset()
            self._set_guidance(request)
            prompt = request.get("prompt")
            self.prompt_embeds = self.encode_prompt(prompt) if prompt else None
            return {}

        if request.get("compute_kv_cache", False):
            if self._state != "WAITING_FOR_CORRECTION":
                raise ValueError(
                    "compute_kv_cache requires a preceding action prediction"
                )
            observations = request.get("obs")
            if not isinstance(observations, list) or not observations:
                raise ValueError("correction obs must be a non-empty frame list")
            self.apply_correction(observations, self.prompt_embeds)
            return {}
        if self._state != "READY_FOR_ACTION":
            raise ValueError("apply the pending correction before the next action")

        self._set_guidance(request)
        observations = request.get("obs")
        if self.condition_latents is None and observations is not None:
            history = observations if isinstance(observations, list) else [observations]
            camera_video = {
                key: np.stack([frame[key] for frame in history], axis=0)
                for key in self.config.obs_cam_keys
            }
            self.condition_latents = self.encode_cameras(camera_video)
        if self.condition_latents is None:
            raise ValueError("No observations are available; send reset/obs first")
        if self.prompt_embeds is None:
            prompt = request.get("prompt", "")
            self.prompt_embeds = self.encode_prompt(prompt)
        latents, actions = self.sample_chunk(
            self.condition_latents,
            self.prompt_embeds,
            num_steps=request.get("num_inference_steps"),
        )
        self._state = "WAITING_FOR_CORRECTION"
        return {"action": self._postprocess_action(actions)}
