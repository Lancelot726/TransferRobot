"""pi0.5-style vision-language-action policy with LoRA adaptation.

Layout
------
prefix : PaliGemma (SigLIP vision tower + Gemma language model) encodes images
         and the instruction. The prefix is frozen except for LoRA factors.
suffix : a Gemma action expert of smaller width receives a state token and the
         noisy action chunk, and attends jointly to prefix and suffix tokens.
head   : flow matching predicts the velocity field; Euler integration with a
         small number of steps produces the action chunk.

The implementation keeps the pi0.5 conventions: block-causal attention
(prefix never sees suffix), 32-dimensional padded action vectors, ten-step flow
sampling and a discrete state input. The action expert is trained from scratch
while the PaliGemma backbone is adapted with LoRA.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .config import Pi05Config
from .corridor import corridor_terms
from .lora import freeze_backbone, inject_lora, lora_state_dict

try:
    from transformers import AutoTokenizer, GemmaConfig, PaliGemmaForConditionalGeneration
    from transformers.models.gemma.modeling_gemma import GemmaDecoderLayer, GemmaRMSNorm
except ImportError as error:  # pragma: no cover - surfaced when serving without deps
    raise ImportError(
        "pi0.5 policy requires transformers>=4.45; install requirements.txt"
    ) from error


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rope(
    tensor: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    batch, heads, length, _ = tensor.shape
    tensor = tensor.transpose(1, 2)
    cos = cos[:, :, None, :].repeat(1, 1, heads, 1)
    sin = sin[:, :, None, :].repeat(1, 1, heads, 1)
    rotated = tensor * cos + _rotate_half(tensor) * sin
    return rotated.transpose(1, 2)


def _repeat_kv(hidden_states: torch.Tensor, repeats: int) -> torch.Tensor:
    if repeats == 1:
        return hidden_states
    batch, heads, length, dim = hidden_states.shape
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, heads, repeats, length, dim)
    return hidden_states.reshape(batch, heads * repeats, length, dim)


def _sinusoidal_time(time: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    exponent = -math.log(10000.0) * torch.arange(half, device=time.device, dtype=torch.float32)
    exponent = exponent / max(half - 1, 1)
    angles = time.float()[:, None] * exponent.exp()[None, :]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


def _resize_with_pad(image: Image.Image, size: int) -> Image.Image:
    width, height = image.size
    ratio = max(width / size, height / size)
    resized = image.resize((max(1, int(width / ratio)), max(1, int(height / ratio))), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(resized, ((size - resized.size[0]) // 2, (size - resized.size[1]) // 2))
    return canvas


class Pi05Policy(nn.Module):
    def __init__(self, config: Pi05Config, load_backbone: bool = True) -> None:
        super().__init__()
        self.config = config
        self.norm_stats: dict[str, Any] = {}

        if not load_backbone:
            raise ValueError("pi0.5 policy requires the PaliGemma backbone")

        self.paligemma = PaliGemmaForConditionalGeneration.from_pretrained(
            config.vlm_name_or_path,
            torch_dtype=torch.float32,
        )
        self.language_model = self.paligemma.model.language_model
        self.vision_tower = self.paligemma.model.vision_tower
        self.projector = self.paligemma.model.multi_modal_projector
        self.tokenizer = AutoTokenizer.from_pretrained(config.vlm_name_or_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"

        prefix_width = self.language_model.config.hidden_size
        expert_cfg = GemmaConfig(
            vocab_size=len(self.tokenizer),
            hidden_size=config.action_expert.hidden_size,
            intermediate_size=config.action_expert.intermediate_size,
            num_hidden_layers=config.action_expert.num_hidden_layers,
            num_attention_heads=config.action_expert.num_attention_heads,
            num_key_value_heads=config.action_expert.num_key_value_heads,
            head_dim=config.action_expert.head_dim,
            rms_norm_eps=config.action_expert.rms_norm_eps,
            rope_theta=config.action_expert.rope_theta,
            max_position_embeddings=config.action_expert.max_position_embeddings,
            hidden_activation=config.action_expert.hidden_activation,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        expert_cfg._attn_implementation = "eager"
        prefix_kv_heads = self.language_model.config.num_key_value_heads
        prefix_head_dim = self.language_model.config.head_dim
        if prefix_kv_heads != expert_cfg.num_key_value_heads or prefix_head_dim != expert_cfg.head_dim:
            raise ValueError("action expert and PaliGemma must share key/value heads and head width")
        if self.language_model.config.num_attention_heads != expert_cfg.num_attention_heads:
            raise ValueError("action expert and PaliGemma must share the attention head count")
        self.action_expert = nn.ModuleList(
            [GemmaDecoderLayer(expert_cfg, layer_idx) for layer_idx in range(expert_cfg.num_hidden_layers)]
        )
        self.expert_norm = GemmaRMSNorm(expert_cfg.hidden_size, eps=expert_cfg.rms_norm_eps)
        self.expert_config = expert_cfg

        hidden = config.action_expert.hidden_size
        self.state_token_proj = nn.Linear(prefix_width, hidden)
        self.state_proj = nn.Linear(config.state_dim, hidden)
        self.action_in_proj = nn.Linear(config.max_action_dim, hidden)
        self.action_out_proj = nn.Linear(hidden, config.max_action_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )

        injected = inject_lora(
            self.language_model.layers,
            target_modules=config.lora.target_modules,
            rank=config.lora.rank,
            alpha=config.lora.alpha,
            dropout=config.lora.dropout,
        )
        injected += inject_lora(
            self.action_expert,
            target_modules=config.lora.target_modules,
            rank=config.lora.rank,
            alpha=config.lora.alpha,
            dropout=config.lora.dropout,
        )
        self.num_lora_layers = injected
        freeze_backbone(self)

    # ------------------------------------------------------------------ inputs

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def _prepare_images(self, examples: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, int]:
        def as_list(value: Any) -> list[Any]:
            return list(value) if isinstance(value, (list, tuple)) else [value]

        view_lists = [as_list(example["image"]) for example in examples]
        views = max(len(images) for images in view_lists)
        size = self.config.image_size
        pixel_values: list[list[torch.Tensor]] = []
        view_mask: list[list[float]] = []
        for images in view_lists:
            rows, mask = [], []
            for index in range(views):
                if index < len(images):
                    image = images[index]
                    if isinstance(image, np.ndarray):
                        image = Image.fromarray(image.astype(np.uint8))
                    image = _resize_with_pad(image.convert("RGB"), size)
                    array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
                    rows.append(torch.from_numpy(array).permute(2, 0, 1))
                    mask.append(1.0)
                else:
                    rows.append(torch.zeros(3, size, size))
                    mask.append(0.0)
            pixel_values.append(rows)
            view_mask.append(mask)
        pixels = torch.stack([torch.stack(row) for row in pixel_values]).to(self.device, self.dtype)
        return pixels, torch.tensor(view_mask, device=self.device), views

    def _prepare_text(self, examples: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.tokenizer(
            [example["lang"] for example in examples],
            padding="max_length",
            truncation=True,
            max_length=self.config.max_token_len,
            return_tensors="pt",
        )
        return encoded["input_ids"].to(self.device), encoded["attention_mask"].to(self.device)

    def _prefix(
        self,
        examples: list[dict[str, Any]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pixels, view_mask, views = self._prepare_images(examples)
        batch = pixels.shape[0]
        flat = pixels.reshape(batch * views, *pixels.shape[-3:])
        features = self.paligemma.model.get_image_features(flat)
        features = features.reshape(batch, -1, features.shape[-1]).to(self.dtype)
        image_mask = view_mask.repeat_interleave(features.shape[1] // views, dim=1)

        input_ids, text_mask = self._prepare_text(examples)
        text_emb = self.language_model.embed_tokens(input_ids).to(self.dtype)
        prefix = torch.cat([features, text_emb], dim=1)
        mask = torch.cat([image_mask, text_mask.to(image_mask.dtype)], dim=1)
        normalizer = self.language_model.config.hidden_size**0.5
        return prefix * normalizer, mask, features

    def _state_tokens(
        self,
        examples: list[dict[str, Any]],
    ) -> tuple[torch.Tensor, int]:
        batch = len(examples)
        state = np.zeros((batch, self.config.state_dim), dtype=np.float32)
        for index, example in enumerate(examples):
            if "state" in example and example["state"] is not None:
                vector = np.asarray(example["state"], dtype=np.float32).reshape(-1)
                state[index, : min(vector.size, self.config.state_dim)] = vector[: self.config.state_dim]

        if self.config.discrete_state_input:
            bins = np.clip((state + 1.0) * 0.5, 0.0, 1.0)
            bins = np.rint(bins * (self.config.state_bins - 1)).astype(np.int64)
            tokens = torch.from_numpy(bins + self.config.state_token_offset).to(self.device)
            embedded = self.language_model.embed_tokens(tokens).to(self.dtype)
            return self.state_token_proj(embedded), tokens.shape[1]

        tensor = torch.from_numpy(state).to(self.device, self.dtype)
        return self.state_proj(tensor)[:, None, :], 1

    def _suffix(self, examples: list[dict[str, Any]], x_t: torch.Tensor, time: torch.Tensor) -> tuple[torch.Tensor, int]:
        state_tokens, state_len = self._state_tokens(examples)
        time_context = self.time_mlp(_sinusoidal_time(time, self.config.time_embed_dim).to(self.dtype))
        action_tokens = self.action_in_proj(x_t)
        action_tokens = action_tokens + time_context[:, None, :]
        return torch.cat([state_tokens, action_tokens], dim=1), state_len

    # ----------------------------------------------------------------- compute

    def _joint_layer(
        self,
        prefix_layer: GemmaDecoderLayer,
        expert_layer: GemmaDecoderLayer,
        prefix: torch.Tensor,
        suffix: torch.Tensor,
        mask: torch.Tensor,
        prefix_positions: torch.Tensor,
        suffix_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prefix_norm = prefix_layer.input_layernorm(prefix)
        suffix_norm = expert_layer.input_layernorm(suffix)
        prefix_attn, suffix_attn = prefix_layer.self_attn, expert_layer.self_attn

        query_prefix = prefix_attn.q_proj(prefix_norm)
        query_suffix = suffix_attn.q_proj(suffix_norm)
        key = torch.cat([prefix_attn.k_proj(prefix_norm), suffix_attn.k_proj(suffix_norm)], dim=1)
        value = torch.cat([prefix_attn.v_proj(prefix_norm), suffix_attn.v_proj(suffix_norm)], dim=1)

        head_dim = self.config.action_expert.head_dim
        def split(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.view(tensor.shape[0], tensor.shape[1], -1, head_dim).transpose(1, 2)

        query_prefix = split(query_prefix)
        query_suffix = split(query_suffix)
        key = split(key)
        value = split(value)

        prefix_cos, prefix_sin = prefix_attn.rotary_emb(prefix, prefix_positions)
        suffix_cos, suffix_sin = suffix_attn.rotary_emb(suffix, suffix_positions)
        query_prefix = _apply_rope(query_prefix, prefix_cos, prefix_sin, head_dim)
        query_suffix = _apply_rope(query_suffix, suffix_cos, suffix_sin, head_dim)
        prefix_key = _apply_rope(key[:, :, : prefix.shape[1]], prefix_cos, prefix_sin, head_dim)
        suffix_key = _apply_rope(key[:, :, prefix.shape[1] :], suffix_cos, suffix_sin, head_dim)
        key = torch.cat([prefix_key, suffix_key], dim=2)

        repeats = prefix_attn.num_key_value_groups
        key = _repeat_kv(key, repeats)
        value = _repeat_kv(value, repeats)
        scale = head_dim**-0.5
        out_prefix = F.scaled_dot_product_attention(query_prefix, key, value, attn_mask=mask, scale=scale)
        out_suffix = F.scaled_dot_product_attention(query_suffix, key, value, attn_mask=mask, scale=scale)
        out_prefix = out_prefix.transpose(1, 2).reshape(prefix.shape[0], prefix.shape[1], -1)
        out_suffix = out_suffix.transpose(1, 2).reshape(suffix.shape[0], suffix.shape[1], -1)

        prefix = prefix + prefix_attn.o_proj(out_prefix)
        suffix = suffix + suffix_attn.o_proj(out_suffix)
        prefix = prefix + prefix_layer.mlp(prefix_layer.post_attention_layernorm(prefix))
        suffix = suffix + expert_layer.mlp(expert_layer.post_attention_layernorm(suffix))
        return prefix, suffix

    def _attention_mask(self, prefix_mask: torch.Tensor, suffix_len: int) -> torch.Tensor:
        batch, prefix_len = prefix_mask.shape
        mask = torch.full(
            (batch, 1, prefix_len + suffix_len, prefix_len + suffix_len),
            torch.finfo(self.dtype).min,
            device=self.device,
            dtype=self.dtype,
        )
        prefix_bool = prefix_mask.to(torch.bool)
        prefix_bias = torch.where(
            prefix_bool[:, None, :],
            torch.zeros((), device=self.device, dtype=self.dtype),
            torch.full((), torch.finfo(self.dtype).min, device=self.device, dtype=self.dtype),
        )
        mask[:, 0, :prefix_len, :prefix_len] = prefix_bias
        mask[:, 0, prefix_len:, :prefix_len] = prefix_bias
        mask[:, 0, prefix_len:, prefix_len:] = 0
        return mask

    def _denoise(
        self,
        examples: list[dict[str, Any]],
        x_t: torch.Tensor,
        time: torch.Tensor,
        prefix_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if prefix_cache is None:
            prefix, prefix_mask, _ = self._prefix(examples)
            prefix_positions = torch.arange(prefix.shape[1], device=self.device)[None].expand(len(examples), -1)
        else:
            prefix, prefix_mask, prefix_positions = prefix_cache
        suffix, state_len = self._suffix(examples, x_t, time)
        batch = prefix.shape[0]
        mask = self._attention_mask(prefix_mask, suffix.shape[1])
        suffix_positions = torch.arange(suffix.shape[1], device=self.device)[None].expand(batch, -1)
        suffix = suffix * self.config.action_expert.hidden_size**0.5

        for prefix_layer, expert_layer in zip(self.language_model.layers, self.action_expert):
            prefix, suffix = self._joint_layer(
                prefix_layer,
                expert_layer,
                prefix,
                suffix,
                mask,
                prefix_positions,
                suffix_positions,
            )
        suffix = self.expert_norm(suffix)
        action_tokens = suffix[:, state_len:, :]
        return self.action_out_proj(action_tokens)

    # ------------------------------------------------------------------- train

    def forward(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch = len(examples)
        horizon = self.config.action_horizon
        actions = np.zeros((batch, horizon, self.config.max_action_dim), dtype=np.float32)
        for index, example in enumerate(examples):
            chunk = np.asarray(example["action"], dtype=np.float32)
            chunk = chunk[:horizon, : self.config.action_dim]
            actions[index, : chunk.shape[0], : chunk.shape[1]] = chunk
        actions = torch.from_numpy(actions).to(self.device, self.dtype)

        noise = torch.randn_like(actions)
        time = torch.distributions.Beta(1.5, 1.0).sample((batch,)).to(self.device, self.dtype)
        x_t = time[:, None, None] * noise + (1.0 - time[:, None, None]) * actions
        target = noise - actions
        prediction = self._denoise(examples, x_t, time)[:, :horizon, : self.config.action_dim]
        loss = F.mse_loss(prediction, target[:, :, : self.config.action_dim])
        terms = {"action_loss": loss}
        if self.config.use_corridor:
            predicted_actions = x_t[:, :horizon, : self.config.action_dim] - time[:, None, None] * prediction
            anchor_loss, corridor_loss = corridor_terms(
                predicted_actions,
                actions,
                anchor_count=self.config.anchor_count,
                radius=self.config.corridor_radius,
            )
            loss = (
                loss
                + self.config.anchor_weight * anchor_loss
                + self.config.corridor_weight * corridor_loss
            )
            terms = {
                "action_loss": loss,
                "anchor_loss": anchor_loss.detach(),
                "corridor_loss": corridor_loss.detach(),
            }
        return terms

    @torch.inference_mode()
    def predict_action(self, examples: list[dict[str, Any]] | None = None, **kwargs: Any) -> dict[str, np.ndarray]:
        if examples is None:
            raise ValueError("examples is required")
        steps = int(kwargs.get("num_ddim_steps", self.config.num_flow_steps))
        steps = max(1, steps)
        batch = len(examples)
        horizon = self.config.action_horizon
        prefix, prefix_mask, _ = self._prefix(examples)
        prefix_positions = torch.arange(prefix.shape[1], device=self.device)[None].expand(batch, -1)
        prefix_cache = (prefix, prefix_mask, prefix_positions)
        x_t = torch.randn(batch, horizon, self.config.max_action_dim, device=self.device, dtype=self.dtype)
        delta = -1.0 / steps
        for index in range(steps):
            time = torch.full((batch,), 1.0 - index / steps, device=self.device, dtype=self.dtype)
            x_t = x_t + self._denoise(examples, x_t, time, prefix_cache) * delta
        actions = x_t[:, :, : self.config.action_dim].float().cpu().numpy()
        return {"normalized_actions": actions}

    # --------------------------------------------------------------- checkpoint

    def save_checkpoint(self, path: str | Path, norm_stats: dict[str, Any] | None = None) -> None:
        payload = {
            "config": self.config.to_dict(),
            "norm_stats": norm_stats if norm_stats is not None else self.norm_stats,
            "state_dict": self.state_dict(),
        }
        torch.save(payload, Path(path))

    def save_lora(self, path: str | Path) -> None:
        torch.save(
            {"config": self.config.to_dict(), "lora": lora_state_dict(self)},
            Path(path),
        )

    def load_lora(self, path: str | Path) -> None:
        payload = torch.load(Path(path), map_location="cpu")
        state = lora_state_dict(self)
        missing = set(state) - set(payload["lora"])
        if missing:
            raise RuntimeError(f"LoRA adapter is missing {len(missing)} tensors")
        self.load_state_dict(payload["lora"], strict=False)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "cpu") -> "Pi05Policy":
        payload = torch.load(Path(path), map_location="cpu")
        config = Pi05Config.from_dict(payload.get("config", {}))
        policy = cls(config)
        policy.load_state_dict(payload["state_dict"], strict=True)
        policy.norm_stats = payload.get("norm_stats", {})
        policy.to(device)
        return policy

    def get_action_stats(self) -> dict[str, Any]:
        if not self.norm_stats:
            return {}
        key = next(iter(self.norm_stats))
        return self.norm_stats[key]["action"]

    @staticmethod
    def unnormalize(actions: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
        low, high = np.asarray(stats["q01"]), np.asarray(stats["q99"])
        mask = np.asarray(stats.get("mask", np.ones_like(low, dtype=bool)))
        actions = np.clip(actions, -1, 1)
        return np.where(mask, 0.5 * (actions + 1) * (high - low) + low, actions)
