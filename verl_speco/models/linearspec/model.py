# SPDX-License-Identifier: Apache-2.0
"""LinearSpec paper §4 / Appendix B reference implementation.

Uses HF Qwen3.5 layers rather than the removed mamba2_block implementation.
No legacy draft-attention selection, target-init, or serving registry is changed.
"""

import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .memory import ScratchCache, layer_map, text_model
from .modules import EntryProjection, SequentialHead, SuccessorRead


@dataclass(frozen=True)
class LinearSpecConfig:
    target_config: dict
    target_id: str
    block_size: int = 16
    entry_rank: int = 256
    head_rank: int = 256
    successor_heads: int = 4
    successor_topk: int = 8
    successor_enabled: bool = True
    pointer_enabled: bool = True
    head_enabled: bool = True
    inherited_lr_scale: float = 0.1
    inherit_target_weights: bool = True
    feature_loss_weight: float = 0.1
    dpace_alpha: float = 0.5
    format_version: int = 1

    def __post_init__(self):
        for key in (
            "block_size",
            "entry_rank",
            "head_rank",
            "successor_heads",
            "successor_topk",
        ):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"Invalid {key}")
        if self.block_size < 2 or not self.target_id or self.format_version != 1:
            raise ValueError("Invalid LinearSpec config/version/target revision")
        if not 0 < self.inherited_lr_scale <= 1 or self.feature_loss_weight < 0:
            raise ValueError("Invalid LinearSpec learning rate or feature loss weight")
        if not 0 <= self.dpace_alpha <= 1:
            raise ValueError("Invalid D-PACE alpha")
        if type(self.inherit_target_weights) is not bool:
            raise ValueError("inherit_target_weights must be a bool")


def hf_config(values):
    # This adapter uses the past_key_values/cache layer ABI from HF 5.12.
    # Fail explicitly rather than corrupting a GDN state on another cache ABI.
    from packaging.version import Version
    import transformers
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    if not Version("5.12.1") <= Version(transformers.__version__) < Version("5.13"):
        raise ImportError(
            "LinearSpec requires transformers>=5.12.1,<5.13 (tested 5.12.1)"
        )
    config = Qwen3_5TextConfig.from_dict(deepcopy(values))
    config._attn_implementation = "sdpa"
    layer_map(config)
    return config


class LinearSpecModel(nn.Module):
    def __init__(self, config: LinearSpecConfig):
        super().__init__()
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5DecoderLayer,
            Qwen3_5RMSNorm,
            Qwen3_5TextRotaryEmbedding,
        )

        self.config = config
        self.target_config = hf_config(config.target_config)
        c = self.target_config
        start, _ = layer_map(c)
        self.layers = nn.ModuleList(
            Qwen3_5DecoderLayer(c, i) for i in range(start, start + 4)
        )
        self.embedding = nn.Embedding(c.vocab_size, c.hidden_size)
        self.norm = Qwen3_5RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
        self.rotary = Qwen3_5TextRotaryEmbedding(c)
        channels = 2 * c.linear_num_key_heads * c.linear_key_head_dim
        channels += c.linear_num_value_heads * c.linear_value_head_dim
        entry_width = (
            c.hidden_size + 4 * c.num_key_value_heads * c.head_dim + 3 * channels
        )
        self.entry = EntryProjection(
            entry_width, c.hidden_size, config.block_size, config.entry_rank
        )
        self.successor = SuccessorRead(c, config.successor_heads, config.successor_topk)
        self.head = SequentialHead(c, config.head_rank)
        self._freeze_target_paths()

    def _freeze_target_paths(self):
        last = self.layers[-1]
        for module in (
            self.embedding,
            self.norm,
            self.lm_head,
            last.input_layernorm,
            last.self_attn.k_proj,
            last.self_attn.v_proj,
            last.self_attn.k_norm,
        ):
            module.requires_grad_(False)
        if not self.config.successor_enabled:
            self.successor.requires_grad_(False)
        if not self.config.head_enabled:
            self.head.requires_grad_(False)
        elif not self.config.pointer_enabled:
            self.head.pointer_gate.requires_grad_(False)
            self.head.pointer_value.requires_grad_(False)
            self.head.pointer_scale.requires_grad_(False)

    @classmethod
    def from_target(cls, target, *, target_id, **options):
        """Build the final repeat, optionally randomizing its trainable weights.

        Frozen embedding/norm/head and prefix-KV interface paths always retain
        target weights. ``inherit_target_weights=False`` ablates trainable
        backbone inheritance while keeping exact target state reuse enabled.
        """
        teacher = text_model(target)
        model = cls(LinearSpecConfig(teacher.config.to_dict(), target_id, **options))
        model.to(
            device=teacher.embed_tokens.weight.device,
            dtype=teacher.embed_tokens.weight.dtype,
        )
        start, _ = layer_map(teacher.config)
        if model.config.inherit_target_weights:
            for index, layer in enumerate(model.layers):
                layer.load_state_dict(
                    teacher.layers[start + index].state_dict(), strict=True
                )
        else:
            # Initialize the trainable backbone with HF's initializer, including
            # GDN time constants and zero-centered Qwen3.5 RMSNorm weights.
            model.layers.apply(target._init_weights)
            # Prefix KV still lives in the teacher's frozen coordinate system.
            # These paths are an interface requirement, not trainable inheritance.
            last, source = model.layers[-1], teacher.layers[start + 3]
            for destination, origin in (
                (last.input_layernorm, source.input_layernorm),
                (last.self_attn.k_proj, source.self_attn.k_proj),
                (last.self_attn.v_proj, source.self_attn.v_proj),
                (last.self_attn.k_norm, source.self_attn.k_norm),
            ):
                destination.load_state_dict(origin.state_dict(), strict=True)
        model.embedding.load_state_dict(teacher.embed_tokens.state_dict())
        model.norm.load_state_dict(teacher.norm.state_dict())
        model.lm_head.load_state_dict(target.lm_head.state_dict())
        return model

    def entry_features(self, memory, anchor_ids):
        return torch.cat(
            (
                self.embedding(anchor_ids),
                *memory.entry_rows,
                *(conv[:, :, -1] for conv in memory.convolution),
            ),
            dim=-1,
        )

    def backbone(self, entry_hidden, memory, position_ids, *, successor=None):
        """Continue scratch target states; never retain them across rounds."""
        memory.validate(self.target_config, self.config.target_id)
        batch, slots, hidden = entry_hidden.shape
        if (batch, slots, hidden) != (
            len(memory.token_ids),
            self.config.block_size,
            self.target_config.hidden_size,
        ):
            raise ValueError("Invalid block shape")
        if position_ids.shape not in ((batch, slots), (3, batch, slots)):
            raise ValueError("Expected text [N,B] or MRoPE [3,N,B] block positions")
        scratch = ScratchCache(memory)
        positions = self.rotary(entry_hidden, position_ids)
        # All prefix rows are visible, plus the causal triangle within this block.
        causal = torch.arange(memory.length + slots, device=entry_hidden.device)[
            None, :
        ]
        visible = (
            causal
            <= memory.length + torch.arange(slots, device=entry_hidden.device)[:, None]
        )
        mask = torch.zeros_like(visible, dtype=entry_hidden.dtype).masked_fill(
            ~visible, -torch.inf
        )[None, None]
        hidden_states = entry_hidden
        for layer in self.layers[:-1]:
            hidden_states = layer(
                hidden_states,
                position_embeddings=positions,
                past_key_values=scratch,
                attention_mask=None,
            )
        layer = self.layers[-1]
        normalized = layer.input_layernorm(hidden_states)
        mixed, _ = layer.self_attn(
            normalized,
            position_embeddings=positions,
            attention_mask=mask,
            past_key_values=scratch,
        )
        use_successor = (
            self.config.successor_enabled if successor is None else successor
        )
        if use_successor:
            mixed = mixed + self.successor(normalized, positions, memory)
        hidden_states = hidden_states + mixed
        hidden_states = hidden_states + layer.mlp(
            layer.post_attention_layernorm(hidden_states)
        )
        return self.norm(hidden_states)

    def forward(
        self,
        memory,
        anchor_ids,
        position_ids,
        labels=None,
        entry_targets=None,
        loss_mask=None,
    ):
        """Teacher forcing if labels are supplied, otherwise sequential greedy draft.

        Slot 0 contains the known anchor; only slots 1..B-1 produce predictions.
        The backbone never reads labels. In the head, slot j sees labels only
        through slot j-1. Returned tokens exclude the anchor.
        """
        memory.validate(self.target_config, self.config.target_id)
        batch, slots = len(memory.token_ids), self.config.block_size
        if anchor_ids.shape != (batch,) or anchor_ids.dtype != torch.long:
            raise ValueError("Expected one anchor token per document")
        if labels is not None and (
            labels.shape != (batch, slots - 1) or labels.dtype != torch.long
        ):
            raise ValueError("Invalid greedy label slots")
        if labels is not None and ((labels < 0) & (labels != -100)).any():
            raise ValueError("Labels must be token IDs or -100")
        entry_hidden = self.entry(self.entry_features(memory, anchor_ids))
        hidden = self.backbone(entry_hidden, memory, position_ids)
        history = torch.cat((memory.token_ids, anchor_ids[:, None]), 1)
        text_mask = torch.cat(
            (memory.text_mask, torch.ones_like(anchor_ids[:, None], dtype=torch.bool)),
            1,
        )
        previous = anchor_ids
        state = memory.recurrent[-1].float().clone()
        all_logits, predictions = [], []
        for slot in range(1, slots):
            logits = self.lm_head(hidden[:, slot])
            if self.config.head_enabled:
                read, state = self.head.step(hidden[:, slot], previous, state)
                if self.config.pointer_enabled:
                    logits = self.head.pointer(
                        hidden[:, slot], read, logits, history, text_mask, memory
                    )
                else:
                    logits = logits + self.head.logit_bias(read)
            predictions.append(logits.argmax(-1))
            all_logits.append(logits)
            previous = (
                predictions[-1]
                if labels is None
                else torch.where(
                    labels[:, slot - 1] >= 0, labels[:, slot - 1], predictions[-1]
                )
            )
            history = torch.cat((history, previous[:, None]), 1)
            text_mask = F.pad(text_mask, (0, 1), value=True)
        logits = torch.stack(all_logits, 1)
        result = dict(
            logits=logits,
            tokens=torch.stack(predictions, 1),
            hidden_states=hidden,
            entry_hidden=entry_hidden,
        )
        if labels is not None:
            from verl_speco.backends.dpace_loss import dpace_position_weights

            if entry_targets is None or entry_targets.shape != entry_hidden.shape:
                raise ValueError("Training requires detached true entry inputs [N,B,H]")
            valid = labels != -100
            if loss_mask is not None:
                if loss_mask.shape != labels.shape:
                    raise ValueError("Invalid loss mask")
                valid = valid & loss_mask.bool()
            ce = F.cross_entropy(
                logits.float().flatten(0, 1),
                labels.flatten(),
                reduction="none",
                ignore_index=-100,
            ).view_as(labels)
            weights = dpace_position_weights(
                ce.detach()[:, None],
                valid.float()[:, None],
                dpace_alpha=self.config.dpace_alpha,
            )[:, 0]
            token_loss = (ce * weights).sum() / valid.any(1).sum().clamp_min(1)
            feature = 1 - F.cosine_similarity(
                entry_hidden[:, 0].float(), entry_targets[:, 0].detach().float()
            )
            active = valid.any(1)
            feature_loss = (feature * active).sum() / active.sum().clamp_min(1)
            result.update(
                loss=token_loss + self.config.feature_loss_weight * feature_loss,
                token_loss=token_loss,
                feature_loss=feature_loss,
            )
        return result

    def parameter_groups(self, lr, weight_decay=0.01):
        inherited = (
            {id(p) for p in self.layers.parameters()}
            if self.config.inherit_target_weights
            else set()
        )
        groups = [
            dict(
                params=[],
                lr=lr * self.config.inherited_lr_scale,
                weight_decay=weight_decay,
                name="inherited",
            ),
            dict(params=[], lr=lr, weight_decay=weight_decay, name="new"),
        ]
        for param in self.parameters():
            if param.requires_grad:
                groups[0 if id(param) in inherited else 1]["params"].append(param)
        return groups

    def save_pretrained(self, path):
        from safetensors.torch import save_file

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text(
            json.dumps(asdict(self.config), indent=2), encoding="utf-8"
        )
        save_file(
            {k: v.detach().contiguous() for k, v in self.state_dict().items()},
            str(path / "model.safetensors"),
        )

    @classmethod
    def from_pretrained(cls, path, *, device="cpu", dtype=torch.float32):
        from safetensors.torch import load_file

        path = Path(path)
        model = cls(
            LinearSpecConfig(
                **json.loads((path / "config.json").read_text(encoding="utf-8"))
            )
        )
        model.to(device=device, dtype=dtype)
        model.load_state_dict(
            load_file(str(path / "model.safetensors"), device=str(device)), strict=True
        )
        return model
