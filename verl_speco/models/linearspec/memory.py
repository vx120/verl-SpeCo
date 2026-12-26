# SPDX-License-Identifier: Apache-2.0
"""Committed-prefix protocol and a Hugging Face reference producer.

An anchor a has a nonempty prefix [0,a). Never slice a final GDN state to
approximate an earlier anchor. Replay documents independently, including when
the source dataset was packed. KV tensors use [batch,kv_heads,time,head_dim].
"""

from dataclasses import dataclass
from contextlib import contextmanager
from types import SimpleNamespace

import torch


def text_model(target):
    model = target.model
    return getattr(model, "language_model", model)


def layer_map(config):
    if config.model_type != "qwen3_5_text":
        raise ValueError("LinearSpec currently supports Qwen3.5 text backbones only")
    start = config.num_hidden_layers - 4
    types = config.layer_types
    if start < 1 or types[start:] != ["linear_attention"] * 3 + ["full_attention"]:
        raise ValueError(
            "LinearSpec requires the final GDN/GDN/GDN/full-attention repeat"
        )
    previous = [i for i in range(start) if types[i] == "full_attention"]
    if not previous:
        raise ValueError("Entry projection requires an earlier full-attention layer")
    return start, previous[-1]


@dataclass(frozen=True)
class TargetMemory:
    """One document prefix per batch row, all with the same committed length.

    target_id identifies immutable weights/revision, not just a model family.
    text_mask restricts pointer matches to text, never image placeholder tokens.
    Positions for a new block are supplied separately to preserve MRoPE.
    """

    target_id: str
    layer_ids: tuple[int, ...]
    recurrent: tuple[torch.Tensor, ...]
    convolution: tuple[torch.Tensor, ...]
    keys: torch.Tensor
    values: torch.Tensor
    entry_rows: tuple[torch.Tensor, ...]
    token_ids: torch.Tensor
    text_mask: torch.Tensor

    @property
    def length(self):
        return self.token_ids.shape[1]

    def validate(self, config, target_id):
        start, _ = layer_map(config)
        batch, length = self.token_ids.shape
        if self.target_id != target_id or self.layer_ids != tuple(
            range(start, start + 4)
        ):
            raise ValueError("Target memory revision/layer mapping mismatch")
        if (
            not length
            or self.token_ids.dtype != torch.long
            or self.text_mask.dtype != torch.bool
        ):
            raise ValueError("Expected a nonempty committed document prefix")
        if self.text_mask.shape != self.token_ids.shape:
            raise ValueError("Invalid text mask")
        if self.keys.shape != (
            batch,
            config.num_key_value_heads,
            length,
            config.head_dim,
        ):
            raise ValueError("Invalid prefix KV shape")
        if self.values.shape != self.keys.shape or len(self.entry_rows) != 4:
            raise ValueError("Invalid prefix values or entry rows")
        row_shape = (batch, config.num_key_value_heads * config.head_dim)
        if any(x.shape != row_shape for x in self.entry_rows):
            raise ValueError("Invalid pre-RoPE entry rows")
        if len(self.recurrent) != 3 or len(self.convolution) != 3:
            raise ValueError("Expected three GDN states")
        channels = 2 * config.linear_num_key_heads * config.linear_key_head_dim
        channels += config.linear_num_value_heads * config.linear_value_head_dim
        for state, conv in zip(self.recurrent, self.convolution, strict=True):
            if state.shape != (
                batch,
                config.linear_num_value_heads,
                config.linear_key_head_dim,
                config.linear_value_head_dim,
            ):
                raise ValueError("Invalid GDN state layout (K,V order required)")
            if conv.shape != (batch, channels, config.linear_conv_kernel_dim):
                raise ValueError("Invalid GDN convolution history")
        floats = (
            *self.recurrent,
            *self.convolution,
            self.keys,
            self.values,
            *self.entry_rows,
        )
        if any(x.requires_grad or not torch.isfinite(x).all() for x in floats):
            raise ValueError("Target memory must be detached and finite")
        tensors = (*floats, self.token_ids, self.text_mask)
        if any(x.device != self.keys.device for x in tensors):
            raise ValueError("Target memory tensors must share a device")


class ScratchCache:
    """Duck-typed HF cache with out-of-place, differentiable GDN updates.

    Prefix KV storage is borrowed read-only. Only per-block GDN state/history
    are cloned. The HF attention interface concatenates temporary block KV;
    this reference implementation is not a zero-copy paged serving kernel.
    """

    def __init__(self, memory):
        self.layers = {
            i: SimpleNamespace(
                conv_states=c.clone(), recurrent_states=s.float().clone()
            )
            for i, c, s in zip(
                memory.layer_ids[:3], memory.convolution, memory.recurrent, strict=True
            )
        }
        self.keys, self.values = memory.keys, memory.values
        self.attention_layer = memory.layer_ids[-1]

    def has_previous_state(self, layer_idx):
        return layer_idx in self.layers

    def update_conv_state(self, state, layer_idx):
        self.layers[layer_idx].conv_states = state
        return state

    def update_recurrent_state(self, state, layer_idx):
        self.layers[layer_idx].recurrent_states = state
        return state

    def update(self, keys, values, layer_idx, *args, **kwargs):
        if layer_idx != self.attention_layer:
            raise ValueError("Unexpected target KV layer")
        return torch.cat((self.keys, keys), dim=2), torch.cat(
            (self.values, values), dim=2
        )


@contextmanager
def capture_entry_rows(target):
    model = text_model(target)
    start, previous = layer_map(model.config)
    rows, hooks = {}, []
    for index in (previous, start + 3):
        attn = model.layers[index].self_attn

        def key_hook(module, args, output, index=index):
            rows[(index, "k")] = output[:, -1].flatten(1).detach().clone()

        def value_hook(module, args, output, index=index):
            rows[(index, "v")] = output[:, -1].detach().clone()

        hooks.extend(
            (
                attn.k_norm.register_forward_hook(key_hook),
                attn.v_proj.register_forward_hook(value_hook),
            )
        )
    try:
        yield rows
    finally:
        for hook in hooks:
            hook.remove()


def snapshot_memory(target, cache, rows, input_ids, target_id, text_mask=None):
    model = text_model(target)
    start, previous = layer_map(model.config)
    if cache.get_seq_length() != input_ids.size(1):
        raise ValueError("Committed tokens and teacher cache length differ")
    full = cache.layers[start + 3]
    memory = TargetMemory(
        target_id,
        tuple(range(start, start + 4)),
        tuple(
            cache.layers[i].recurrent_states.detach().float().clone()
            for i in range(start, start + 3)
        ),
        tuple(
            cache.layers[i].conv_states.detach().clone()
            for i in range(start, start + 3)
        ),
        full.keys.detach(),
        full.values.detach(),
        tuple(rows[(i, kind)] for i in (previous, start + 3) for kind in ("k", "v")),
        input_ids.detach().clone(),
        torch.ones_like(input_ids, dtype=torch.bool)
        if text_mask is None
        else text_mask.detach().clone(),
    )
    memory.validate(model.config, target_id)
    return memory


@torch.no_grad()
def capture_prefix(
    target,
    input_ids,
    *,
    target_id,
    position_ids=None,
    inputs_embeds=None,
    text_mask=None,
    return_next_logits=False,
):
    """Replay exactly one committed prefix, including optional VLM embeddings.

    For a VLM, obtain fused image/text embeddings and MRoPE positions using its
    processor first. This routine calls its text backbone, not the vision tower.
    Hooks are removed even on failure. The producer must not run concurrently
    with another forward on the same teacher instance.
    """
    if not target_id or target.training:
        raise ValueError("Use an eval teacher and an immutable target_id")
    if input_ids.ndim != 2 or not input_ids.size(1):
        raise ValueError("A nonempty [batch,time] document prefix is required")
    if inputs_embeds is not None and text_mask is None:
        raise ValueError(
            "Fused embeddings require an explicit text_mask for the pointer"
        )
    with capture_entry_rows(target) as rows:
        result = text_model(target)(
            input_ids=input_ids if inputs_embeds is None else None,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            use_cache=True,
            return_dict=True,
        )
    memory = snapshot_memory(
        target, result.past_key_values, rows, input_ids, target_id, text_mask
    )
    if return_next_logits:
        return (
            memory,
            result.past_key_values,
            target.lm_head(result.last_hidden_state[:, -1]),
        )
    return memory, result.past_key_values


@torch.no_grad()
def prepare_example(
    target,
    input_ids,
    anchor,
    block_size,
    *,
    target_id,
    position_ids=None,
    inputs_embeds=None,
    text_mask=None,
):
    """Reference producer: prefix state is captured BEFORE teacher supervision.

    Each call is one document; pass packed documents as separate calls. Slots
    1..B-1 use greedy labels from teacher rows a..a+B-2. Future teacher inputs
    and labels never enter TargetMemory or the draft backbone.
    """
    if anchor < 1 or block_size < 2 or anchor + block_size > input_ids.size(1):
        raise ValueError("Anchor/block outside document, or missing predecessor")
    if text_mask is not None and not bool(
        text_mask[:, anchor : anchor + block_size].all()
    ):
        raise ValueError("Training anchors and supervised block slots must be text")

    def cut(value, lo, hi):
        return None if value is None else value[..., lo:hi]

    memory, cache = capture_prefix(
        target,
        input_ids[:, :anchor],
        target_id=target_id,
        position_ids=cut(position_ids, 0, anchor),
        inputs_embeds=None if inputs_embeds is None else inputs_embeds[:, :anchor],
        text_mask=None if text_mask is None else text_mask[:, :anchor],
    )
    model = text_model(target)
    start, _ = layer_map(model.config)
    features = []
    hook = model.layers[start].register_forward_pre_hook(
        lambda module, args: features.append(args[0].detach().clone())
    )
    positions = cut(position_ids, anchor, anchor + block_size)
    if positions is None:
        positions = torch.arange(anchor, anchor + block_size, device=input_ids.device)[
            None
        ].expand(input_ids.size(0), -1)
    try:
        output = model(
            input_ids=input_ids[:, anchor : anchor + block_size]
            if inputs_embeds is None
            else None,
            inputs_embeds=None
            if inputs_embeds is None
            else inputs_embeds[:, anchor : anchor + block_size],
            position_ids=positions,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
    finally:
        hook.remove()
    logits = target.lm_head(output.last_hidden_state[:, :-1])
    return dict(
        memory=memory,
        anchor_ids=input_ids[:, anchor],
        position_ids=positions,
        labels=logits.argmax(-1),
        entry_targets=features[0],
    )
