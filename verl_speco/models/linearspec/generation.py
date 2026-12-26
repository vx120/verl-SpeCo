# SPDX-License-Identifier: Apache-2.0
"""Lossless greedy HF reference serving, with transactional GDN state commits.

Not a vLLM/SGLang binding or performance kernel. Verification uses a scratch
teacher cache and acceptance is committed by replaying only accepted tokens.
Cache.crop() is deliberately never used to roll back a recurrent state.
"""

from copy import copy
import json

import torch
from torch.nn import functional as F

from .memory import capture_entry_rows, capture_prefix, snapshot_memory, text_model


def fork_target_cache(cache):
    """Borrow immutable KV prefix, clone fixed-size mutable recurrent history."""
    scratch = copy(cache)
    scratch.layers = [copy(layer) for layer in cache.layers]
    for layer in scratch.layers:
        for name in ("conv_states", "recurrent_states"):
            value = getattr(layer, name, None)
            if value is not None:
                setattr(layer, name, value.clone())
    return scratch


class LinearSpecSession:
    """One request, batch size 1. The target alone owns persistent context KV.

    For multimodal input supply fused inputs_embeds/text_mask to prefill and
    explicit continued [3,1,B] MRoPE positions to every round. Reference text
    generation uses contiguous positions. No stochastic sampling is supported.
    """

    def __init__(self, target, draft, *, target_id):
        if target.training or draft.training:
            raise ValueError("Set target and draft to eval mode before serving")
        teacher_config = json.loads(json.dumps(text_model(target).config.to_dict()))
        saved_config = json.loads(json.dumps(draft.config.target_config))
        if teacher_config != saved_config:
            raise ValueError("Teacher architecture differs from draft checkpoint")
        if target_id != draft.config.target_id:
            raise ValueError("Teacher revision differs from draft checkpoint")
        self.target, self.draft = target, draft
        self.memory = self.cache = self.next_logits = None
        self.multimodal_positions = False

    @torch.no_grad()
    def prefill(
        self, input_ids, *, position_ids=None, inputs_embeds=None, text_mask=None
    ):
        if input_ids.size(0) != 1:
            raise ValueError("Reference serving supports one request per session")
        memory, cache, logits = capture_prefix(
            self.target,
            input_ids,
            target_id=self.draft.config.target_id,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            text_mask=text_mask,
            return_next_logits=True,
        )
        self.memory, self.cache, self.next_logits = memory, cache, logits
        self.multimodal_positions = inputs_embeds is not None or (
            position_ids is not None and position_ids.ndim == 3
        )

    @torch.no_grad()
    def round(self, *, position_ids=None, max_tokens=None, eos_token_id=None):
        if self.memory is None:
            raise ValueError("Prefill a request first")
        slots = self.draft.config.block_size
        if max_tokens is not None and max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if position_ids is None:
            if self.multimodal_positions:
                raise ValueError("Supply the target's continued MRoPE positions")
            position_ids = torch.arange(
                self.memory.length,
                self.memory.length + slots,
                device=self.memory.keys.device,
            )[None]
        anchor = self.next_logits.argmax(-1)
        proposal = self.draft(self.memory, anchor, position_ids)["tokens"]
        block = torch.cat((anchor[:, None], proposal), 1)
        verified = text_model(self.target)(
            input_ids=block,
            position_ids=position_ids,
            past_key_values=fork_target_cache(self.cache),
            use_cache=True,
            return_dict=True,
        )
        logits = self.target.lm_head(verified.last_hidden_state)
        matches = (proposal == logits[:, :-1].argmax(-1)).long().cumprod(1)
        accepted = int(matches.sum())
        count = min(accepted + 1, max_tokens or slots)
        eos_ids = (
            []
            if eos_token_id is None
            else ([eos_token_id] if isinstance(eos_token_id, int) else eos_token_id)
        )
        for index, token in enumerate(block[0, :count].tolist()):
            if token in eos_ids:
                count = index + 1
                break
        committed = block[:, :count]
        # Replay on a second fork; even a failed commit leaves this session intact.
        with capture_entry_rows(self.target) as rows:
            result = text_model(self.target)(
                input_ids=committed,
                position_ids=position_ids[..., :count],
                past_key_values=fork_target_cache(self.cache),
                use_cache=True,
                return_dict=True,
            )
        token_ids = torch.cat((self.memory.token_ids, committed), 1)
        mask = F.pad(self.memory.text_mask, (0, count), value=True)
        memory = snapshot_memory(
            self.target,
            result.past_key_values,
            rows,
            token_ids,
            self.draft.config.target_id,
            mask,
        )
        self.memory, self.cache = memory, result.past_key_values
        self.next_logits = self.target.lm_head(result.last_hidden_state[:, -1])
        return dict(tokens=committed, accepted=count - 1, proposed=slots - 1)

    @torch.no_grad()
    def generate(self, max_new_tokens, *, eos_token_id=None):
        if max_new_tokens < 1 or self.memory is None:
            raise ValueError("Prefill first and request a positive token count")
        chunks, length = [], 0
        eos_ids = (
            []
            if eos_token_id is None
            else ([eos_token_id] if isinstance(eos_token_id, int) else eos_token_id)
        )
        while length < max_new_tokens:
            result = self.round(
                max_tokens=max_new_tokens - length, eos_token_id=eos_token_id
            )
            tokens = result["tokens"]
            chunks.append(tokens)
            length += tokens.size(1)
            if int(tokens[0, -1]) in eos_ids:
                break
        return torch.cat(chunks, 1)
