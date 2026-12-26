# SPDX-License-Identifier: Apache-2.0
"""Entry regression, successor lookup, and the sequential GDN/pointer head."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class EntryProjection(nn.Module):
    def __init__(self, input_size, hidden_size, block_size, rank):
        super().__init__()
        self.register_buffer("mean", torch.zeros(input_size))
        self.register_buffer("std", torch.ones(input_size))
        self.encoder = nn.Linear(input_size, rank, bias=False)
        self.decoder = nn.Parameter(torch.empty(block_size, hidden_size, rank))
        self.bias = nn.Parameter(torch.zeros(block_size, hidden_size))
        nn.init.normal_(self.decoder, std=0.02)

    def forward(self, features):
        standardized = (features.float() - self.mean.float()) / self.std.float()
        code = self.encoder(standardized.to(self.encoder.weight.dtype))
        return torch.einsum("nr,bhr->nbh", code, self.decoder) + self.bias

    @torch.no_grad()
    def fit(self, features, targets, ridge=1e-3):
        """Fit training-only standardized ridge, then a shared rank-r SVD.

        Both primal and dual solves are supported; use a representative train
        split, never validation samples. Targets are true layer inputs [N,B,H].
        """
        if features.ndim != 2 or targets.shape != (len(features), *self.bias.shape):
            raise ValueError("Invalid entry regression shapes")
        if len(features) < 2 or ridge <= 0 or not math.isfinite(ridge):
            raise ValueError(
                "Ridge fit requires >=2 training blocks and positive regularization"
            )
        if not torch.isfinite(features).all() or not torch.isfinite(targets).all():
            raise ValueError("Nonfinite regression samples")
        x, y = features.double(), targets.flatten(1).double()
        mean, std = x.mean(0), x.std(0, unbiased=False).clamp_min(1e-6)
        x = (x - mean) / std
        bias = y.mean(0)
        y = y - bias
        if x.size(0) < x.size(1):
            gram = x @ x.T
            gram.diagonal().add_(ridge)
            # Factor through the sample dimension, avoiding a potentially GiB
            # [entry_width,B*H] coefficient matrix for real Qwen models.
            left, right = x.T, torch.linalg.solve(gram, y)
            q_left, r_left = torch.linalg.qr(left, mode="reduced")
            q_right, r_right = torch.linalg.qr(right.T, mode="reduced")
            u, s, vh = torch.linalg.svd(r_left @ r_right.T, full_matrices=False)
            u, vh = q_left @ u, vh @ q_right.T
        else:
            gram = x.T @ x
            gram.diagonal().add_(ridge)
            coefficient = torch.linalg.solve(gram, x.T @ y)
            u, s, vh = torch.linalg.svd(coefficient, full_matrices=False)
        rank = min(len(s), self.encoder.out_features)
        # Keep unused latent rows alive when fitting fewer samples than rank.
        # Zeroing both factors would give them zero gradients forever.
        nn.init.normal_(self.encoder.weight, std=features.size(1) ** -0.5)
        self.decoder.zero_()
        self.encoder.weight[:rank].copy_(u[:, :rank].T)
        self.decoder[..., :rank].copy_(
            (s[:rank, None] * vh[:rank]).T.reshape(*self.bias.shape, rank)
        )
        self.bias.copy_(bias.reshape_as(self.bias))
        self.mean.copy_(mean)
        self.std.copy_(std)


class SuccessorRead(nn.Module):
    def __init__(self, config, heads=4, topk=8):
        super().__init__()
        self.heads, self.topk, self.dim = heads, topk, config.head_dim
        self.query = nn.Linear(config.hidden_size, heads * self.dim, bias=False)
        self.output = nn.Linear(heads * self.dim, config.hidden_size, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, hidden, positions, memory):
        from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

        batch, slots, _ = hidden.shape
        query = (
            self.query(hidden[:, :1])
            .reshape(batch, 1, self.heads, self.dim)
            .transpose(1, 2)
        )
        query = F.rms_norm(query, (self.dim,))
        cos, sin = positions
        query, _ = apply_rotary_pos_emb(query, query, cos[:, :1], sin[:, :1])
        indices = torch.arange(self.heads, device=hidden.device) % memory.keys.size(1)
        keys, values = memory.keys[:, indices], memory.values[:, indices]
        scores = torch.matmul(query.float(), keys.float().transpose(-1, -2)).squeeze(
            2
        ) / math.sqrt(self.dim)
        scores, matches = scores.topk(min(self.topk, memory.length), dim=-1)
        reads = []
        for slot in range(slots):
            successors = matches + slot
            valid = successors < memory.length
            selected = values.gather(
                2,
                successors.clamp_max(memory.length - 1)[..., None].expand(
                    -1, -1, -1, self.dim
                ),
            )
            weights = scores.masked_fill(~valid, -torch.inf).softmax(-1).nan_to_num()
            reads.append(
                (weights[..., None].to(selected.dtype) * selected).sum(2).flatten(1)
            )
        return self.output(torch.stack(reads, dim=1).to(hidden.dtype))


class SequentialHead(nn.Module):
    def __init__(self, config, rank=256):
        super().__init__()
        self.heads = config.linear_num_value_heads
        self.key_heads = config.linear_num_key_heads
        self.kdim, self.vdim = config.linear_key_head_dim, config.linear_value_head_dim
        self.embedding = nn.Embedding(config.vocab_size, rank)
        width = config.hidden_size + rank
        self.qk = nn.Linear(width, 2 * self.key_heads * self.kdim, bias=False)
        self.value = nn.Linear(width, self.heads * self.vdim, bias=False)
        self.decay_beta = nn.Linear(width, 2 * self.heads)
        self.norm = nn.RMSNorm(self.vdim, eps=config.rms_norm_eps)
        self.output = nn.Linear(self.heads * self.vdim, rank, bias=False)
        self.logit_bias = nn.Linear(rank, config.vocab_size, bias=False)
        self.pointer_gate = nn.Sequential(
            nn.Linear(config.hidden_size + 3, rank), nn.SiLU(), nn.Linear(rank, 1)
        )
        value_width = config.num_key_value_heads * config.head_dim
        self.pointer_value = nn.Linear(rank + value_width, rank, bias=False)
        self.pointer_scale = nn.Parameter(torch.tensor(0.0))
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.pointer_value.weight)
        nn.init.zeros_(self.pointer_gate[-1].weight)
        nn.init.constant_(self.pointer_gate[-1].bias, -6.0)

    def step(self, hidden, previous, state):
        features = torch.cat((self.embedding(previous), hidden), dim=-1)
        q, k = (
            self.qk(features)
            .float()
            .reshape(-1, 2, self.key_heads, self.kdim)
            .unbind(1)
        )
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        q = q.repeat_interleave(self.heads // self.key_heads, dim=1)
        k = k.repeat_interleave(self.heads // self.key_heads, dim=1)
        value = self.value(features).float().reshape(-1, self.heads, self.vdim)
        decay, beta = self.decay_beta(features).float().chunk(2, dim=-1)
        state = state.float() * (-F.softplus(decay)).exp()[..., None, None]
        delta = value - torch.einsum("nhkv,nhk->nhv", state, k)
        state = (
            state + beta.sigmoid()[..., None, None] * k[..., None] * delta[..., None, :]
        )
        read = torch.einsum("nhkv,nhk->nhv", state, q / math.sqrt(self.kdim))
        read = self.norm(read.to(hidden.dtype)).flatten(1)
        return self.output(read), state

    def pointer(self, hidden, read, logits, history, text_mask, memory):
        """Latest complete bigram occurrence, with successor already known.

        history includes the anchor and earlier predictions; prefix KV supplies
        the candidate value only for committed text. Draft candidates use zeros.
        The scan is intentionally a simple reference, not a serving index.
        """
        candidates, locations, distances = [], [], []
        for tokens, mask in zip(history, text_mask, strict=True):
            matches = (tokens[:-2] == tokens[-2]) & (tokens[1:-1] == tokens[-1])
            matches &= mask[:-2] & mask[1:-1] & mask[2:]
            found = matches.nonzero().flatten()
            location = (
                int(found[-1]) + 2 if len(found) and bool(mask[-2:].all()) else -1
            )
            locations.append(location)
            candidates.append(int(tokens[location]) if location >= 0 else 0)
            distances.append(len(tokens) - location if location >= 0 else 0)
        candidate = torch.tensor(candidates, device=hidden.device)
        location = torch.tensor(locations, device=hidden.device)
        valid = location >= 0
        values = memory.values.transpose(1, 2).flatten(2)
        prefix_value = values[
            torch.arange(len(hidden), device=hidden.device),
            location.clamp(0, memory.length - 1),
        ]
        prefix_value = prefix_value * ((location < memory.length) & valid)[:, None]
        confidence = (
            (logits + self.logit_bias(read)).gather(1, candidate[:, None]).squeeze(1)
        )
        stats = torch.stack(
            (
                torch.full_like(confidence, 2),
                torch.tensor(distances, device=hidden.device).float().log1p(),
                confidence,
            ),
            -1,
        )
        gate = (
            self.pointer_gate(torch.cat((hidden, stats.to(hidden.dtype)), -1)).sigmoid()
            * valid[:, None]
        )
        pointer_features = torch.cat(
            (self.embedding(candidate), F.rms_norm(prefix_value, (values.size(-1),))),
            -1,
        )
        read = read + gate * self.pointer_value(pointer_features.to(hidden.dtype))
        bump = gate * F.softplus(self.pointer_scale)
        logits = logits + self.logit_bias(read)
        logits = logits.scatter_add(1, candidate[:, None], bump.to(logits.dtype))
        return logits
