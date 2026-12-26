# SPDX-License-Identifier: Apache-2.0
"""Versioned, tensor-only LinearSpec committed-prefix records for TQ.

One record is one document/anchor, never a padded batch. Variable prefix lengths
are fetched individually, since TQ's batched TensorDict path requires equal
column shapes. This protocol is deliberately distinct from hidden-only v2.
"""

import hashlib
import json
from dataclasses import asdict

import torch

from verl_speco.models.linearspec.memory import TargetMemory

VERSION = 1
KIND = "linearspec_memory"


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def json_tensor(value):
    return torch.tensor(
        list(json.dumps(value, allow_nan=False).encode()), dtype=torch.uint8
    )


def tensor_json(value):
    if (
        not torch.is_tensor(value)
        or value.device.type != "cpu"
        or value.dtype != torch.uint8
        or value.ndim != 1
        or value.numel() > 1024 * 1024
    ):
        raise ValueError("Invalid LinearSpec JSON tensor")
    return json.loads(bytes(value.tolist()))


def record_key(run_id, index):
    if not run_id or ":" in run_id or index < 0:
        raise ValueError("Invalid LinearSpec run ID/index")
    return f"linearspec:v{VERSION}:{run_id}:sample:{index:012d}"


def control_key(run_id, status):
    record_key(run_id, 0)
    return f"linearspec:v{VERSION}:{run_id}:{status}"


def control_tag(run_id, status):
    return dict(payload_kind=KIND, version=VERSION, run_id=run_id, status=status)


def encode_example(item, *, model, run_id, index, document_id, contract):
    memory = item["memory"]
    memory.validate(model.target_config, model.config.target_id)
    fields = {
        name: item[name]
        for name in ("anchor_ids", "position_ids", "labels", "entry_targets")
    }
    fields.update(
        {
            name: getattr(memory, name)
            for name in ("keys", "values", "token_ids", "text_mask")
        }
    )
    for name in ("recurrent", "convolution", "entry_rows"):
        fields.update(
            {f"{name}_{i}": value for i, value in enumerate(getattr(memory, name))}
        )
    # Own the CPU storage: no live teacher cache or shared-buffer aliases.
    # contiguous()/clone() can preserve arbitrary singleton strides (e.g. an
    # anchor slice with shape [1], stride [document_length]). TQ's byte view
    # requires a canonical last stride even for that singleton.
    fields = {
        name: torch.empty(value.shape, dtype=value.dtype, device="cpu").copy_(
            value.detach()
        )
        for name, value in fields.items()
    }
    tag = dict(
        **control_tag(run_id, "ready"),
        sequence_no=index,
        document_id=str(document_id),
        anchor=memory.length,
        contract=fingerprint(contract),
        model=fingerprint(asdict(model.config)),
        tensors={
            name: dict(shape=list(value.shape), dtype=str(value.dtype))
            for name, value in fields.items()
        },
    )
    return record_key(run_id, index), fields, tag


def decode_example(key, fields, tag, *, model, run_id, index, contract, device):
    expected = control_tag(run_id, "ready")
    if (
        key != record_key(run_id, index)
        or any(tag.get(k) != v for k, v in expected.items())
        or tag.get("sequence_no") != index
        or tag.get("contract") != fingerprint(contract)
        or tag.get("model") != fingerprint(asdict(model.config))
        or not isinstance(tag.get("document_id"), str)
    ):
        raise ValueError("LinearSpec record identity/contract mismatch")
    names = {
        "anchor_ids",
        "position_ids",
        "labels",
        "entry_targets",
        "keys",
        "values",
        "token_ids",
        "text_mask",
    }
    names.update(
        f"{name}_{i}"
        for name, count in (("recurrent", 3), ("convolution", 3), ("entry_rows", 4))
        for i in range(count)
    )
    if set(fields) != names or set(tag.get("tensors", {})) != names:
        raise ValueError("Missing/unknown LinearSpec tensor fields")
    copied = {}
    for name, value in fields.items():
        if (
            not torch.is_tensor(value)
            or value.device.type != "cpu"
            or value.requires_grad
            or tag["tensors"][name]
            != dict(shape=list(value.shape), dtype=str(value.dtype))
        ):
            raise ValueError(f"Invalid LinearSpec tensor {name}")
        copied[name] = value.to(device).clone()
    memory = TargetMemory(
        target_id=model.config.target_id,
        layer_ids=tuple(
            range(
                model.target_config.num_hidden_layers - 4,
                model.target_config.num_hidden_layers,
            )
        ),
        recurrent=tuple(copied[f"recurrent_{i}"] for i in range(3)),
        convolution=tuple(copied[f"convolution_{i}"] for i in range(3)),
        entry_rows=tuple(copied[f"entry_rows_{i}"] for i in range(4)),
        **{name: copied[name] for name in ("keys", "values", "token_ids", "text_mask")},
    )
    memory.validate(model.target_config, model.config.target_id)
    batch, length = memory.token_ids.shape
    block, hidden = model.config.block_size, model.target_config.hidden_size
    if batch != 1 or tag.get("anchor") != length:
        raise ValueError(
            "LinearSpec record must contain exactly its declared document prefix"
        )
    for name, shape in (
        ("anchor_ids", (1,)),
        ("labels", (1, block - 1)),
        ("entry_targets", (1, block, hidden)),
    ):
        if copied[name].shape != shape:
            raise ValueError(f"Invalid LinearSpec {name} shape")
    if (
        copied["position_ids"].shape not in ((1, block), (3, 1, block))
        or copied["position_ids"].dtype != torch.long
    ):
        raise ValueError("Invalid LinearSpec positions")
    for name in ("anchor_ids", "labels", "token_ids"):
        value = copied[name]
        if value.dtype != torch.long or bool(
            ((value < 0) | (value >= model.target_config.vocab_size)).any()
        ):
            raise ValueError(f"Invalid LinearSpec token IDs in {name}")
    float_names = names - {
        "anchor_ids",
        "labels",
        "token_ids",
        "text_mask",
        "position_ids",
    }
    dtype = model.embedding.weight.dtype
    for name in float_names:
        value = copied[name]
        expected_dtype = torch.float32 if name.startswith("recurrent_") else dtype
        if value.dtype != expected_dtype or not bool(torch.isfinite(value).all()):
            raise ValueError(f"Invalid LinearSpec floating state {name}")
    return dict(
        memory=memory,
        **{
            name: copied[name]
            for name in ("anchor_ids", "position_ids", "labels", "entry_targets")
        },
    )
