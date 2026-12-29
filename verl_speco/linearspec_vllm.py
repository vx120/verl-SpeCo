# SPDX-License-Identifier: Apache-2.0
"""Local shared-filesystem data plane for dedicated TP=1 vLLM exporters.

Each replica processes one unchunked prefix at a time. This explicit replay
mode does not splice an earlier state from a later recurrent checkpoint.
"""

import argparse
import json
import os
import time
import uuid
from pathlib import Path

import torch
from torch.nn import functional as F

from verl_speco.models.linearspec.memory import TargetMemory, layer_map


def atomic_save(value, path):
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def native_example(prefix, full, ids, anchor, block, config, target_id, head):
    start, previous = layer_map(config)
    kv = config.num_key_value_heads
    width = config.head_dim
    channels = 2 * config.linear_num_key_heads * config.linear_key_head_dim
    channels += config.linear_num_value_heads * config.linear_value_head_dim
    conv = []
    for i in range(start, start + 3):
        raw = prefix[f"conv_input_{i}"]
        if raw.shape != (anchor, channels):
            raise ValueError("Invalid native GDN projection shape")
        history = raw[-config.linear_conv_kernel_dim :].T
        conv.append(
            F.pad(history, (config.linear_conv_kernel_dim - history.shape[-1], 0))[None]
        )
    memory = TargetMemory(
        target_id,
        tuple(range(start, start + 4)),
        tuple(prefix[f"recurrent_{i}"][None].float() for i in range(start, start + 3)),
        tuple(conv),
        prefix["keys"].view(anchor, kv, width).permute(1, 0, 2)[None].contiguous(),
        prefix["values"].view(anchor, kv, width).permute(1, 0, 2)[None].contiguous(),
        tuple(
            prefix[f"entry_{kind}_{i}"][-1:]
            for i in (previous, start + 3)
            for kind in ("k", "v")
        ),
        ids[None, :anchor].clone(),
        torch.ones((1, anchor), dtype=torch.bool),
    )
    memory.validate(config, target_id)
    hidden = full["last_hidden"][anchor : anchor + block - 1]
    labels = F.linear(hidden.to(head.dtype), head).argmax(-1)[None]
    return dict(
        memory=memory,
        anchor_ids=ids[anchor : anchor + 1],
        position_ids=torch.arange(anchor, anchor + block)[None],
        labels=labels,
        entry_targets=full["entry_hidden"][None, anchor : anchor + block],
    )


class ExportClient:
    def __init__(self, directories, target_id, timeout=180):
        self.directories = [Path(directory) for directory in directories]
        self.target_id, self.timeout = target_id, timeout
        if not self.directories:
            raise ValueError("At least one vLLM export replica is required")

    def snapshot(self, ids, index):
        directory = self.directories[index % len(self.directories)]
        ready = json.loads((directory / "ready.json").read_text())
        if ready["target_id"] != self.target_id or ready["tp"] != 1:
            raise ValueError("vLLM replica target/TP contract mismatch")
        token = uuid.uuid4().hex
        request, reply = (
            directory / (token + ".request"),
            directory / (token + ".reply"),
        )
        atomic_save(dict(ids=ids.cpu(), target_id=self.target_id), request)
        deadline = time.monotonic() + self.timeout
        try:
            while not reply.exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("vLLM snapshot request timed out")
                time.sleep(0.05)
            value = torch.load(reply, map_location="cpu", weights_only=True)
            if "error" in value:
                raise RuntimeError(value["error"])
            return value["data"]
        finally:
            request.unlink(missing_ok=True)
            reply.unlink(missing_ok=True)

    def example(self, ids, anchor, block, index, config, head):
        prefix = self.snapshot(ids[:anchor], index)
        full = self.snapshot(ids[: anchor + block], index)
        return native_example(
            prefix, full, ids, anchor, block, config, self.target_id, head
        )

    def baseline(self, ids, anchor, block, index):
        full = self.snapshot(ids[: anchor + block], index)
        context = full["entry_hidden"].clone()
        context[anchor + 1 :] = 0
        return dict(
            input_ids=ids[None, : anchor + block],
            hidden=context[None],
            last=full["last_hidden"][None],
            anchor=torch.tensor([[anchor]]),
        )


def serve(args):
    import vllm
    from vllm import LLM, SamplingParams
    from packaging.version import Version

    if Version(vllm.__version__).release[:2] != (0, 30):
        raise ImportError(
            "LinearSpec snapshot adapter requires vLLM 0.30.x (tested 0.30.0)"
        )

    directory = Path(args.directory)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("Use a fresh export replica directory")
    llm = LLM(
        model=args.model,
        limit_mm_per_prompt={"image": 0, "video": 0},
        skip_tokenizer_init=True,
        tensor_parallel_size=1,
        dtype="bfloat16",
        enforce_eager=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        max_num_seqs=1,
        max_model_len=args.max_length + 1,
        max_num_batched_tokens=args.max_length + 1,
        gpu_memory_utilization=args.memory_fraction,
        mamba_ssm_cache_dtype="float32",
        worker_extension_cls="verl_speco.integration.linearspec_vllm_worker.LinearSpecWorkerExtension",
    )
    (directory / "ready.json").write_text(
        json.dumps(dict(target_id=args.target_id, tp=1))
    )
    try:
        while not (directory / "stop").exists():
            for request in sorted(directory.glob("*.request")):
                reply = request.with_suffix(".reply")
                if reply.exists():
                    continue
                try:
                    value = torch.load(request, map_location="cpu", weights_only=True)
                    ids = value["ids"]
                    if (
                        value["target_id"] != args.target_id
                        or ids.ndim != 1
                        or ids.dtype != torch.long
                        or not 0 < len(ids) <= args.max_length
                    ):
                        raise ValueError("Invalid snapshot request/target/length")
                    llm.collective_rpc("linearspec_arm", args=(len(ids),))
                    try:
                        llm.generate(
                            [dict(prompt_token_ids=ids.tolist())],
                            SamplingParams(
                                max_tokens=1, temperature=0, ignore_eos=True
                            ),
                            use_tqdm=False,
                        )
                    finally:
                        snapshot = directory / (request.stem + ".snapshot")
                        llm.collective_rpc("linearspec_collect", args=(str(snapshot),))
                        try:
                            data = torch.load(
                                snapshot, map_location="cpu", weights_only=True
                            )
                        finally:
                            snapshot.unlink(missing_ok=True)
                    atomic_save(dict(data=data), reply)
                except Exception as exc:
                    atomic_save(dict(error=f"{type(exc).__name__}: {exc}"), reply)
            time.sleep(0.02)
    finally:
        (directory / "ready.json").unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--target-id", required=True)
    parser.add_argument("--directory", required=True)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--memory-fraction", type=float, default=0.5)
    serve(parser.parse_args())


if __name__ == "__main__":
    main()
