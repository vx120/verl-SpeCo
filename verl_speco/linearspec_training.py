# SPDX-License-Identifier: Apache-2.0
"""Bounded standalone LinearSpec training with teacher-prefix replay.

Example: python -m verl_speco.linearspec_training --tiny --device cpu
         --output-dir /tmp/linearspec --steps 5 --ridge-samples 8

Production input: --target-model CHECKPOINT --target-id IMMUTABLE_REVISION
--data documents.pt. The weights-only torch file contains a list of 1D token
tensors, one document each. Launch with torchrun for DDP (CPU Gloo or CUDA
NCCL). Alternatively --tq-config stream.yaml --init-draft DIR consumes
committed-prefix records from verl_speco.linearspec_tq without a teacher.
"""

import argparse
import json
import math
import os
import sys
import tempfile
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from verl_speco.models.linearspec import LinearSpecModel, prepare_example


def tiny_teacher():
    """Random-weight Qwen3.5 preserving the real hybrid layer/cache ABI."""
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    config = Qwen3_5TextConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=8,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        vocab_size=32,
        layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2,
        rope_parameters=dict(
            rope_type="default",
            rope_theta=10000.0,
            partial_rotary_factor=1.0,
            mrope_section=[1, 1, 2],
        ),
    )
    config._attn_implementation = "sdpa"
    return Qwen3_5ForCausalLM(config).eval().requires_grad_(False)


def load_teacher_data(args, device, dtype):
    """Shared by direct replay and the TQ producer; consumers never call this."""
    if args.tiny:
        teacher = tiny_teacher()
        target_id = args.target_id or f"random-tiny-qwen35-seed-{args.seed}"
        generator = torch.Generator().manual_seed(args.seed + 100)
        docs = [
            torch.randint(0, 32, (max(32, args.block_size + 8),), generator=generator)
            for _ in range(8)
        ]
    else:
        from transformers import Qwen3_5ForCausalLM

        teacher = Qwen3_5ForCausalLM.from_pretrained(
            args.target_model, attn_implementation="sdpa", dtype=dtype
        )
        target_id = args.target_id
        docs = torch.load(args.data, map_location="cpu", weights_only=True)
    teacher.eval().requires_grad_(False).to(device=device, dtype=dtype)
    if (
        not isinstance(docs, list)
        or not docs
        or any(
            not torch.is_tensor(doc)
            or doc.ndim != 1
            or doc.dtype != torch.long
            or doc.numel() < args.block_size + 1
            for doc in docs
        )
    ):
        raise ValueError(
            "Data must contain complete, unpadded 1D documents of length >= block-size+1"
        )
    return teacher, target_id, docs


def document_digest(docs):
    import hashlib

    digest = hashlib.sha256()
    for doc in docs:
        digest.update(str(doc.numel()).encode())
        digest.update(doc.numpy().tobytes())
    return digest.hexdigest()


def replay_example(teacher, docs, index, args, target_id, device):
    doc = docs[index % len(docs)].to(device)[None]
    generator = torch.Generator().manual_seed(args.seed + index)
    anchor = int(
        torch.randint(1, doc.size(1) - args.block_size + 1, (), generator=generator)
    )
    return prepare_example(teacher, doc, anchor, args.block_size, target_id=target_id)


def _local_rank_main(rank, world, init_method, argv):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world))
    main([*argv, "--init-method", init_method])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tiny", action="store_true")
    source.add_argument("--target-model")
    source.add_argument(
        "--tq-config", help="LinearSpec TQ connection YAML; no teacher is loaded"
    )
    parser.add_argument(
        "--init-draft",
        help="Producer's initialized draft checkpoint (shared filesystem)",
    )
    parser.add_argument(
        "--target-id", help="Immutable checkpoint ID, including revision"
    )
    parser.add_argument(
        "--data", help="weights-only torch file: list of 1D document token IDs"
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume", help="Directory containing model and training.pt")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument(
        "--stop-after",
        type=int,
        help="Bound this invocation, keeping the original scheduler horizon",
    )
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--entry-rank", type=int, default=256)
    parser.add_argument("--head-rank", type=int, default=256)
    parser.add_argument(
        "--ridge-samples",
        type=int,
        default=128,
        help="Training-only entry initialization blocks; 0 explicitly opts out",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--nproc-per-node",
        type=int,
        default=1,
        help="Local DDP launcher; works with Windows CPU/Gloo",
    )
    parser.add_argument(
        "--init-method",
        default="env://",
        help="DDP rendezvous; file:// works on Windows Gloo",
    )
    args = parser.parse_args(argv)
    if args.nproc_per_node < 1 or args.threads < 1:
        parser.error("Rank/thread counts must be positive")
    if (
        args.steps < 1
        or args.block_size < 2
        or args.ridge_samples == 1
        or args.ridge_samples < 0
    ):
        parser.error("Use positive steps, block-size>=2 and ridge-samples=0 or >=2")
    if not 0 <= args.warmup_steps < args.steps or args.lr <= 0:
        parser.error("Invalid warmup/learning rate")
    if args.tq_config and not args.init_draft:
        parser.error("--tq-config requires --init-draft")
    if not args.tq_config and not args.tiny and (not args.target_id or not args.data):
        parser.error("A real teacher requires --target-id and --data")
    if args.nproc_per_node > 1 and "RANK" not in os.environ:
        # File rendezvous also works on Windows builds without libuv TCPStore.
        with tempfile.TemporaryDirectory(prefix="linearspec-ddp-") as directory:
            method = args.init_method
            if method == "env://":
                method = (Path(directory) / "rendezvous").as_uri()
            torch.multiprocessing.spawn(
                _local_rank_main,
                args=(
                    args.nproc_per_node,
                    method,
                    list(sys.argv[1:] if argv is None else argv),
                ),
                nprocs=args.nproc_per_node,
                join=True,
            )
        return
    torch.set_num_threads(args.threads)
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}" if args.device == "cuda" else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dtype = getattr(torch, args.dtype)
    initialized = False
    if world > 1:
        dist.init_process_group(
            "nccl" if device.type == "cuda" else "gloo",
            init_method=args.init_method,
            rank=rank,
            world_size=world,
            timeout=timedelta(seconds=120),
        )
        initialized = True
    stream = None
    try:
        torch.manual_seed(args.seed)
        if args.tq_config:
            from verl_speco.trainer.linearspec_tq_source import LinearSpecTQSource

            stream = LinearSpecTQSource.from_file(args.tq_config)
            stream.connect()
            contract = stream.manifest()
            stream.validate_training(args, world, contract)
            model = LinearSpecModel.from_pretrained(
                args.init_draft, device=device, dtype=dtype
            )
            stream.validate_model(model, args.init_draft, contract)
            data_sha256 = contract["data_sha256"]

            def example(index):
                return stream.example(index, model=model, device=device)
        else:
            teacher, target_id, docs = load_teacher_data(args, device, dtype)
            model = LinearSpecModel.from_target(
                teacher,
                target_id=target_id,
                block_size=args.block_size,
                entry_rank=args.entry_rank,
                head_rank=args.head_rank,
            )
            data_sha256 = document_digest(docs)

            def example(index):
                return replay_example(teacher, docs, index, args, target_id, device)

        if args.ridge_samples and not args.resume and stream is None:
            features, targets = [], []
            for index in range(args.ridge_samples):
                item = example(index)
                features.append(
                    model.entry_features(item["memory"], item["anchor_ids"]).detach()
                )
                targets.append(item["entry_targets"])
            model.entry.fit(torch.cat(features), torch.cat(targets))
        optimizer = torch.optim.AdamW(model.parameter_groups(args.lr))

        def schedule(step):
            if step < args.warmup_steps:
                return (step + 1) / args.warmup_steps
            progress = (step - args.warmup_steps) / (args.steps - args.warmup_steps)
            return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
        plan = dict(
            config=asdict(model.config),
            world_size=world,
            steps=args.steps,
            warmup_steps=args.warmup_steps,
            lr=args.lr,
            seed=args.seed,
            dtype=args.dtype,
            ridge_samples=args.ridge_samples,
        )
        plan["data_sha256"] = data_sha256
        if stream is not None:
            plan["tq_contract"] = contract
        start = 0
        if args.resume:
            saved = torch.load(
                Path(args.resume) / "training.pt", map_location="cpu", weights_only=True
            )
            if saved["plan"] != plan:
                raise ValueError("Resume training plan/target/dataset mismatch")
            restored = LinearSpecModel.from_pretrained(
                args.resume, device=device, dtype=dtype
            )
            model.load_state_dict(restored.state_dict(), strict=True)
            del restored
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            start = saved["step"]
        if stream is not None:
            stream.validate_range(
                start, min(args.steps, args.stop_after or args.steps), world
            )
        wrapped = model
        if world > 1:
            wrapped = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[local_rank] if device.type == "cuda" else None,
                broadcast_buffers=False,
            )
        torch.manual_seed(args.seed + rank)
        if args.resume:
            torch.set_rng_state(saved["rng"][rank]["cpu"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(saved["rng"][rank]["cuda"], device)
        losses, end = [], min(args.steps, args.stop_after or args.steps)
        if end < start:
            raise ValueError("stop-after precedes restored step")
        for step in range(start, end):
            optimizer.zero_grad(set_to_none=True)
            output = wrapped(**example(step * world + rank))
            loss = output["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite LinearSpec loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()
            if stream is not None:
                # All ranks must finish the update before any rank releases its input.
                if world > 1:
                    dist.barrier()
                stream.acknowledge(step * world + rank)
            metric = loss.detach().float()
            if world > 1:
                dist.all_reduce(metric)
                metric /= world
            losses.append(float(metric))
            if rank == 0:
                print(json.dumps(dict(step=step + 1, loss=losses[-1])), flush=True)
        rng = dict(cpu=torch.get_rng_state())
        if device.type == "cuda":
            rng["cuda"] = torch.cuda.get_rng_state(device)
        rngs = [rng]
        if world > 1:
            rngs = [None] * world
            dist.all_gather_object(rngs, rng)
        if rank == 0:
            output_dir = Path(args.output_dir)
            model.save_pretrained(output_dir)
            torch.save(
                dict(
                    step=end,
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),
                    plan=plan,
                    rng=rngs,
                ),
                output_dir / "training.pt",
            )
            (output_dir / "run.json").write_text(
                json.dumps(
                    dict(
                        start=start, end=end, world_size=world, losses=losses, plan=plan
                    ),
                    indent=2,
                ),
                encoding="utf-8",
            )
        if world > 1:
            dist.barrier()
    finally:
        if stream is not None:
            stream.close()
        if initialized:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
