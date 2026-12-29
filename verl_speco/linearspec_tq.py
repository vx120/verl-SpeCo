# SPDX-License-Identifier: Apache-2.0
"""LinearSpec HF producer -> existing TransferQueue bridge -> DDP consumer.

``run`` launches a bounded single-node pipeline against a running Ray cluster.
``owner`` and ``produce`` also support separately deployed jobs. Only the
producer loads the target. --init-draft must be on a shared filesystem.
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch

from verl_speco.integration import transferqueue_bridge as bridge
from verl_speco.linearspec_training import (
    document_digest,
    load_teacher_data,
    replay_example,
)
from verl_speco.models.linearspec import LinearSpecModel
from verl_speco.trainer.linearspec_tq_source import (
    LinearSpecTQSource,
    checkpoint_digest,
    configure_event_loop,
    load_connection,
)
from verl_speco.transport.linearspec_protocol import (
    KIND,
    VERSION,
    control_key,
    control_tag,
    encode_example,
    json_tensor,
)


def save_initial_checkpoint(model, path):
    """Keep the shared initializer immutable across consumers/resumed runs."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    names = {"config.json", "model.safetensors"}
    present = {entry.name for entry in path.iterdir()}
    if present and present != names:
        raise ValueError(
            "--init-draft must be empty or contain only a matching LinearSpec initializer"
        )
    with tempfile.TemporaryDirectory(
        prefix=".linearspec-init-", dir=path.parent
    ) as directory:
        model.save_pretrained(directory)
        digest = checkpoint_digest(directory)
        if present:
            if checkpoint_digest(path) != digest:
                raise ValueError(
                    "Existing --init-draft differs from producer initialization"
                )
        else:
            for name in names:
                os.replace(Path(directory) / name, path / name)
    return digest


def produce(args, *, transport=None):
    source = LinearSpecTQSource(load_connection(args.tq_config), transport=transport)
    source.connect()
    tq = source.transport
    claimed = False
    try:
        prefix = control_key(source.run_id, "")
        if any(key.startswith(prefix) for key in tq.list_samples()):
            raise ValueError(
                "LinearSpec run_id already exists; use a fresh run_id for every producer invocation"
            )
        tq.put_sample(
            control_key(source.run_id, "started"),
            {"marker": torch.ones(1, dtype=torch.uint8)},
            tag=control_tag(source.run_id, "started"),
            bounded=True,
        )
        claimed = True
        torch.set_num_threads(args.threads)
        torch.manual_seed(args.seed)
        dtype, device = getattr(torch, args.dtype), torch.device(args.producer_device)
        export_dirs = getattr(args, "vllm_export_dirs", None)
        if export_dirs and device.type != "cpu":
            raise ValueError(
                "vLLM producer initialization must use --producer-device cpu"
            )
        teacher, target_id, docs = load_teacher_data(args, device, dtype)
        model = LinearSpecModel.from_target(
            teacher,
            target_id=target_id,
            block_size=args.block_size,
            entry_rank=args.entry_rank,
            head_rank=args.head_rank,
            inherit_target_weights=not getattr(args, "no_target_inheritance", False),
            inherited_lr_scale=getattr(args, "inherited_lr_scale", 0.1),
        )

        exporter = None
        if export_dirs:
            from verl_speco.linearspec_vllm import ExportClient

            exporter = ExportClient(export_dirs, target_id)

        def example(index):
            if exporter:
                doc = docs[index % len(docs)]
                generator = torch.Generator().manual_seed(args.seed + index)
                anchor = int(
                    torch.randint(
                        1, len(doc) - args.block_size + 1, (), generator=generator
                    )
                )
                if getattr(args, "baseline", False):
                    return exporter.baseline(doc, anchor, args.block_size, index)
                return exporter.example(
                    doc,
                    anchor,
                    args.block_size,
                    index,
                    model.target_config,
                    teacher.lm_head.weight,
                )
            return replay_example(teacher, docs, index, args, target_id, device)

        if args.ridge_samples and not getattr(args, "baseline", False):
            features, targets = [], []
            for index in range(args.ridge_samples):
                item = example(index)
                features.append(
                    model.entry_features(item["memory"], item["anchor_ids"]).detach()
                )
                targets.append(item["entry_targets"])
            model.entry.fit(torch.cat(features), torch.cat(targets))
        initial_digest = save_initial_checkpoint(model, args.init_draft)
        contract = dict(
            # Match JSON checkpoint/manifest keys (HF id2label uses int keys).
            model_config=json.loads(json.dumps(asdict(model.config))),
            initial_checkpoint_sha256=initial_digest,
            data_sha256=document_digest(docs),
            seed=args.seed,
            dtype=args.dtype,
            steps=args.steps,
            world_size=args.world_size,
            ridge_samples=args.ridge_samples,
        )
        if exporter:
            contract["producer_backend"] = "vllm-prefill-snapshot-v1"
        if getattr(args, "baseline", False):
            contract["algorithm"] = "dspark-gqa"
        start, end = 0, min(args.steps, args.stop_after or args.steps)
        if args.resume:
            saved = torch.load(
                Path(args.resume) / "training.pt", map_location="cpu", weights_only=True
            )
            if saved.get("plan", {}).get("tq_contract") != contract:
                raise ValueError(
                    "LinearSpec resume producer contract/dataset/target mismatch"
                )
            start = saved["step"]
            del saved
        if not 0 <= start <= end:
            raise ValueError("Invalid producer resume/stop range")
        manifest = dict(
            payload_kind=KIND,
            version=VERSION,
            contract=contract,
            start_step=start,
            end_step=end,
        )
        tq.put_sample(
            control_key(source.run_id, "manifest"),
            {"manifest": json_tensor(manifest)},
            tag=control_tag(source.run_id, "manifest"),
            bounded=True,
        )
        for step in range(start, end):
            # Reserve a complete DP step: a smaller byte/count window would
            # deadlock ranks waiting for inputs while the producer waits for ack.
            records = []
            indices = list(range(step * args.world_size, (step + 1) * args.world_size))
            if exporter and len(export_dirs) > 1:
                with ThreadPoolExecutor(
                    max_workers=min(args.world_size, len(export_dirs))
                ) as pool:
                    items = list(pool.map(example, indices))
            else:
                items = [example(index) for index in indices]
            for index, item in zip(indices, items, strict=True):
                if getattr(args, "baseline", False):
                    from verl_speco.transport.linearspec_protocol import (
                        record_key,
                        fingerprint,
                    )

                    fields = {
                        name: torch.empty(value.shape, dtype=value.dtype).copy_(value)
                        for name, value in item.items()
                    }
                    record = (
                        record_key(source.run_id, index),
                        fields,
                        dict(
                            sequence_no=index,
                            contract=fingerprint(contract),
                            algorithm="dspark-gqa",
                        ),
                    )
                else:
                    record = encode_example(
                        item,
                        model=model,
                        run_id=source.run_id,
                        index=index,
                        document_id=index % len(docs),
                        contract=contract,
                    )
                record[2]["nbytes"] = sum(
                    x.numel() * x.element_size() for x in record[1].values()
                )
                records.append(record)
            nbytes = sum(tag["nbytes"] for _, _, tag in records)
            if nbytes > args.max_inflight_bytes:
                raise ValueError("One LinearSpec DP step exceeds --max-inflight-bytes")
            deadline = time.monotonic() + source.timeout
            while True:
                tags = [
                    tag
                    for key, tag in tq.list_samples().items()
                    if key.startswith(prefix + "sample:")
                ]
                if (
                    len(tags) + len(records) <= args.max_inflight
                    and sum(tag["nbytes"] for tag in tags) + nbytes
                    <= args.max_inflight_bytes
                ):
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "LinearSpec producer backpressure: consumer stopped acknowledging"
                    )
                time.sleep(source.poll)
            for key, fields, tag in records:
                tq.put_sample(key, fields, tag=tag, bounded=True)
        tq.put_sample(
            control_key(source.run_id, "eos"),
            {"marker": torch.ones(1, dtype=torch.uint8)},
            tag={
                **control_tag(source.run_id, "eos"),
                "start_step": start,
                "end_step": end,
                "total_samples": (end - start) * args.world_size,
            },
            bounded=True,
        )
    except BaseException as exc:
        if claimed:
            try:
                tq.put_sample(
                    control_key(source.run_id, "error"),
                    {"marker": torch.ones(1, dtype=torch.uint8)},
                    tag={
                        **control_tag(source.run_id, "error"),
                        "message": f"{type(exc).__name__}: {exc}"[:1000],
                    },
                    bounded=True,
                )
            except Exception:
                pass  # Preserve the original error if storage itself failed.
        raise
    finally:
        source.close()


def owner(config_path, ready_file=None):
    configure_event_loop()
    config = load_connection(config_path)
    if not bridge.configure_transfer_queue(config):
        raise RuntimeError("LinearSpec TQ requires TransferQueue==0.1.10")
    bridge.connect_ray_cluster(config["ray"]["address"], config["ray"].get("namespace"))
    import ray

    # TQ 0.1.10 hardcodes this actor namespace. Never take ownership of, or
    # tear down, another pipeline's shared Controller.
    try:
        ray.get_actor("TransferQueueController", namespace="transfer_queue")
    except ValueError:
        pass
    else:
        raise RuntimeError(
            "A TQ owner already exists; use --external-owner or a separate Ray cluster"
        )
    event = threading.Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: event.set())
    try:
        bridge.start_transfer_queue_owner(config)
        if ready_file:
            Path(ready_file).touch()
        event.wait()
    finally:
        bridge.close_transfer_queue_owner()


def pipeline_commands(args):
    shared = [
        "--tq-config",
        args.tq_config,
        "--init-draft",
        args.init_draft,
        "--steps",
        str(args.steps),
        "--block-size",
        str(args.block_size),
        "--entry-rank",
        str(args.entry_rank),
        "--head-rank",
        str(args.head_rank),
        "--ridge-samples",
        str(args.ridge_samples),
        "--seed",
        str(args.seed),
        "--dtype",
        args.dtype,
        "--threads",
        str(args.threads),
    ]
    if args.resume:
        shared.extend(["--resume", args.resume])
    if getattr(args, "no_target_inheritance", False):
        shared.append("--no-target-inheritance")
    if getattr(args, "baseline", False):
        shared.append("--baseline")
    shared.extend(
        ["--inherited-lr-scale", str(getattr(args, "inherited_lr_scale", 0.1))]
    )
    if args.stop_after is not None:
        shared.extend(["--stop-after", str(args.stop_after)])
    producer = [
        sys.executable,
        "-m",
        "verl_speco.linearspec_tq",
        "produce",
        *shared,
        "--world-size",
        str(args.nproc_per_node),
        "--producer-device",
        args.producer_device,
        "--max-inflight",
        str(args.max_inflight),
        "--max-inflight-bytes",
        str(args.max_inflight_bytes),
    ]
    if args.tiny:
        producer.append("--tiny")
    else:
        producer.extend(
            [
                "--target-model",
                args.target_model,
                "--target-id",
                args.target_id,
                "--data",
                args.data,
            ]
        )
    if args.tiny and args.target_id:
        producer.extend(["--target-id", args.target_id])
    if getattr(args, "vllm_export_dirs", None):
        producer.extend(["--vllm-export-dirs", *args.vllm_export_dirs])
    consumer = [sys.executable]
    consumer.extend(
        [
            "-m",
            "verl_speco.linearspec_training",
            "--nproc-per-node",
            str(args.nproc_per_node),
            *shared,
            "--output-dir",
            args.output_dir,
            "--device",
            args.device,
            "--lr",
            str(args.lr),
            "--warmup-steps",
            str(args.warmup_steps),
            "--save-interval",
            str(getattr(args, "save_interval", 1000)),
        ]
    )
    return producer, consumer


def run_pipeline(args):
    producer_command, consumer_command = pipeline_commands(args)
    if args.dry_run:
        print(
            json.dumps(
                dict(
                    owner=None
                    if args.external_owner
                    else [
                        sys.executable,
                        "-m",
                        "verl_speco.linearspec_tq",
                        "owner",
                        "--tq-config",
                        args.tq_config,
                    ],
                    producer=producer_command,
                    consumer=consumer_command,
                ),
                indent=2,
            )
        )
        return
    processes = []
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def terminate_pipeline(*_):
        raise SystemExit(128 + signal.SIGTERM)

    signal.signal(signal.SIGTERM, terminate_pipeline)

    def launch(command):
        # Separate process groups allow teardown of torchrun and its ranks.
        process = subprocess.Popen(command, start_new_session=os.name == "posix")
        processes.append(process)
        return process

    deadline = time.monotonic() + args.timeout_seconds
    try:
        with tempfile.TemporaryDirectory(prefix="linearspec-owner-") as directory:
            owned = None
            if not args.external_owner:
                ready = str(Path(directory) / "ready")
                owned = launch(
                    [
                        sys.executable,
                        "-m",
                        "verl_speco.linearspec_tq",
                        "owner",
                        "--tq-config",
                        args.tq_config,
                        "--ready-file",
                        ready,
                    ]
                )
                while not Path(ready).exists():
                    if owned.poll() is not None:
                        raise RuntimeError(
                            f"LinearSpec TQ owner exited ({owned.returncode})"
                        )
                    if time.monotonic() >= deadline:
                        raise TimeoutError("LinearSpec TQ owner startup timed out")
                    time.sleep(0.1)
            producer = launch(producer_command)
            consumer = launch(consumer_command)
            while True:
                for role, process in (
                    ("owner", owned),
                    ("producer", producer),
                    ("consumer", consumer),
                ):
                    if (
                        process is not None
                        and process.poll() is not None
                        and (role == "owner" or process.returncode != 0)
                    ):
                        raise RuntimeError(
                            f"LinearSpec {role} exited ({process.returncode})"
                        )
                if producer.poll() == 0 and consumer.poll() == 0:
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("LinearSpec TQ pipeline timed out")
                time.sleep(0.2)
    finally:
        for process in reversed(processes):
            if os.name == "posix":
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            elif process.poll() is None:
                # Stop only this pipeline's process tree, including DDP ranks.
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
        for process in reversed(processes):
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait(timeout=10)
        signal.signal(signal.SIGTERM, previous_sigterm)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("owner", "produce", "run"))
    parser.add_argument("--tq-config", required=True)
    parser.add_argument("--ready-file")
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--target-model")
    parser.add_argument("--target-id")
    parser.add_argument(
        "--vllm-export-dirs",
        nargs="+",
        help="Dedicated TP=1 export replica directories",
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Train existing DSpark/GQA using native vLLM hidden states",
    )
    parser.add_argument("--data")
    parser.add_argument("--init-draft")
    parser.add_argument("--output-dir")
    parser.add_argument("--resume")
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--entry-rank", type=int, default=256)
    parser.add_argument("--head-rank", type=int, default=256)
    parser.add_argument(
        "--no-target-inheritance",
        action="store_true",
        help="Randomize trainable backbone; preserve frozen target/prefix-KV interfaces",
    )
    parser.add_argument(
        "--inherited-lr-scale",
        type=float,
        default=0.1,
        help="Inherited backbone LR multiplier; use 1 for equal-LR ablations",
    )
    parser.add_argument("--ridge-samples", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--producer-device", default="cpu", help="Producer device, e.g. cuda:0"
    )
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cpu", help="Consumer device"
    )
    parser.add_argument(
        "--world-size", type=int, default=1, help="produce: consumer DP world size"
    )
    parser.add_argument(
        "--nproc-per-node", type=int, default=1, help="run: single-node consumer ranks"
    )
    parser.add_argument("--max-inflight", type=int, default=8)
    parser.add_argument("--max-inflight-bytes", type=int, default=2 * 1024**3)
    parser.add_argument("--timeout-seconds", type=float, default=3600)
    parser.add_argument("--external-owner", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.role == "owner":
        return owner(args.tq_config, args.ready_file)
    if args.baseline and not args.vllm_export_dirs:
        parser.error("--baseline requires --vllm-export-dirs")
    if args.tiny == bool(args.target_model) or (
        not args.tiny and (not args.target_id or not args.data)
    ):
        parser.error(
            "Select --tiny or --target-model MODEL --target-id REVISION --data DOCS_PT"
        )
    if args.role == "run":
        if not args.output_dir:
            parser.error("run requires --output-dir")
        args.init_draft = args.init_draft or str(Path(args.output_dir) / "initial")
        args.world_size = args.nproc_per_node
        if Path(args.init_draft).resolve() == Path(args.output_dir).resolve():
            parser.error("--init-draft must differ from --output-dir")
    if not args.init_draft:
        parser.error("produce requires --init-draft")
    if (
        min(
            args.steps,
            args.world_size,
            args.nproc_per_node,
            args.threads,
            args.entry_rank,
            args.head_rank,
        )
        < 1
        or args.block_size < 2
        or args.ridge_samples < 0
        or args.ridge_samples == 1
    ):
        parser.error("Invalid LinearSpec steps/ranks/dimensions/ridge samples")
    if (
        args.max_inflight < args.world_size
        or args.max_inflight_bytes <= 0
        or args.timeout_seconds <= 0
    ):
        parser.error(
            "Inflight window must fit at least one DP step; byte budget/timeout must be positive"
        )
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("--stop-after must be positive")
    if args.save_interval < 0:
        parser.error("--save-interval must be nonnegative")
    if not 0 <= args.warmup_steps < args.steps or args.lr <= 0:
        parser.error("Invalid warmup/learning rate")
    if not 0 < args.inherited_lr_scale <= 1:
        parser.error("--inherited-lr-scale must be in (0, 1]")
    return run_pipeline(args) if args.role == "run" else produce(args)


if __name__ == "__main__":
    main()
