# SPDX-License-Identifier: Apache-2.0
"""Aligned DSpark/GQA and LinearSpec ablations: TP=1 replicas plus DDP training."""

import argparse
import json
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def devices(value):
    items = value.split(",")
    if (
        not items
        or any(not x.isdigit() for x in items)
        or len(set(items)) != len(items)
    ):
        raise argparse.ArgumentTypeError("Use distinct comma-separated GPU indices")
    return items


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--experiment", required=True, choices=["baseline", "gdn_random", "gdn_inherit"]
    )
    p.add_argument("--model", required=True)
    p.add_argument("--target-id", required=True)
    p.add_argument(
        "--data", required=True, help="List of unpadded 1D token documents .pt"
    )
    p.add_argument("--output-dir", required=True)
    p.add_argument("--inference-devices", type=devices, default=["0", "1"])
    p.add_argument("--training-devices", type=devices, default=["2", "3"])
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--resume", help="Completed checkpoint from a previous stream")
    p.add_argument("--save-interval", type=int, default=1000)
    p.add_argument(
        "--stop-after",
        type=int,
        help="Bound this invocation without changing the LR horizon",
    )
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--block-size", type=int, default=4)
    p.add_argument("--entry-rank", type=int, default=8)
    p.add_argument("--head-rank", type=int, default=8)
    p.add_argument("--ridge-samples", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--memory-fraction", type=float, default=0.35)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    if a.save_interval < 0 or (
        a.stop_after is not None and not 0 < a.stop_after <= a.steps
    ):
        p.error("Invalid checkpoint interval/stop step")
    if set(a.training_devices) & set(a.inference_devices):
        p.error("Inference and training GPUs must be disjoint")
    if min(a.steps, a.max_length, a.timeout) < 1 or a.max_length < a.block_size + 1:
        p.error("Invalid steps/length/timeout")
    if not 0 < a.memory_fraction < 1:
        p.error("Invalid vLLM memory fraction")
    directory = Path(a.output_dir).resolve()
    if directory.exists() and any(directory.iterdir()):
        p.error("Use an empty output directory for a fresh stream")
    import torch

    if a.resume:
        checkpoint = Path(a.resume)
        if any(
            not (checkpoint / name).is_file()
            for name in ("training.pt", "config.json", "model.safetensors")
        ):
            p.error(
                "Resume requires a completed checkpoint with training.pt/config.json/model.safetensors"
            )
        saved = torch.load(
            checkpoint / "training.pt", map_location="cpu", weights_only=True
        )
        previous = saved.get("plan", {})
        config = previous.get("config", {})
        baseline = previous.get("algorithm") == "dspark-gqa"
        if (
            previous.get("steps") != a.steps
            or previous.get("world_size") != len(a.training_devices)
            or previous.get("dtype") != "bfloat16"
            or config.get("target_id") != a.target_id
            or baseline != (a.experiment == "baseline")
            or (
                not baseline
                and config.get("inherit_target_weights", True)
                != (a.experiment == "gdn_inherit")
            )
        ):
            p.error("Resume experiment/target/horizon/world size mismatch")
        del saved  # Do not retain a CPU copy of optimizer tensors for the whole run.

    docs = torch.load(a.data, map_location="cpu", weights_only=True)
    if (
        not isinstance(docs, list)
        or not docs
        or any(
            not torch.is_tensor(doc)
            or doc.ndim != 1
            or doc.dtype != torch.long
            or not a.block_size < len(doc) <= a.max_length
            for doc in docs
        )
    ):
        p.error(
            "Documents must be 1D LongTensor, block-size < length <= max-length; truncate with the target tokenizer first"
        )
    directory.mkdir(parents=True, exist_ok=True)
    replicas = [directory / f"replica-{i}" for i in range(len(a.inference_devices))]
    commands = [
        [
            sys.executable,
            "-m",
            "verl_speco.linearspec_vllm",
            "--model",
            a.model,
            "--target-id",
            a.target_id,
            "--directory",
            str(path),
            "--max-length",
            str(a.max_length),
            "--memory-fraction",
            str(a.memory_fraction),
        ]
        for path in replicas
    ]
    world = len(a.training_devices)
    pipeline = [
        sys.executable,
        "-m",
        "verl_speco.linearspec_tq",
        "run",
        "--tq-config",
        str(directory / "tq.yaml"),
        "--target-model",
        a.model,
        "--target-id",
        a.target_id,
        "--data",
        str(Path(a.data).resolve()),
        "--output-dir",
        str(directory / "checkpoint"),
        "--producer-device",
        "cpu",
        "--device",
        "cuda",
        "--dtype",
        "bfloat16",
        "--nproc-per-node",
        str(world),
        "--steps",
        str(a.steps),
        "--block-size",
        str(a.block_size),
        "--entry-rank",
        str(a.entry_rank),
        "--head-rank",
        str(a.head_rank),
        "--ridge-samples",
        str(a.ridge_samples),
        "--lr",
        str(a.lr),
        "--warmup-steps",
        str(a.warmup_steps),
        "--seed",
        str(a.seed),
        "--inherited-lr-scale",
        "1",
        "--max-inflight",
        str(world * 2),
        "--timeout-seconds",
        str(a.timeout),
        "--vllm-export-dirs",
        *(str(path) for path in replicas),
    ]
    if a.experiment == "baseline":
        pipeline.append("--baseline")
    elif a.experiment == "gdn_random":
        pipeline.append("--no-target-inheritance")
    pipeline.extend(["--save-interval", str(a.save_interval)])
    if a.resume:
        pipeline.extend(["--resume", str(Path(a.resume).resolve())])
    if a.stop_after is not None:
        pipeline.extend(["--stop-after", str(a.stop_after)])
    plan = dict(
        parameters=vars(a),
        inference=commands,
        training=pipeline,
        tp=1,
        world_size=world,
        batch_per_rank=1,
        effective_batch=world,
        inherited_lr_scale=1,
        dtype="bfloat16",
    )
    (directory / "launch.json").write_text(json.dumps(plan, indent=2))
    if a.dry_run:
        print(json.dumps(plan, indent=2))
        return
    import ray
    from omegaconf import OmegaConf

    os.environ.setdefault("RAY_AUTH_TOKEN", secrets.token_hex(32))
    processes, logs = [], []
    started = time.monotonic()
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def terminate_experiment(*_):
        raise SystemExit(128 + signal.SIGTERM)

    signal.signal(signal.SIGTERM, terminate_experiment)

    def launch(command, env, log):
        stream = log.open("w")
        logs.append(stream)
        process = subprocess.Popen(
            command,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        processes.append(process)
        return process

    try:
        for gpu, command in zip(a.inference_devices, commands):
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=gpu,
                VLLM_WORKER_MULTIPROC_METHOD="spawn",
            )
            env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
            launch(command, env, directory / f"vllm-{gpu}.log")
        while not all((path / "ready.json").exists() for path in replicas):
            if any(process.poll() is not None for process in processes):
                raise RuntimeError(
                    f"vLLM exporter exited; inspect {directory}/vllm-*.log"
                )
            if time.monotonic() - started > a.timeout:
                raise TimeoutError("vLLM exporter startup timed out")
            time.sleep(0.2)
        with tempfile.TemporaryDirectory(prefix="ls-ray-", dir="/tmp") as temp:
            ray.init(
                num_cpus=max(4, world + 2),
                num_gpus=0,
                include_dashboard=False,
                log_to_driver=False,
                object_store_memory=256 * 1024**2,
                _temp_dir=temp,
                _node_ip_address="127.0.0.1",
            )
            cfg = dict(
                enable=True,
                package_version="0.1.10",
                run_id="experiment-" + secrets.token_hex(8),
                partition_id="linearspec_experiment",
                ray=dict(
                    address=ray.get_runtime_context().gcs_address,
                    namespace="linearspec_experiment",
                ),
                io_timeout_seconds=30,
                connect_timeout_seconds=a.timeout,
                poll_interval_seconds=0.05,
                controller=dict(polling_mode=True),
                backend=dict(
                    storage_backend="SimpleStorage",
                    SimpleStorage=dict(
                        total_storage_size=world * 4 + 8, num_data_storage_units=1
                    ),
                ),
            )
            OmegaConf.save(OmegaConf.create(cfg), directory / "tq.yaml")
            trainer = launch(
                pipeline,
                dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(a.training_devices)),
                directory / "training.log",
            )
            while trainer.poll() is None:
                if any(process.poll() is not None for process in processes[:-1]):
                    raise RuntimeError("vLLM exporter failed during training")
                if time.monotonic() - started > a.timeout:
                    raise TimeoutError("Experiment timeout")
                time.sleep(0.2)
            if trainer.returncode:
                raise RuntimeError(f"Training failed; inspect {directory}/training.log")
            result = json.loads((directory / "checkpoint/run.json").read_text())
            if result["end"] != min(a.steps, a.stop_after or a.steps):
                raise AssertionError("Incorrect optimizer step count")
            (directory / "success.json").write_text(
                json.dumps(
                    dict(
                        experiment=a.experiment,
                        steps=result["end"],
                        start=result["start"],
                        requested_steps=a.steps,
                        world_size=world,
                        losses=result["losses"],
                        elapsed_seconds=time.monotonic() - started,
                    ),
                    indent=2,
                )
            )
            print((directory / "success.json").read_text(), flush=True)
    finally:
        for process in reversed(processes):
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for process in reversed(processes):
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
        ray.shutdown()
        for stream in logs:
            stream.close()
        signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == "__main__":
    main()
