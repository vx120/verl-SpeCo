# SPDX-License-Identifier: Apache-2.0
"""Teacher-free LinearSpec consumer over the existing TransferQueue bridge."""

import hashlib
import sys
import time
from dataclasses import asdict
from pathlib import Path

from verl_speco.integration import transferqueue_bridge as bridge
from verl_speco.transport.linearspec_protocol import (
    KIND,
    VERSION,
    control_key,
    control_tag,
    decode_example,
    record_key,
    tensor_json,
)


def checkpoint_digest(path):
    digest = hashlib.sha256()
    for name in ("config.json", "model.safetensors"):
        with (Path(path) / name).open("rb") as file:
            while chunk := file.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def configure_event_loop():
    # TQ's synchronous client owns an asyncio loop on a background thread.
    # Native Windows ZMQ needs selector APIs; avoid a Proactor/tornado thread
    # race when closing that client after the producer finishes.
    if sys.platform == "win32":
        import asyncio

        if not isinstance(
            asyncio.get_event_loop_policy(), asyncio.WindowsSelectorEventLoopPolicy
        ):
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def load_connection(path):
    from omegaconf import OmegaConf

    config = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(config, dict):
        raise ValueError("TQ configuration must be a mapping")
    config = config.get("transfer_queue", config)
    if not config.get("enable") or config.get("package_version", "0.1.10") != "0.1.10":
        raise ValueError("LinearSpec requires enabled TransferQueue==0.1.10")
    if not config.get("run_id") or not config.get("ray", {}).get("address"):
        raise ValueError("LinearSpec TQ requires run_id and ray.address")
    control_key(config["run_id"], "manifest")
    config.setdefault("io_timeout_seconds", 30)
    config.setdefault("connect_timeout_seconds", 600)
    config.setdefault("poll_interval_seconds", 0.1)
    if any(
        float(config[name]) <= 0
        for name in (
            "io_timeout_seconds",
            "connect_timeout_seconds",
            "poll_interval_seconds",
        )
    ):
        raise ValueError("TQ timeouts/poll interval must be positive")
    return config


class LinearSpecTQSource:
    def __init__(self, config, *, transport=None):
        self.config = config
        self.transport = transport or bridge
        self.run_id = str(config["run_id"])
        self.timeout = float(config.get("connect_timeout_seconds", 600))
        self.poll = float(config.get("poll_interval_seconds", 0.1))
        self.contract = None
        self.bounds = None
        self.connected = False

    @classmethod
    def from_file(cls, path):
        return cls(load_connection(path))

    def connect(self):
        configure_event_loop()
        if not self.transport.configure_transfer_queue(self.config):
            raise RuntimeError(
                "LinearSpec TQ requires TransferQueue==0.1.10; no inline fallback"
            )
        ray = self.config["ray"]
        try:
            self.transport.connect_ray_cluster(ray["address"], ray.get("namespace"))
            if self.transport is bridge:
                import ray as ray_module

                try:
                    ray_module.get_actor(
                        "TransferQueueController", namespace="transfer_queue"
                    )
                except ValueError as exc:
                    raise RuntimeError(
                        "LinearSpec TQ owner is not running; start owner before producer/consumer"
                    ) from exc
            self.transport.connect_transfer_queue_client()
            self.connected = True
        except BaseException:
            self.transport.close_transfer_queue_client()
            raise

    def wait_record(self, key):
        deadline = time.monotonic() + self.timeout
        while True:
            tags = self.transport.list_samples()
            error = tags.get(control_key(self.run_id, "error"))
            if error and error.get("status") == "error":
                raise RuntimeError(
                    f"LinearSpec producer failed: {error.get('message', 'unknown error')}"
                )
            # TQ allocates a key before putting its tensors and only publishes
            # custom_meta after the write completes. An empty tag is in flight.
            if tags.get(key):
                rows = self.transport.get_samples([key])
                if len(rows) != 1 or rows[0][0] != key:
                    raise ValueError("LinearSpec TQ returned wrong record/order")
                return rows[0][1], tags[key]
            eos = tags.get(control_key(self.run_id, "eos"))
            if eos and eos.get("status") == "eos":
                raise RuntimeError(
                    f"LinearSpec stream ended without required record {key}"
                )
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Waiting for LinearSpec TQ record {key}")
            time.sleep(self.poll)

    def manifest(self):
        fields, tag = self.wait_record(control_key(self.run_id, "manifest"))
        if tag != control_tag(self.run_id, "manifest") or set(fields) != {"manifest"}:
            raise ValueError("Invalid LinearSpec manifest envelope")
        value = tensor_json(fields["manifest"])
        if value.get("version") != VERSION or value.get("payload_kind") != KIND:
            raise ValueError("Unsupported LinearSpec stream manifest")
        self.contract = value["contract"]
        self.bounds = (value["start_step"], value["end_step"])
        return self.contract

    @staticmethod
    def validate_training(args, world, contract):
        for name, expected in dict(
            seed=args.seed,
            dtype=args.dtype,
            steps=args.steps,
            world_size=world,
            ridge_samples=args.ridge_samples,
        ).items():
            if contract.get(name) != expected:
                raise ValueError(f"LinearSpec producer/consumer {name} mismatch")
        for name in ("block_size", "entry_rank", "head_rank"):
            if contract["model_config"].get(name) != getattr(args, name):
                raise ValueError(f"LinearSpec producer/consumer {name} mismatch")
        expected_inheritance = not getattr(args, "no_target_inheritance", False)
        if (
            contract["model_config"].get("inherit_target_weights", True)
            != expected_inheritance
        ):
            raise ValueError("LinearSpec producer/consumer inheritance mismatch")
        if contract["model_config"].get("inherited_lr_scale", 0.1) != getattr(
            args, "inherited_lr_scale", 0.1
        ):
            raise ValueError("LinearSpec producer/consumer inherited LR scale mismatch")
        if args.target_id and contract["model_config"]["target_id"] != args.target_id:
            raise ValueError("LinearSpec target revision mismatch")

    @staticmethod
    def validate_model(model, path, contract):
        if (
            asdict(model.config) != contract["model_config"]
            or checkpoint_digest(path) != contract["initial_checkpoint_sha256"]
        ):
            raise ValueError(
                "LinearSpec initialized draft/producer checkpoint mismatch"
            )

    def validate_range(self, start, end, world):
        if self.bounds != (start, end) or self.contract["world_size"] != world:
            raise ValueError(
                "LinearSpec stream range differs; restart producer with --resume/--stop-after matching consumer"
            )

    def example(self, index, *, model, device):
        key = record_key(self.run_id, index)
        fields, tag = self.wait_record(key)
        return decode_example(
            key,
            fields,
            tag,
            model=model,
            run_id=self.run_id,
            index=index,
            contract=self.contract,
            device=device,
        )

    def acknowledge(self, index):
        self.transport.clear_samples([record_key(self.run_id, index)])

    def close(self):
        if self.connected:
            self.transport.close_transfer_queue_client()
            self.connected = False
