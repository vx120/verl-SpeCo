# SPDX-License-Identifier: Apache-2.0
"""One DDP training lifecycle for native TQ/replay backend adapters.

Uses the rollout trainer's compute_loss, optimizer/scheduler builders and
metric aggregation. It does not initialize rollout/FSDP/actor infrastructure.
"""

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from verl_speco.backends.lr_scheduler import build_drafter_lr_scheduler
from verl_speco.backends.optimizers import build_drafter_optimizer
from verl_speco.trainer.training_metrics import TrainingMetricsMixin
from verl_speco.trainer.checkpoint import atomic_write_json


def training_plan(args, world, config, data_sha256, contract=None):
    plan = dict(
        config=config,
        world_size=world,
        steps=args.steps,
        warmup_steps=args.warmup_steps,
        lr=args.lr,
        seed=args.seed,
        dtype=args.dtype,
        ridge_samples=args.ridge_samples,
        data_sha256=data_sha256,
    )
    if contract is not None:
        plan["tq_contract"] = contract
        if contract.get("algorithm"):
            plan["algorithm"] = contract["algorithm"]
    return plan


def capture_rng(device):
    state = np.random.get_state()
    result = dict(
        cpu=torch.get_rng_state(),
        python=random.getstate(),
        numpy=(state[0], state[1].tolist(), *state[2:]),
    )
    if device.type == "cuda":
        result["cuda"] = torch.cuda.get_rng_state(device)
    return result


def restore_rng(state, device):
    torch.set_rng_state(state["cpu"])
    if "python" in state:
        random.setstate(state["python"])
        value = state["numpy"]
        np.random.set_state((value[0], np.array(value[1], dtype=np.uint32), *value[2:]))
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


class ExportTrainer(TrainingMetricsMixin):
    def __init__(
        self,
        args,
        model,
        backend,
        example,
        plan,
        *,
        rank,
        world,
        local_rank,
        device,
        dtype,
        source=None,
        parameter_groups=None,
    ):
        self.args, self.model, self.backend = args, model, backend
        self.example, self.plan, self.source = example, plan, source
        self.rank, self.world, self.local_rank = rank, world, local_rank
        self.device, self.dtype = device, dtype
        cfg = OmegaConf.create(
            dict(
                optimizer="adamw",
                lr=args.lr,
                adamw_betas=[0.9, 0.999],
                weight_decay=0.01,
                lr_scheduler_type="global_cosine",
                lr_decay_steps=args.steps,
                min_lr_ratio=0.0,
                lr_warmup_steps=args.warmup_steps,
            )
        )
        self.optimizer = build_drafter_optimizer(
            model, cfg, parameter_groups=parameter_groups
        )
        self.scheduler = build_drafter_lr_scheduler(self.optimizer, cfg)
        self.optimizer_steps_total = 0

    def _block_drafter_metric_prefix(self):
        return self.backend.model_type

    def _block_drafter_config_value(self, name, default):
        return self.args.block_size - 1 if name == "block_size" else default

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def maximum(self, values):
        result = torch.tensor(values, device=self.device, dtype=torch.float64)
        if self.world > 1:
            dist.all_reduce(result, op=dist.ReduceOp.MAX)
        return result.cpu().tolist()

    def save(self, step, directory, *, periodic=False):
        rngs = [capture_rng(self.device)]
        if self.world > 1:
            local = rngs[0]
            rngs = [None] * self.world
            dist.all_gather_object(rngs, local)
        # Each periodic checkpoint is published by directory rename. training.pt
        # is the completion marker, written last; interrupted temp dirs are ignored.
        if self.rank == 0:
            directory = Path(directory)
            destination = directory
            if periodic:
                directory = directory.with_name(directory.name + f".tmp-{os.getpid()}")
            directory.mkdir(parents=True, exist_ok=False if periodic else True)
            self.backend.save_model(self.model, directory)
            temporary = directory / "training.pt.tmp"
            torch.save(
                dict(
                    step=step,
                    optimizer=self.optimizer.state_dict(),
                    scheduler=self.scheduler.state_dict(),
                    plan=self.plan,
                    rng=rngs,
                ),
                temporary,
            )
            temporary.replace(directory / "training.pt")
            if periodic:
                directory.rename(destination)
        if self.world > 1:
            dist.barrier()

    def run(self):
        a = self.args
        start, end = 0, min(a.steps, a.stop_after or a.steps)
        saved = None
        if a.resume:
            saved = torch.load(
                Path(a.resume) / "training.pt", map_location="cpu", weights_only=True
            )
            if saved.get("plan") != self.plan:
                raise ValueError("Resume training plan/target/dataset mismatch")
            start = saved["step"]
            if len(saved["rng"]) != self.world:
                raise ValueError("Resume world size/RNG mismatch")
            self.backend.restore_model(self.model, a.resume, self.device, self.dtype)
            self.optimizer.load_state_dict(saved["optimizer"])
            self.scheduler.load_state_dict(saved["scheduler"])
        if not 0 <= start <= end:
            raise ValueError("Invalid resume/stop range")
        if self.source is not None:
            self.source.validate_range(start, end, self.world)
        wrapped = self.model
        if self.world > 1:
            wrapped = torch.nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=[self.local_rank] if self.device.type == "cuda" else None,
                broadcast_buffers=False,
            )
        torch.manual_seed(a.seed + self.rank)
        random.seed(a.seed + self.rank)
        np.random.seed(a.seed + self.rank)
        if saved is not None:
            restore_rng(saved["rng"][self.rank], self.device)
            del saved
        losses = []
        output = Path(a.output_dir)
        if self.rank == 0:
            output.mkdir(parents=True, exist_ok=True)
        checkpoint_interval = getattr(a, "save_interval", 1000)
        started = time.perf_counter()
        checkpoint_seconds = 0.0
        for step in range(start, end):
            self.sync()
            tick = time.perf_counter()
            index = step * self.world + self.rank
            batch = self.example(index)
            self.sync()
            ready = time.perf_counter()
            self.optimizer.zero_grad(set_to_none=True)
            lr_used = [float(g["lr"]) for g in self.optimizer.param_groups]
            result = self.backend.compute_loss(wrapped, batch, None)
            loss = result["total_local_ploss"] / result["local_num_tokens"].clamp_min(
                1e-12
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite drafter loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), 1.0, error_if_nonfinite=True
            )
            self.optimizer.step()
            self.scheduler.step()
            self.sync()
            computed = time.perf_counter()
            if self.source is not None:
                if self.world > 1:
                    dist.barrier()
                self.source.acknowledge(index)
            self.optimizer_steps_total = step + 1
            self._training_metric_sums = {}
            self._training_metric_steps = 1
            self._training_sample_draws = self.world
            keys, values = self._pack_training_diagnostics(result)
            if values is not None:
                if self.world > 1:
                    dist.all_reduce(values)
                self._accumulate_training_diagnostics(keys, values.cpu().tolist())
            value = loss.detach().float().clone()
            if self.world > 1:
                dist.all_reduce(value)
            loss_value = float(value) / self.world
            losses.append(loss_value)
            prefix = self._block_drafter_metric_prefix()
            self._training_metric_sums[f"{prefix}/loss"] = loss_value
            wait, compute, duration, gradient = self.maximum(
                [
                    ready - tick,
                    computed - ready,
                    time.perf_counter() - tick,
                    float(norm),
                ]
            )
            self.record_training_timing("drafter_batch_readiness", wait)
            self.record_training_timing("drafter_train_compute", compute)
            self.record_training_timing("drafter_step", duration)
            checkpoint_time = 0.0
            if checkpoint_interval and (step + 1) % checkpoint_interval == 0:
                save_start = time.perf_counter()
                self.save(step + 1, output / f"step-{step + 1:08d}", periodic=True)
                checkpoint_time = time.perf_counter() - save_start
                checkpoint_seconds += checkpoint_time
            metrics = self.get_training_metrics()
            # A transport sequence number identifies a draw, not a unique document.
            metrics.pop("drafter/train_unique_samples", None)
            elapsed = time.perf_counter() - started
            wall_per_step = elapsed / (step + 1 - start)
            # DSpark's legacy valid_token_count includes D-PACE weights.
            # Throughput counts supervised positions, not loss weights.
            token_count = self._training_metric_sums.get(
                f"{prefix}/eval_token_count", 0.0
            )
            metrics.update(
                step=step + 1,
                loss=loss_value,
                lr=lr_used[0],
                lr_groups=lr_used,
                grad_norm=gradient,
                step_seconds=duration,
                elapsed_seconds=elapsed,
                eta_seconds=wall_per_step * (end - step - 1),
                checkpoint_seconds=checkpoint_time,
                supervised_token_count=token_count,
                supervised_tokens_per_second=token_count / max(duration, 1e-12),
                acceptance_kind="training_teacher_forced_prefix",
            )
            if self.rank == 0:
                line = json.dumps(metrics, allow_nan=False)
                print(line, flush=True)
                with (output / "metrics.jsonl").open("a", encoding="utf-8") as log:
                    log.write(line + "\n")
        self.save(end, output)
        if self.rank == 0:
            atomic_write_json(
                output / "run.json",
                dict(
                    start=start,
                    end=end,
                    world_size=self.world,
                    losses=losses,
                    plan=self.plan,
                    elapsed_seconds=time.perf_counter() - started,
                    checkpoint_seconds=checkpoint_seconds,
                ),
            )
        if self.world > 1:
            dist.barrier()
        return losses
