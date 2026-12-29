# SPDX-License-Identifier: Apache-2.0
"""Metric aggregation shared by rollout and exported-state training."""

from typing import Any, Optional
import torch

_VAT_METRIC_KEYS = (
    "kd_loss",
    "accept_loss",
    "self_cov_loss",
    "ce_loss",
    "mean_accepted",
    "sim_vs_obs_visible_accept_gap",
)
_OPD_METRIC_KEYS = ("loss", "trace_blocks", "random_blocks", "visible_tokens")


class TrainingMetricsMixin:
    def get_training_metrics(self) -> dict[str, float]:
        sums = dict(self._training_metric_sums)
        steps = max(int(self._training_metric_steps), 1)
        metrics: dict[str, float] = {
            f"opd/{key}": float(value)
            for key, value in getattr(self, "_opd_replay_filter_counts", {}).items()
        }
        for key, value in sums.items():
            if key.startswith("timing_s/drafter_"):
                metrics[key] = value
        prefix = self._block_drafter_metric_prefix()
        if f"{prefix}/loss" in sums:
            metrics[f"{prefix}/loss"] = sums[f"{prefix}/loss"] / steps
        vat_batches = sums.get(f"{prefix}/vat/batch_count", 0.0)
        if vat_batches > 0:
            for key in _VAT_METRIC_KEYS:
                if f"{prefix}/vat/{key}" in sums:
                    metrics[f"{prefix}/vat/{key}"] = (
                        sums[f"{prefix}/vat/{key}"] / vat_batches
                    )
        opd_batches = sums.get(f"{prefix}/opd/batch_count", 0.0)
        if opd_batches > 0:
            for key in _OPD_METRIC_KEYS:
                metrics[f"{prefix}/opd/{key}"] = (
                    sums[f"{prefix}/opd/{key}"] / opd_batches
                )
        selector_weight = sums.get(f"{prefix}/selector_weight_count", 0.0)
        if selector_weight > 0:
            metrics[f"{prefix}/selector_loss"] = (
                sums[f"{prefix}/selector_loss_sum"] / selector_weight
            )
        selector_tokens = sums.get(f"{prefix}/selector_token_count", 0.0)
        if selector_tokens > 0:
            metrics[f"{prefix}/selector_accuracy"] = (
                sums.get(f"{prefix}/selector_correct_count", 0.0) / selector_tokens
            )
        correct = sums.get(f"{prefix}/correct_count", 0.0)
        eval_tokens = sums.get(f"{prefix}/eval_token_count", 0.0)
        if eval_tokens > 0:
            metrics[f"{prefix}/accuracy"] = correct / eval_tokens
        scored_blocks = sums.get(f"{prefix}/scored_block_count", 0.0)
        if scored_blocks > 0:
            # Same convention as the rollout-side drafter/spec_decode/
            # mean_acceptance_length: the leading 1.0 is the token the target
            # emits itself at each verification step, not a drafted one, so the
            # training metric predicts the served one instead of sitting a token
            # below it on the same dashboard.
            metrics[f"{prefix}/mean_acceptance_length"] = 1.0 + (
                sums.get(f"{prefix}/accepted_length_sum", 0.0) / scored_blocks
            )
        quality_tokens = sums.get(f"{prefix}/quality_token_count", 0.0)
        if quality_tokens > 0:
            metrics[f"{prefix}/top1_acc"] = (
                sums.get(f"{prefix}/top1_correct_count", 0.0) / quality_tokens
            )
            metrics[f"{prefix}/top5_acc"] = (
                sums.get(f"{prefix}/top5_correct_count", 0.0) / quality_tokens
            )
        simulated_accept_blocks = sums.get(
            f"{prefix}/simulated_accept_block_count", 0.0
        )
        if simulated_accept_blocks > 0:
            metrics[f"{prefix}/simulated_acc_len"] = (
                sums.get(f"{prefix}/simulated_accept_length_sum", 0.0)
                / simulated_accept_blocks
            )
        ce_tokens = sums.get(f"{prefix}/ce_weighted_token_count", 0.0)
        if ce_tokens > 0:
            metrics[f"{prefix}/ce_loss"] = (
                sums.get(f"{prefix}/ce_loss_sum", 0.0) / ce_tokens
            )
        feature_blocks = sums.get(f"{prefix}/feature_block_count", 0.0)
        if feature_blocks > 0:
            metrics[f"{prefix}/feature_loss"] = (
                sums.get(f"{prefix}/feature_loss_sum", 0.0) / feature_blocks
            )
        l1_tokens = sums.get(f"{prefix}/l1_weighted_token_count", 0.0)
        if l1_tokens > 0:
            metrics[f"{prefix}/l1_loss"] = (
                sums.get(f"{prefix}/l1_loss_sum", 0.0) / l1_tokens
            )
        lk_tokens = sums.get(f"{prefix}/lk_weighted_token_count", 0.0)
        if lk_tokens > 0:
            metrics[f"{prefix}/lk_loss"] = (
                sums.get(f"{prefix}/lk_loss_sum", 0.0) / lk_tokens
            )
        lk_diagnostic_tokens = sums.get(f"{prefix}/lk_diagnostic_token_count", 0.0)
        if lk_diagnostic_tokens > 0:
            for metric_name in ("acceptance", "kl_weight", "forward_kl", "tv"):
                metrics[f"{prefix}/lk/{metric_name}"] = (
                    sums.get(f"{prefix}/lk_{metric_name}_sum", 0.0)
                    / lk_diagnostic_tokens
                )
        confidence_tokens = sums.get(f"{prefix}/confidence_weighted_token_count", 0.0)
        if confidence_tokens > 0:
            metrics[f"{prefix}/confidence_loss"] = (
                sums.get(f"{prefix}/confidence_loss_sum", 0.0) / confidence_tokens
            )
            metrics[f"{prefix}/confidence_accept_rate"] = (
                sums.get(f"{prefix}/confidence_accept_rate_sum", 0.0)
                / confidence_tokens
            )
            metrics[f"{prefix}/confidence_pred_mean"] = (
                sums.get(f"{prefix}/confidence_pred_mean_sum", 0.0) / confidence_tokens
            )
        for key in (
            f"{prefix}/valid_token_count",
            f"{prefix}/weighted_token_count",
            f"{prefix}/ce_weighted_token_count",
            f"{prefix}/l1_weighted_token_count",
            f"{prefix}/lk_weighted_token_count",
            f"{prefix}/lk_diagnostic_token_count",
            f"{prefix}/confidence_weighted_token_count",
            f"{prefix}/quality_token_count",
            f"{prefix}/accepted_length_sum",
            f"{prefix}/scored_block_count",
            f"{prefix}/sanitized_rows",
            f"{prefix}/masked_rows",
            f"{prefix}/sampled_vocab_size",
            f"{prefix}/loss_mode_id",
        ):
            if key in sums:
                metrics[key] = sums[key] / steps
        metrics[f"{prefix}/metric_steps"] = float(self._training_metric_steps)
        metrics["drafter/train_sample_draws"] = float(
            getattr(self, "_training_sample_draws", 0)
        )
        metrics["drafter/train_unique_samples"] = float(
            len(getattr(self, "_training_unique_sample_ids", ()))
        )
        if getattr(self, "dspark_history_window", 0):
            metrics["drafter/dspark_history_micro_batches"] = float(
                self._dspark_history_micro_batches
            )
            metrics["drafter/dspark_history_evicted_samples"] = float(
                getattr(self, "_dspark_history_evicted", 0)
            )
            history_counts = {
                "selected_samples": self._dspark_history_selected_samples,
                "prepared_samples": self._dspark_history_prepared_samples,
                "samples_without_head": self._dspark_history_samples_without_head,
                "capacity_evictions": self.data_buffer.capacity_evictions,
                "capacity_rejections": self.data_buffer.capacity_rejections,
            }
            metrics.update(
                {
                    f"drafter/dspark_history_{key}": float(value)
                    for key, value in history_counts.items()
                }
            )
            metrics["drafter/dspark_history_head_versions"] = float(
                len(self._target_lm_head_snapshots)
            )
            # Logical bytes referenced by this rank; shared snapshots can
            # appear in more than one rank's metrics.
            metrics["drafter/dspark_history_head_cpu_bytes"] = float(
                sum(
                    tensor.numel() * tensor.element_size()
                    for snapshot in self._target_lm_head_snapshots.values()
                    for tensor in (snapshot["weight"], snapshot["row_indices"])
                    if tensor is not None
                )
            )
            head = self._target_lm_head_module()
            if head is not None:
                metrics["drafter/dspark_history_head_device_bytes"] = float(
                    head.weight.numel() * head.weight.element_size()
                    if head.weight.device.type not in {"cpu", "meta"}
                    else 0
                )
        metrics["drafter/optimizer_steps_total"] = float(self.optimizer_steps_total)
        if self.optimizer is not None and self.optimizer.param_groups:
            from verl_speco.backends.optimizers import drafter_learning_rate_metrics

            metrics.update(drafter_learning_rate_metrics(self.optimizer))

        count_prefix = f"{prefix}/count_per_position/"
        positions = sorted(
            int(key.removeprefix(count_prefix))
            for key in sums
            if key.startswith(count_prefix) and key.removeprefix(count_prefix).isdigit()
        )
        if not positions:
            positions = list(
                range(int(self._block_drafter_config_value("block_size", 16)))
            )
        for pos in positions:
            count_key = f"{prefix}/count_per_position/{pos}"
            count = sums.get(count_key, 0.0)
            if count <= 0:
                continue
            metrics[count_key] = count / steps
            loss_sum = sums.get(f"{prefix}/loss_sum_per_position/{pos}", 0.0)
            correct_sum = sums.get(f"{prefix}/correct_per_position/{pos}", 0.0)
            metrics[f"{prefix}/loss_per_position/{pos}"] = loss_sum / count
            metrics[f"{prefix}/accuracy_per_position/{pos}"] = correct_sum / count
        return metrics

    def record_training_timing(self, metric_name: str, elapsed_sec: float) -> None:
        if elapsed_sec < 0:
            return
        key = (
            metric_name
            if metric_name.startswith("timing_s/")
            else f"timing_s/{metric_name}"
        )
        self._training_metric_sums[key] = self._training_metric_sums.get(
            key, 0.0
        ) + float(elapsed_sec)

    def _pack_training_diagnostics(
        self, loss_dict: dict[str, Any]
    ) -> tuple[list[str], Optional[torch.Tensor]]:
        diagnostics = loss_dict.get("diagnostics")
        if not isinstance(diagnostics, dict):
            return [], None
        prefix = self._block_drafter_metric_prefix()
        scalar_keys = {
            "feature_loss_sum": f"{prefix}/feature_loss_sum",
            "feature_block_count": f"{prefix}/feature_block_count",
            "correct_count": f"{prefix}/correct_count",
            "eval_token_count": f"{prefix}/eval_token_count",
            "accepted_length_sum": f"{prefix}/accepted_length_sum",
            "scored_block_count": f"{prefix}/scored_block_count",
            "top1_correct_count": f"{prefix}/top1_correct_count",
            "top5_correct_count": f"{prefix}/top5_correct_count",
            "quality_token_count": f"{prefix}/quality_token_count",
            "valid_token_count": f"{prefix}/valid_token_count",
            "weighted_token_count": f"{prefix}/weighted_token_count",
            "simulated_accept_length_sum": f"{prefix}/simulated_accept_length_sum",
            "simulated_accept_block_count": f"{prefix}/simulated_accept_block_count",
            "ce_loss_sum": f"{prefix}/ce_loss_sum",
            "ce_weighted_token_count": f"{prefix}/ce_weighted_token_count",
            "l1_loss_sum": f"{prefix}/l1_loss_sum",
            "l1_weighted_token_count": f"{prefix}/l1_weighted_token_count",
            # DSpark confidence head.
            "confidence_loss_sum": f"{prefix}/confidence_loss_sum",
            "confidence_weighted_token_count": f"{prefix}/confidence_weighted_token_count",
            "confidence_accept_rate_sum": f"{prefix}/confidence_accept_rate_sum",
            "confidence_pred_mean_sum": f"{prefix}/confidence_pred_mean_sum",
            # DFlash2 candidate selector.
            "selector_loss": f"{prefix}/selector_loss",
            "selector_loss_sum": f"{prefix}/selector_loss_sum",
            "selector_weight_count": f"{prefix}/selector_weight_count",
            "selector_correct_count": f"{prefix}/selector_correct_count",
            "selector_base_correct_count": f"{prefix}/selector_base_correct_count",
            "selector_token_count": f"{prefix}/selector_token_count",
            "selector_coverage_count": f"{prefix}/selector_coverage_count",
            "selector_active_count": f"{prefix}/selector_active_count",
            "lk_loss_sum": f"{prefix}/lk_loss_sum",
            "lk_weighted_token_count": f"{prefix}/lk_weighted_token_count",
            "lk_diagnostic_token_count": f"{prefix}/lk_diagnostic_token_count",
            "lk_acceptance_sum": f"{prefix}/lk_acceptance_sum",
            "lk_kl_weight_sum": f"{prefix}/lk_kl_weight_sum",
            "lk_forward_kl_sum": f"{prefix}/lk_forward_kl_sum",
            "lk_tv_sum": f"{prefix}/lk_tv_sum",
            "sanitized_rows": f"{prefix}/sanitized_rows",
            "masked_rows": f"{prefix}/masked_rows",
            "sampled_vocab_size": f"{prefix}/sampled_vocab_size",
            "loss_mode_id": f"{prefix}/loss_mode_id",
        }
        for key in (*_VAT_METRIC_KEYS, "batch_count"):
            scalar_keys[f"vat/{key}"] = f"{prefix}/vat/{key}"
        for key in (*_OPD_METRIC_KEYS, "batch_count"):
            scalar_keys[f"opd/{key}"] = f"{prefix}/opd/{key}"
        vector_keys = {
            "loss_sum_per_position": f"{prefix}/loss_sum_per_position",
            "correct_per_position": f"{prefix}/correct_per_position",
            "count_per_position": f"{prefix}/count_per_position",
        }
        metric_keys: list[str] = []
        values: list[torch.Tensor] = []
        for source_key, metric_key in scalar_keys.items():
            value = diagnostics.get(source_key)
            if not isinstance(value, torch.Tensor):
                continue
            metric_keys.append(metric_key)
            values.append(value.detach().float().reshape(1))

        for source_key, metric_prefix in vector_keys.items():
            value = diagnostics.get(source_key)
            if not isinstance(value, torch.Tensor):
                continue
            metric_keys.extend(f"{metric_prefix}/{idx}" for idx in range(value.numel()))
            values.append(value.detach().float().reshape(-1))

        return metric_keys, torch.cat(values) if values else None

    def _accumulate_training_diagnostics(
        self, keys: list[str], values: list[float]
    ) -> None:
        for key, value in zip(keys, values, strict=True):
            self._training_metric_sums[key] = self._training_metric_sums.get(
                key, 0.0
            ) + float(value)
