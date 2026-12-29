# SPDX-License-Identifier: Apache-2.0
"""DSpark loss interface shared by rollout and native export consumers."""

import torch


class DSparkLossInterface:
    def compute_loss(self, model, batch, _current_pad_size):
        if batch.get("specopd", False):
            from verl_speco.backends.specopd_forward import compute_specopd_backend_loss

            return compute_specopd_backend_loss(self, model, batch)
        if getattr(self, "use_ulysses_sp", False):
            raise NotImplementedError(
                "DSpark drafter training does not support Ulysses sequence parallel yet"
            )
        if self.target_lm_head is None:
            raise ValueError("DSpark target_lm_head is not initialized")

        draft_model = model.module if hasattr(model, "module") else model
        hidden_states = batch["hidden_states"]
        num_context_layers = draft_model.draft_model.num_context_layers
        per_layer_dim = hidden_states.shape[-1] // num_context_layers
        hidden_states_list = list(hidden_states.split(per_layer_dim, dim=-1))

        target_norm_kwargs = {}
        if batch.get("last_hidden_state_norm") not in {
            None,
            "target_final_norm",
            "raw_target_residual",
        }:
            raise ValueError("Unknown DSpark final hidden state")
        if batch.get("last_hidden_state_norm") == "raw_target_residual":
            training = self.config.rollout.drafter.training
            if (
                batch.get("hidden_source") != "standalone_vllm_reference"
                or training.get("mode") != "offline"
                or training.get("feature_store", {}).get("type")
                not in {"tq", "ray_reference"}
                or training.get("use_logits", False)
                or training.get("transfer_queue", {})
                .get("expected_feature", {})
                .get("payload_kind")
                != "vllm_reference"
            ):
                raise ValueError(
                    "Raw DSpark targets are restricted to standalone vLLM file input"
                )
            target_norm_kwargs = {
                "target_hidden_is_raw": True,
                "hidden_source": batch["hidden_source"],
            }
        anchor_kwargs = {}
        if (
            "preselected_anchor_positions" in batch
            or "preselected_anchor_keep_mask" in batch
        ):
            if any(
                not isinstance(batch.get(key), torch.Tensor)
                for key in (
                    "preselected_anchor_positions",
                    "preselected_anchor_keep_mask",
                )
            ):
                raise ValueError(
                    "Preselected anchor positions and keep mask must both be tensors"
                )
            anchor_kwargs = {
                key: batch.get(key)
                for key in (
                    "preselected_anchor_positions",
                    "preselected_anchor_keep_mask",
                )
            }
        if "preselected_lk_weight" in batch:
            anchor_kwargs["preselected_lk_weight"] = batch["preselected_lk_weight"]
        if "preselected_confidence_scale" in batch:
            anchor_kwargs["preselected_confidence_scale"] = batch[
                "preselected_confidence_scale"
            ]
        for key in (
            "preselected_l1_scale",
            "preselected_lk_scale",
            "preselected_ce_scale",
            "preselected_restricted_vocab",
            "dpace_anchor_count",
        ):
            if key in batch:
                anchor_kwargs[key] = batch[key]
        if batch.get("capture_sample_coverage"):
            target_norm_kwargs["capture_sample_coverage"] = True
        loss, accuracy, loss_pp, acc_pp, count_pp, diagnostics = model(
            input_ids=batch["input_ids"],
            hidden_states_list=hidden_states_list,
            loss_mask=batch["loss_mask"],
            lm_head_weight=self.target_lm_head.fc.weight,
            target_last_hidden_states=batch.get("target_last_hidden_states"),
            document_ids=batch.get("document_ids"),
            opd_trace=batch.get("opd_trace"),
            next_token_ids=batch.get("next_token_ids"),
            next_token_loss_mask=batch.get("next_token_loss_mask"),
            label_ids=batch.get("label_ids"),
            label_mask=batch.get("label_mask"),
            **anchor_kwargs,
            **target_norm_kwargs,
        )
        local_num_tokens = diagnostics.get("ce_weighted_token_count")
        if not torch.is_tensor(local_num_tokens):
            local_num_tokens = count_pp.sum()
        local_num_tokens = local_num_tokens.to(loss.device, dtype=loss.dtype)
        return {
            "total_local_vloss": torch.tensor(0.0, device=batch["input_ids"].device),
            "total_local_ploss": loss
            if "preselected_ce_scale" in batch
            else loss * local_num_tokens,
            "local_num_tokens": local_num_tokens,
            "active_sample_indices": diagnostics.get("active_sample_indices"),
            "v_weight": 0.0,
            "p_weight": 1.0,
            "accuracy": accuracy.detach(),
            "loss_per_position": loss_pp.detach(),
            "acc_per_position": acc_pp.detach(),
            "count_per_position": count_pp.detach(),
            "diagnostics": {
                key: value.detach() if torch.is_tensor(value) else value
                for key, value in diagnostics.items()
            },
        }
