# SPDX-License-Identifier: Apache-2.0
"""LinearSpec adapter for the common drafter compute_loss contract."""

import torch
import torch.nn.functional as F

from verl_speco.backends.block_metrics import block_acceptance_counts
from verl_speco.models.linearspec import LinearSpecModel


class LinearSpecTrainerBackend:
    model_type = "linearspec"

    def compute_loss(self, model, batch, _current_pad_size=None):
        output = model(**batch)
        loss = output["loss"]
        with torch.no_grad():
            labels = batch["labels"]
            valid = labels != -100
            if batch.get("loss_mask") is not None:
                valid = valid & batch["loss_mask"].bool()
            correct = (output["tokens"] == labels) & valid
            ce = F.cross_entropy(
                output["logits"].detach().float().flatten(0, 1),
                labels.flatten(),
                reduction="none",
                ignore_index=-100,
            ).view_as(labels)
            counts = valid.float().sum(0)
            loss_sums = (ce * valid).sum(0)
            correct_sums = correct.float().sum(0)
            accepted, blocks = block_acceptance_counts(correct[:, None], valid[:, None])
            diagnostics = dict(
                correct_count=correct.sum().float(),
                eval_token_count=valid.sum().float(),
                accepted_length_sum=accepted,
                scored_block_count=blocks,
                count_per_position=counts,
                correct_per_position=correct_sums,
                loss_sum_per_position=loss_sums,
                # Report the D-PACE objective, not a second unweighted CE objective.
                ce_loss_sum=output["token_loss"].detach() * blocks,
                ce_weighted_token_count=blocks,
                feature_loss_sum=output["feature_loss"].detach() * blocks,
                feature_block_count=blocks,
                valid_token_count=valid.sum().float(),
            )
        return dict(
            total_local_ploss=loss,
            total_local_vloss=loss.new_zeros(()),
            local_num_tokens=loss.new_ones(()),
            v_weight=0.0,
            p_weight=1.0,
            diagnostics=diagnostics,
            loss_per_position=loss_sums / counts.clamp_min(1),
            acc_per_position=correct_sums / counts.clamp_min(1),
            count_per_position=counts,
        )

    def save_model(self, model, directory):
        model.save_pretrained(directory)

    def restore_model(self, model, directory, device, dtype):
        restored = LinearSpecModel.from_pretrained(
            directory, device=device, dtype=dtype
        )
        model.load_state_dict(restored.state_dict(), strict=True)
