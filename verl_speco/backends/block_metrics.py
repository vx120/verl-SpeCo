# SPDX-License-Identifier: Apache-2.0
import torch


def block_acceptance_counts(
    block_correct: torch.Tensor, block_scored: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Accepted draft tokens summed over blocks, and the number of scored blocks.

    A greedy verifier takes a drafted block prefix and rejects everything from
    the first mismatch onward, so position ``k`` only counts when ``0..k`` are
    all correct. That is a prefix property, and it cannot be recovered from the
    per-position marginal accuracies, which count each position independently.

    Both arguments cover the **drafted** positions only, shaped
    ``[bsz, n_blocks, n_drafted]``. Callers own that slicing because the block
    layouts differ: DFlash keeps an unscored anchor at column 0 and must drop
    it, while Domino and DSpark build shifted labels where every column is a
    real prediction. Slicing inside here would silently discard their first
    drafted token and, worse, stop a wrong first token from truncating the
    block, which is the exact failure the metric exists to catch.

    ``block_scored`` must be the same mask the correctness was computed under,
    so that an unscored position reads as "no more prefix" rather than as a
    mismatch. Unscored positions terminate the prefix, because nothing beyond
    the supervised region can be counted as accepted.

    Returned as a sum and a count rather than a mean so the two reduce correctly
    across microbatches and across ranks. ``cumsum`` rather than ``cumprod``
    because it is the more broadly supported primitive across backends.
    """
    broken = (~(block_correct & block_scored)).cumsum(dim=-1)
    accepted = (broken == 0).sum(dim=-1)
    return accepted.sum().float(), block_scored.any(dim=-1).sum().float()
