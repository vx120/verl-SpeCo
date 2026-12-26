# SPDX-License-Identifier: Apache-2.0
"""LinearSpec: Qwen3.5 target-memory drafting (independent of legacy DSpark)."""

from .model import LinearSpecConfig, LinearSpecModel
from .memory import TargetMemory, capture_prefix, prepare_example
from .generation import LinearSpecSession

__all__ = [
    "LinearSpecConfig",
    "LinearSpecModel",
    "LinearSpecSession",
    "TargetMemory",
    "capture_prefix",
    "prepare_example",
]
