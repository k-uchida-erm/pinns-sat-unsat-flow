"""Experimental optimizer/scheduler helpers (non-default).

The default configuration uses a constant learning rate.
Schedulers are created only when explicitly enabled.
"""

from __future__ import annotations

from typing import Optional

import torch


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    scheduler_type: str,
    gamma: float,
    step_size: int,
) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
    """Create a scheduler if explicitly enabled.

    Convention:
    - If `gamma == 1.0`, LR decay is disabled and this returns None.
    - Only `step` scheduler is supported here.
    """
    if gamma == 1.0:
        return None
    if scheduler_type != "step":
        return None
    return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

