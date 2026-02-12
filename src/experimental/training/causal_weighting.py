"""Causal temporal weighting for PDE residuals (experimental; optional)."""

from __future__ import annotations

from typing import Dict, Optional

import torch


def weighted_mean(values: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    w_sum = torch.sum(w)
    if torch.isnan(w_sum) or torch.isinf(w_sum) or w_sum <= 0:
        return torch.mean(values)
    return torch.sum(w * values) / w_sum


def causal_time_weights(
    t: torch.Tensor,
    values: torch.Tensor,
    *,
    n_windows: int = 20,
    beta: float = 5.0,
    eps: float = 1e-12,
    t_min: Optional[float] = None,
    t_max: Optional[float] = None,
) -> torch.Tensor:
    """Causal temporal weighting (Wang et al., 2023-style).

    The time axis is partitioned into windows; later windows are downweighted
    based on the cumulative residual of earlier windows.
    """
    if n_windows <= 1:
        return torch.ones_like(values)

    if t_min is None:
        t_min = float(torch.min(t).item())
    if t_max is None:
        t_max = float(torch.max(t).item())
    if t_max <= t_min:
        return torch.ones_like(values)

    tau = (t - t_min) / (t_max - t_min)
    tau = torch.clamp(tau, 0.0, 1.0)
    bins = torch.clamp((tau * n_windows).to(torch.long), 0, n_windows - 1)

    means = []
    for k in range(n_windows):
        mask = bins == k
        if torch.any(mask):
            means.append(torch.mean(values[mask]))
        else:
            means.append(torch.tensor(0.0, device=values.device, dtype=values.dtype))
    means = torch.stack(means)

    cum = torch.cumsum(means, dim=0)
    prev = torch.cat([torch.zeros_like(cum[:1]), cum[:-1]], dim=0)
    c = torch.exp(-beta * prev)
    c = torch.clamp(c, min=eps)
    return c[bins].reshape_as(values)


def apply_causal_weighting_to_pde_loss(
    *,
    X: torch.Tensor,
    res2: torch.Tensor,
    cfg: Dict,
) -> torch.Tensor:
    """Return PDE loss with optional causal time weighting."""
    if not cfg.get("enabled", False):
        return torch.mean(res2)
    if cfg.get("apply_to", "pde") not in ("pde", "all"):
        return torch.mean(res2)

    w_t = causal_time_weights(
        X[:, 3].detach(),
        res2.detach(),
        n_windows=int(cfg.get("n_windows", 20)),
        beta=float(cfg.get("beta", 5.0)),
        eps=float(cfg.get("eps", 1e-12)),
    )
    return weighted_mean(res2, w_t)

