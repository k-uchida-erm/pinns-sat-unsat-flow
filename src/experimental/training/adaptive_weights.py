"""Adaptive loss-weight updates (GradNorm-like heuristic; experimental)."""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import torch


def maybe_update_adaptive_weights(
    *,
    step: int,
    model: torch.nn.Module,
    current_weights: Dict[str, float],
    loss_components: Dict[str, torch.Tensor],
    cfg: Dict,
) -> None:
    """Update weights in-place using a GradNorm-like heuristic.

    This is a lightweight approximation intended for experimentation.
    """
    if not cfg.get("enabled", False):
        return

    update_every = int(cfg.get("update_every", 100))
    if update_every <= 0 or (step + 1) % update_every != 0:
        return

    alpha = float(cfg.get("alpha", 0.5))
    w_min = float(cfg.get("w_min", 1e-6))
    w_max = float(cfg.get("w_max", 1e6))
    eps = float(cfg.get("eps", 1e-12))
    normalize = bool(cfg.get("normalize", True))
    keys = list(cfg.get("keys", ["pde", "bc", "ic", "obs"]))

    comp = {
        "pde": loss_components.get("loss_pde"),
        "bc": loss_components.get("loss_bc"),
        "ic": loss_components.get("loss_ic"),
        "obs": loss_components.get("loss_train"),
        "interface_head": loss_components.get("loss_interface_head"),
        "interface_flux": loss_components.get("loss_interface_flux"),
    }
    params: Iterable[torch.Tensor] = [p for p in model.parameters() if p.requires_grad]

    norms: Dict[str, float] = {}
    for key in keys:
        loss_k = comp.get(key)
        if loss_k is None:
            continue
        weight_k = float(current_weights.get(key, 0.0))
        if weight_k <= 0.0:
            continue

        grads = torch.autograd.grad(
            weight_k * loss_k,
            params,
            retain_graph=True,
            allow_unused=True,
        )
        sq = None
        for g in grads:
            if g is None:
                continue
            val = torch.sum(g.detach() ** 2)
            sq = val if sq is None else (sq + val)
        if sq is None:
            continue
        norms[key] = torch.sqrt(sq + eps).item()

    if not norms:
        return

    target = float(np.mean(list(norms.values())))
    for key, gnorm in norms.items():
        ratio = target / max(gnorm, eps)
        new_w = float(current_weights.get(key, 1.0)) * (ratio ** alpha)
        current_weights[key] = float(np.clip(new_w, w_min, w_max))

    if normalize:
        s = sum(float(current_weights.get(k, 0.0)) for k in keys)
        if s > 0:
            scale = len(keys) / s
            for k in keys:
                if k in current_weights:
                    current_weights[k] = float(current_weights[k]) * scale

