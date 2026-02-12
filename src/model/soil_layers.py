"""Utilities for spatially varying (layered) soil parameters."""
import torch
import pandas as pd
from typing import Dict
from ..config import DEVICE, DTYPE


_SOIL_TENSOR_CACHE: Dict[int, Dict[str, torch.Tensor]] = {}


def _range_tensor(df: pd.DataFrame, col_min: str, col_max: str, default_min: float, default_max: float):
    """Convert min/max columns to tensors with safe defaults."""
    min_series = pd.to_numeric(df[col_min], errors='coerce').fillna(default_min)
    max_series = pd.to_numeric(df[col_max], errors='coerce').fillna(default_max)
    min_vals = min_series.to_numpy(dtype=float)
    max_vals = max_series.to_numpy(dtype=float)
    return (
        torch.tensor(min_vals, device=DEVICE, dtype=DTYPE).unsqueeze(0),
        torch.tensor(max_vals, device=DEVICE, dtype=DTYPE).unsqueeze(0),
    )


def _get_or_build_cache(soil_map: pd.DataFrame) -> Dict[str, torch.Tensor]:
    cache_key = id(soil_map)
    cached = _SOIL_TENSOR_CACHE.get(cache_key)
    if cached is not None and cached.get("_rows") == len(soil_map):
        return cached

    x_min, x_max = _range_tensor(soil_map, 'x_min', 'x_max', float('-inf'), float('inf'))
    y_min, y_max = _range_tensor(soil_map, 'y_min', 'y_max', float('-inf'), float('inf'))
    z_min, z_max = _range_tensor(soil_map, 'z_min', 'z_max', float('-inf'), float('inf'))

    def _param_tensor(name: str) -> torch.Tensor:
        vals = pd.to_numeric(soil_map[name], errors='coerce').fillna(0.0).to_numpy(dtype=float)
        return torch.tensor(vals, device=DEVICE, dtype=DTYPE).unsqueeze(0)

    cached = {
        "_rows": len(soil_map),
        "x_min": x_min, "x_max": x_max,
        "y_min": y_min, "y_max": y_max,
        "z_min": z_min, "z_max": z_max,
        "alpha": _param_tensor("alpha"),
        "n": _param_tensor("n"),
        "theta_r": _param_tensor("theta_r"),
        "theta_s": _param_tensor("theta_s"),
        "Ks": _param_tensor("Ks"),
        "Ss": _param_tensor("Ss"),
    }
    _SOIL_TENSOR_CACHE[cache_key] = cached
    return cached


def select_soil_params(X: torch.Tensor, soil_map: pd.DataFrame) -> Dict[str, torch.Tensor]:
    """
    Select VG-Mualem parameters for each sample in X based on spatial ranges.
    - soil_map rows define ranges (x_min/x_max, y_min/y_max, z_min/z_max) and parameters.
    - Falls back to the first row when no range matches.
    
    Returns parameters in physical units (no scaling applied).
    """
    if len(soil_map) == 1:
        p = soil_map.iloc[0]
        def to_scalar(name):  # convenience
            return torch.tensor([p[name]], device=DEVICE, dtype=DTYPE)
        return {
            'alpha': to_scalar('alpha'),
            'n': to_scalar('n'),
            'theta_r': to_scalar('theta_r'),
            'theta_s': to_scalar('theta_s'),
            'Ks': to_scalar('Ks'),
            'Ss': to_scalar('Ss'),
        }

    # Broadcast coordinates (batch, 1)
    x = X[:, 0:1]
    y = X[:, 1:2]
    z = X[:, 2:3]

    cache = _get_or_build_cache(soil_map)
    x_min, x_max = cache["x_min"], cache["x_max"]
    y_min, y_max = cache["y_min"], cache["y_max"]
    z_min, z_max = cache["z_min"], cache["z_max"]

    # Mask: (batch, L)
    mask = (
        (x >= x_min) & (x <= x_max) &
        (y >= y_min) & (y <= y_max) &
        (z >= z_min) & (z <= z_max)
    ).float()

    # Fallback: if no layer matches, use the first layer
    no_match = (mask.sum(dim=1, keepdim=True) == 0)
    if no_match.any():
        mask[no_match.squeeze(1), 0] = 1.0

    # Normalize mask to handle overlapping layers (take weighted average)
    mask_sum = mask.sum(dim=1, keepdim=True).clamp(min=1e-9)
    mask_normalized = mask / mask_sum

    def pick(param_name: str) -> torch.Tensor:
        vals = cache[param_name]
        return (mask_normalized * vals).sum(dim=1, keepdim=True)

    return {
        'alpha': pick('alpha'),
        'n': pick('n'),
        'theta_r': pick('theta_r'),
        'theta_s': pick('theta_s'),
        'Ks': pick('Ks'),
        'Ss': pick('Ss'),
    }
