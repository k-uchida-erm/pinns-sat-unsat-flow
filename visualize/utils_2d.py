"""
Shared utilities for 2D visualization.
"""
from typing import Optional
import numpy as np
import xarray as xr
from src.config.problem_config import ProblemConfig
from src.data import extract_coords_from_dataset


def extract_time_coords(ds: xr.Dataset, config: Optional[ProblemConfig] = None) -> np.ndarray:
    """Extract time coordinates and convert to float hours."""
    _, _, _, t_vals = extract_coords_from_dataset(ds, config=config)
    return t_vals


def extract_spatial_coords(ds: xr.Dataset, config: Optional[ProblemConfig] = None) -> tuple:
    """Extract spatial coordinates and convert to physical units."""
    x_vals, _, z_vals, _ = extract_coords_from_dataset(ds, config=config)
    return x_vals, z_vals


def get_time_indices_by_ratio(t_vals: np.ndarray, ratios: list) -> list:
    """Get time indices based on ratios of the time range."""
    if len(t_vals) == 0:
        return []

    t_min, t_max = t_vals.min(), t_vals.max()
    time_indices = []

    for ratio in ratios:
        target_time = t_min + ratio * (t_max - t_min)
        idx = int(np.argmin(np.abs(t_vals - target_time)))
        if idx not in time_indices:
            time_indices.append(idx)

    return sorted(time_indices)


def get_default_time_indices(ds: xr.Dataset, visualization_type: str = "snapshot",
                             config: Optional[ProblemConfig] = None) -> list:
    """Get default time indices based on visualization type."""
    t_vals = extract_time_coords(ds, config=config)

    if visualization_type == "surface":
        ratios = [0.0, 0.25, 0.5, 0.75, 1.0]
    elif visualization_type == "snapshot":
        ratios = [0.0, 0.25, 0.5, 0.75, 1.0]
    elif visualization_type == "error":
        ratios = [0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0]
    else:
        ratios = [0.0, 0.25, 0.5, 0.75, 1.0]

    return get_time_indices_by_ratio(t_vals, ratios)


def optimize_axis_ticks(min_val: float, max_val: float, max_ticks: int = 7,
                        prefer_round: bool = True) -> np.ndarray:
    """Optimize axis ticks with nice intervals."""
    if min_val >= max_val:
        return np.array([min_val])

    range_val = max_val - min_val
    rough_interval = range_val / (max_ticks - 1)
    magnitude = 10 ** np.floor(np.log10(rough_interval))
    normalized = rough_interval / magnitude

    if prefer_round:
        if normalized <= 1.0:
            nice_interval = 1.0 * magnitude
        elif normalized <= 2.0:
            nice_interval = 2.0 * magnitude
        elif normalized <= 5.0:
            nice_interval = 5.0 * magnitude
        else:
            nice_interval = 10.0 * magnitude
    else:
        if normalized <= 1.5:
            nice_interval = 1.0 * magnitude
        elif normalized <= 3.0:
            nice_interval = 2.0 * magnitude
        elif normalized <= 7.0:
            nice_interval = 5.0 * magnitude
        else:
            nice_interval = 10.0 * magnitude

    start = np.floor(min_val / nice_interval) * nice_interval
    end = np.ceil(max_val / nice_interval) * nice_interval
    ticks = np.arange(start, end + nice_interval * 0.5, nice_interval)
    ticks = ticks[(ticks >= min_val - nice_interval * 0.01) &
                  (ticks <= max_val + nice_interval * 0.01)]
    return ticks


def get_optimal_axis_ticks(coords: np.ndarray, axis_name: str = "x",
                           max_ticks: int = 7) -> np.ndarray:
    """Calculate optimized axis ticks from coordinate array."""
    if len(coords) == 0:
        return np.array([])

    min_val = float(coords.min())
    max_val = float(coords.max())
    return optimize_axis_ticks(min_val, max_val, max_ticks=max_ticks)
