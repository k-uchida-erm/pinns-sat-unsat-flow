"""
2D snapshot visualization: plot predictions at specific time steps.
"""
from typing import Optional
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
import xarray as xr
from src.config import DEVICE, DTYPE
from src.config.problem_config import ProblemConfig
from .utils_2d import (
    extract_time_coords, extract_spatial_coords,
    get_default_time_indices, get_optimal_axis_ticks
)


def plot_snapshots(model, ds: xr.Dataset, output_dir: Path,
                   time_indices: Optional[list] = None,
                   config: Optional[ProblemConfig] = None) -> None:
    """Plot 2D snapshots with true vs predicted comparison."""
    x_vals, z_vals = extract_spatial_coords(ds, config=config)
    t_vals = extract_time_coords(ds, config=config)
    psi_true = ds["psi"].to_numpy()

    Nx, Nz = len(x_vals), len(z_vals)
    if time_indices is None:
        time_indices = get_default_time_indices(ds, visualization_type="snapshot", config=config)
    else:
        time_indices = [i for i in time_indices if i < len(t_vals)]

    fig, axes = plt.subplots(len(time_indices), 2, figsize=(16, 4 * len(time_indices)))
    if len(time_indices) == 1:
        axes = axes.reshape(1, -1)

    for idx, t_idx in enumerate(time_indices):
        t = t_vals[t_idx]
        X, Z = np.meshgrid(x_vals, z_vals, indexing="ij")

        psi_true_t = psi_true[:, :, t_idx]

        grid_points = np.stack(
            np.meshgrid(x_vals, [0.0], z_vals, [t], indexing="ij"),
            axis=-1
        ).reshape(-1, 4)
        X_coords = torch.tensor(grid_points, dtype=DTYPE, device=DEVICE)
        with torch.no_grad():
            psi_pred = model(X_coords).cpu().numpy().reshape(Nx, Nz)
        x_ticks = get_optimal_axis_ticks(x_vals, axis_name="x", max_ticks=7)
        z_ticks = get_optimal_axis_ticks(z_vals, axis_name="z", max_ticks=6)

        ax = axes[idx, 0]
        im = ax.contourf(X, Z, psi_true_t, levels=20, cmap="viridis")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("z [m]")
        ax.set_xticks(x_ticks)
        ax.set_yticks(z_ticks)
        ax.invert_yaxis()
        plt.colorbar(im, ax=ax, label="psi [m]")

        ax = axes[idx, 1]
        im = ax.contourf(X, Z, psi_pred, levels=20, cmap="viridis")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("z [m]")
        ax.set_xticks(x_ticks)
        ax.set_yticks(z_ticks)
        ax.invert_yaxis()
        plt.colorbar(im, ax=ax, label="psi [m]")

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "snapshot.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")
