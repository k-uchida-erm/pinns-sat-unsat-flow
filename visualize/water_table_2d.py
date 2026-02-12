"""
Water table visualization: plot psi=0 contour (water table elevation) vs x.
"""
from typing import Optional
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import xarray as xr
from src.config import DEVICE, DTYPE
from src.config.problem_config import ProblemConfig
from .utils_2d import extract_time_coords, extract_spatial_coords, get_optimal_axis_ticks

# Light styling (match psi_profiles)
sns.set_style(
    "whitegrid",
    {
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
    },
)
plt.rcParams["font.size"] = 10
plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["grid.linewidth"] = 0.5
plt.rcParams["figure.dpi"] = 120


def find_water_table_depth(psi_grid: np.ndarray, z_vals: np.ndarray) -> np.ndarray:
    """Find z where psi is closest to zero for each x (robust to oscillations)."""
    Nx, Nz = psi_grid.shape
    water_table_z = np.full(Nx, np.nan)

    for xi in range(Nx):
        psi_profile = psi_grid[xi, :]
        sign_changes = np.where(np.diff(np.sign(psi_profile)) != 0)[0]
        if len(sign_changes) > 0:
            # Choose the sign change closest to psi=0 (minimize |psi1|+|psi2|)
            best_idx = None
            best_score = None
            for idx in sign_changes:
                psi1, psi2 = psi_profile[idx], psi_profile[idx + 1]
                score = abs(psi1) + abs(psi2)
                if best_score is None or score < best_score:
                    best_score = score
                    best_idx = idx
            idx = int(best_idx)
            z1, z2 = z_vals[idx], z_vals[idx + 1]
            psi1, psi2 = psi_profile[idx], psi_profile[idx + 1]
            if psi2 != psi1:
                water_table_z[xi] = z1 + (0.0 - psi1) * (z2 - z1) / (psi2 - psi1)
            else:
                water_table_z[xi] = z1
        else:
            # Fallback: nearest to psi=0
            zero_idx = int(np.argmin(np.abs(psi_profile)))
            water_table_z[xi] = z_vals[zero_idx]

    return water_table_z


def _to_elevation(z_vals: np.ndarray, z_depth: np.ndarray, z_positive: str) -> np.ndarray:
    """Convert z coordinate to elevation for plotting.

    NOTE:
        For z_positive == "down", the converted physical coordinates in this project often
        span [0, z_vals.max()] (e.g., 0..1.95) rather than [0, domain.z_max] (e.g., 2.0),
        depending on the index-to-physical scaling. To keep the water table plot consistent
        with the actual coordinates used in the dataset/model evaluation, we use z_vals.max()
        as the bottom reference for elevation.
    """
    if str(z_positive).lower() == "down":
        return z_vals.max() - z_depth
    return z_depth


def plot_water_table(model, ds: xr.Dataset, output_dir: Path,
                     target_times: Optional[list] = None,
                     config: Optional[ProblemConfig] = None) -> None:
    """Plot water table elevation vs x coordinate at specified times."""
    x_vals, z_vals = extract_spatial_coords(ds, config=config)
    t_vals = extract_time_coords(ds, config=config)
    psi_true = ds["psi"].to_numpy()
    z_positive = (config.domain.z_positive if config is not None and config.domain is not None else "down")
    Nx, Nz = len(x_vals), len(z_vals)

    if target_times is None:
        target_times = [0, 2, 3, 4, 8]

    time_indices = []
    actual_times = []
    for target_t in target_times:
        idx = int(np.argmin(np.abs(t_vals - target_t)))
        if idx not in time_indices:
            time_indices.append(idx)
            actual_times.append(t_vals[idx])

    fig, ax = plt.subplots(1, 1, figsize=(7, 5.5))
    pred_colors = ["#E74C3C", "#3498DB", "#2ECC71", "#F39C12", "#9B59B6", "#1ABC9C"]
    true_colors = ["#C0392B", "#2980B9", "#27AE60", "#D35400", "#8E44AD", "#16A085"]

    obs_labeled = False
    for idx, (t_idx, t) in enumerate(zip(time_indices, actual_times)):
        psi_true_t = psi_true[:, :, t_idx]
        water_table_z = find_water_table_depth(psi_true_t, z_vals)
        water_table_elev = _to_elevation(z_vals, water_table_z, z_positive)
        valid_mask = ~np.isnan(water_table_z)
        if np.any(valid_mask):
            ax.plot(
                x_vals[valid_mask],
                water_table_elev[valid_mask],
                "--",
                color=true_colors[idx % len(true_colors)],
                linewidth=1.4,
                alpha=0.8,
                label="Observed" if not obs_labeled else "",
            )
            obs_labeled = True

    for idx, (t_idx, t) in enumerate(zip(time_indices, actual_times)):
        t_val = t_vals[t_idx]
        grid_points = np.stack(
            np.meshgrid(x_vals, [0.0], z_vals, [t_val], indexing="ij"),
            axis=-1
        ).reshape(-1, 4)
        X_coords = torch.tensor(grid_points, dtype=DTYPE, device=DEVICE)
        with torch.no_grad():
            psi_pred = model(X_coords).cpu().numpy().reshape(Nx, Nz)

        water_table_z = find_water_table_depth(psi_pred, z_vals)
        water_table_elev = _to_elevation(z_vals, water_table_z, z_positive)

        valid_mask = ~np.isnan(water_table_z)
        if np.any(valid_mask):
            ax.plot(
                x_vals[valid_mask],
                water_table_elev[valid_mask],
                color=pred_colors[idx % len(pred_colors)],
                linewidth=1.6,
                alpha=0.9,
                label=f"t={t:.1f} h",
            )

    ax.set_xlabel("X Coordinate (m)")
    ax.set_ylabel("Water Table Elevation (m)")
    ax.grid(True, alpha=0.2, linestyle="-", linewidth=0.6)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", framealpha=0.95, fontsize=9)

    x_ticks = get_optimal_axis_ticks(x_vals, axis_name="x", max_ticks=7)
    ax.set_xticks(x_ticks)

    all_water_tables = []
    for t_idx, t in zip(time_indices, actual_times):
        psi_true_t = psi_true[:, :, t_idx]
        wt_z = find_water_table_depth(psi_true_t, z_vals)
        wt_elev = _to_elevation(z_vals, wt_z, z_positive)
        all_water_tables.extend(wt_elev[~np.isnan(wt_elev)])

    if len(all_water_tables) > 0:
        y_min = np.min(all_water_tables)
        y_max = np.max(all_water_tables)
        y_range = y_max - y_min
        ax.set_ylim(y_min - 0.1 * y_range, y_max + 0.1 * y_range)
        y_ticks = get_optimal_axis_ticks(np.array(all_water_tables), axis_name="y", max_ticks=6)
        ax.set_yticks(y_ticks)

    plt.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "water_table.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")
