"""
Prediction vs Observation scatter with metrics (2D style).
"""
from typing import Optional
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from src import DTYPE, DEVICE

# Water table detection threshold (hardcoded, previously in config)
WATER_TABLE_PSI_THRESHOLD = 0.1  # [m]


def compute_r2(h_true: np.ndarray, h_pred: np.ndarray) -> float:
    ss_res = np.sum((h_true - h_pred) ** 2)
    ss_tot = np.sum((h_true - np.mean(h_true)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot != 0 else 0.0


def _assign_layer_ids(df_obs: pd.DataFrame, layer_ranges):
    if not layer_ranges or len(layer_ranges) <= 1:
        return None

    coords = df_obs[["x", "y", "z"]].to_numpy(dtype=float)
    layer_ids = np.full(coords.shape[0], -1, dtype=int)
    assigned = np.zeros(coords.shape[0], dtype=bool)

    for i, bounds in enumerate(layer_ranges):
        mask = ~assigned
        x_min = bounds.get("x_min")
        x_max = bounds.get("x_max")
        y_min = bounds.get("y_min")
        y_max = bounds.get("y_max")
        z_min = bounds.get("z_min")
        z_max = bounds.get("z_max")

        if x_min is not None:
            mask &= coords[:, 0] >= float(x_min)
        if x_max is not None:
            mask &= coords[:, 0] <= float(x_max)
        if y_min is not None:
            mask &= coords[:, 1] >= float(y_min)
        if y_max is not None:
            mask &= coords[:, 1] <= float(y_max)
        if z_min is not None:
            mask &= coords[:, 2] >= float(z_min)
        if z_max is not None:
            mask &= coords[:, 2] <= float(z_max)

        if np.any(mask):
            layer_ids[mask] = i
            assigned[mask] = True

    layer_ids[~assigned] = 0
    return layer_ids


def plot_pred_vs_obs(model_dir: Path, model, df_obs: pd.DataFrame,
                     output_dir: Optional[Path] = None):
    """Scatter plot of predicted vs observed hydraulic head h."""
    if df_obs is None or df_obs.empty:
        print("No observation data available")
        return None, None

    X = torch.tensor(df_obs[["x", "y", "z", "t"]].values, dtype=DTYPE, device=DEVICE)
    with torch.no_grad():
        psi_pred = model(X).cpu().numpy().squeeze()

    h_pred = psi_pred + df_obs["z"].values
    h_obs = df_obs["h"].values
    psi_obs = h_obs - df_obs["z"].values

    rmse_all = np.sqrt(np.mean((h_pred - h_obs) ** 2))
    r2_all = compute_r2(h_obs, h_pred)

    water_table_mask = np.abs(psi_obs) < WATER_TABLE_PSI_THRESHOLD
    if np.any(water_table_mask):
        h_obs_wt = h_obs[water_table_mask]
        h_pred_wt = h_pred[water_table_mask]
        rmse_wt = np.sqrt(np.mean((h_pred_wt - h_obs_wt) ** 2))
        r2_wt = compute_r2(h_obs_wt, h_pred_wt)
        n_wt = np.sum(water_table_mask)
    else:
        rmse_wt = np.nan
        r2_wt = np.nan
        n_wt = 0

    plt.figure(figsize=(8, 8))
    lims = [min(h_obs.min(), h_pred.min()), max(h_obs.max(), h_pred.max())]
    plt.plot(lims, lims, "k--", alpha=0.5, linewidth=1, label="Perfect prediction")
    layer_ids = _assign_layer_ids(df_obs, getattr(model, "layer_ranges", None))
    if layer_ids is None:
        plt.scatter(h_obs, h_pred, s=30, alpha=0.6, edgecolors="black", linewidth=0.5)
    else:
        cmap = plt.get_cmap("tab10")
        for layer_id in sorted(set(layer_ids.tolist())):
            mask = layer_ids == layer_id
            if not np.any(mask):
                continue
            plt.scatter(
                h_obs[mask],
                h_pred[mask],
                s=30,
                alpha=0.7,
                edgecolors="black",
                linewidth=0.5,
                color=cmap(layer_id % 10),
                label=f"Layer {layer_id}",
            )
    plt.xlabel("Observed h [m]", fontsize=12)
    plt.ylabel("Predicted h [m]", fontsize=12)

    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if output_dir is None:
        output_dir = model_dir / "plots_2d"
    output_dir.mkdir(parents=True, exist_ok=True)

    out = output_dir / "pred_vs_obs.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Saved: {out}")
    print(f"Overall: RMSE = {rmse_all:.4f} m, R² = {r2_all:.4f}")
    if not np.isnan(r2_wt):
        print(f"Pressure head ≈ 0: RMSE = {rmse_wt:.4f} m, R² = {r2_wt:.4f} (n={n_wt})")

    return rmse_all, r2_all
