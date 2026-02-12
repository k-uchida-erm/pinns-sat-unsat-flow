"""
Prediction vs Observation scatter with metrics (1D style).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from src import DTYPE, DEVICE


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


def plot_pred_vs_obs(model_dir: Path, model, df_obs: pd.DataFrame):
    """Scatter plot of predicted vs observed hydraulic head h."""
    if df_obs is None or df_obs.empty:
        print("No observation data available")
        return

    X = torch.tensor(df_obs[["x", "y", "z", "t"]].values, dtype=DTYPE, device=DEVICE)
    with torch.no_grad():
        psi_pred = model(X).cpu().numpy().squeeze()

    h_pred = psi_pred + df_obs["z"].values
    h_obs = df_obs["h"].values

    rmse = np.sqrt(np.mean((h_pred - h_obs) ** 2))
    ss_res = np.sum((h_obs - h_pred) ** 2)
    ss_tot = np.sum((h_obs - np.mean(h_obs)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot != 0 else 0.0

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
    plt.xlabel("Observed h [m]")
    plt.ylabel("Predicted h [m]")
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out = model_dir / "plots" / "pred_vs_obs.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")
    print(f"RMSE: {rmse:.4f} m, R²: {r2:.4f}")
    return rmse, r2
