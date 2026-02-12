"""
Pressure head profiles over depth/time (xyzt-based, 1D only).
"""
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import seaborn as sns
import pandas as pd
from typing import Optional
from src import DTYPE, DEVICE
from src.config.problem_config import ProblemConfig
from src.model.soil import K_unsat
from src.model.soil_layers import select_soil_params

# Light styling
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


def _infer_layer_interfaces_z(config: ProblemConfig) -> list[float]:
    """Infer internal layer interfaces (z locations) from soil layer bounds.

    This is best-effort and intended for visualization only.
    """
    if config is None or not getattr(config.soil, "is_layered", False):
        return []

    z_min_domain, z_max_domain = float(config.domain.z[0]), float(config.domain.z[1])

    bounds: list[float] = []
    for layer in config.soil.layers:
        z_min = getattr(layer, "z_min", None)
        z_max = getattr(layer, "z_max", None)
        if z_min is not None:
            bounds.append(float(z_min))
        if z_max is not None:
            bounds.append(float(z_max))

    tol = 1e-12
    uniq: list[float] = []
    for b in bounds:
        if not any(abs(b - u) < tol for u in uniq):
            uniq.append(b)
    uniq = sorted(uniq)

    interfaces: list[float] = []
    for u in uniq:
        count = sum(abs(u - b) < tol for b in bounds)
        if count < 2:
            continue
        if (min(z_min_domain, z_max_domain) + tol) < u < (max(z_min_domain, z_max_domain) - tol):
            interfaces.append(u)

    return interfaces


def _plot_interface_zoom(
    model_dir: Path,
    model,
    df_line: pd.DataFrame,
    z_vals: np.ndarray,
    t_vals: np.ndarray,
    t_indices: list[int],
    x0: float,
    y0: float,
    config: ProblemConfig,
    interface_z: float,
    half_window: float = 0.02,
) -> None:
    """Plot a zoomed psi(z) profile around a layer interface."""
    if df_line is None or df_line.empty:
        return

    z0 = float(interface_z)
    z_lo, z_hi = z0 - half_window, z0 + half_window
    z_mask = (z_vals >= min(z_lo, z_hi)) & (z_vals <= max(z_lo, z_hi))
    z_zoom = z_vals[z_mask]
    if z_zoom.size < 2:
        return

    model.eval()
    z_tensor = torch.tensor(z_zoom, dtype=DTYPE, device=DEVICE).unsqueeze(1)
    x0_tensor = torch.full_like(z_tensor, float(x0))
    y0_tensor = torch.full_like(z_tensor, float(y0))

    fig, ax = plt.subplots(1, 1, figsize=(7, 5.5))
    colors = ["#E74C3C", "#3498DB", "#2ECC71", "#F39C12", "#9B59B6", "#1ABC9C"]

    z_positive = getattr(config.domain, "z_positive", None)
    if z_positive == "down":
        z_display = z_vals.min() - z_zoom
        interface_display = z_vals.min() - z0
        y_label = "Elevation [m]"
    elif z_positive == "up":
        z_display = z_zoom
        interface_display = z0
        y_label = "Elevation [m]"
    else:
        z_display = z_zoom
        interface_display = z0
        y_label = "Depth z [m]"

    ax.axhline(interface_display, color="#777777", lw=1.0, alpha=0.8)

    # True/predicted profiles (same color, different linestyle)
    for i, t_idx in enumerate(t_indices):
        t_val = float(t_vals[t_idx])

        df_t = df_line[np.isclose(df_line["t"], t_val)]
        if not df_t.empty:
            df_t = df_t.groupby("z", as_index=False)["psi"].mean().sort_values("z")
            df_t = df_t[(df_t["z"] >= min(z_lo, z_hi)) & (df_t["z"] <= max(z_lo, z_hi))]
            if not df_t.empty:
                if z_positive == "down":
                    z_true = z_vals.min() - df_t["z"].to_numpy()
                else:
                    z_true = df_t["z"].to_numpy()
                ax.plot(
                    df_t["psi"].to_numpy(),
                    z_true,
                    color=colors[i % len(colors)],
                    lw=1.4,
                    alpha=0.9,
                    linestyle="--",
                )

        t_tensor = torch.full_like(z_tensor, t_val)
        X = torch.cat([x0_tensor, y0_tensor, z_tensor, t_tensor], dim=1)
        with torch.no_grad():
            psi_pred = model(X).cpu().numpy().squeeze()
        ax.plot(
            psi_pred,
            z_display,
            color=colors[i % len(colors)],
            lw=1.6,
            alpha=0.95,
            label=f"t={t_val:.1f} h",
        )

    ax.set_xlabel("Pressure head ψ [m]")
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.2, linestyle="-", linewidth=0.6)

    style_handles = [
        Line2D([0], [0], color="black", lw=1.6, linestyle="-", label="Predicted"),
        Line2D([0], [0], color="black", lw=1.4, linestyle="--", label="True"),
    ]
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles=style_handles + handles,
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        framealpha=0.95,
        fontsize=9,
    )
    plt.tight_layout()

    out = model_dir / "plots" / f"psi_interface_zoom_z{z0:+.2f}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def _plot_interface_flux_continuity(
    model_dir: Path,
    model,
    soil_map: pd.DataFrame,
    config: ProblemConfig,
    interface_z: float,
    t_vals: np.ndarray,
    x0: float,
    y0: float,
    epsilon: float = 1e-3,
    n_avg: int = 5,
) -> None:
    """Plot predicted flux continuity across a layer interface over time.

    We evaluate the vertical (z) Darcy flux just above and below the interface:
        q_plus  = -K(psi_plus)  * (∂h/∂z)_plus
        q_minus = -K(psi_minus) * (∂h/∂z)_minus
    where h = psi + z.

    The continuity condition at the interface is q_plus ≈ q_minus.
    """
    if soil_map is None or len(soil_map) == 0:
        return
    if config is None or not getattr(config.soil, "is_layered", False):
        return
    if t_vals is None or len(t_vals) == 0:
        return

    z0 = float(interface_z)
    t_np = np.asarray(t_vals, dtype=float)

    # If many time steps exist, downsample to keep plot readable.
    max_times = 60
    if t_np.size > max_times:
        idx = np.linspace(0, t_np.size - 1, max_times).round().astype(int)
        t_np = t_np[idx]

    eps = float(epsilon)
    n_avg = int(n_avg)
    if n_avg < 1:
        n_avg = 1

    # Evaluate on multiple points on each side and average (reduces noise near switches, e.g., t=8).
    # Use slightly different offsets around +/- eps while staying on each side of the interface.
    if n_avg == 1:
        z_plus_samples = np.array([z0 + eps], dtype=float)
        z_minus_samples = np.array([z0 - eps], dtype=float)
    else:
        # Offsets in [0.8, 1.2] * eps (keeps points close to the interface but avoids a single-point estimate).
        scalars = np.linspace(0.8, 1.2, n_avg, dtype=float)
        z_plus_samples = z0 + eps * scalars
        z_minus_samples = z0 - eps * scalars

    model.eval()
    q_plus_list: list[float] = []
    q_minus_list: list[float] = []
    dpsi_list: list[float] = []

    for t in t_np:
        q_p_vals: list[float] = []
        q_m_vals: list[float] = []
        dpsi_vals: list[float] = []

        for zp, zm in zip(z_plus_samples, z_minus_samples):
            Xp = torch.tensor([[x0, y0, float(zp), t]], dtype=DTYPE, device=DEVICE, requires_grad=True)
            Xm = torch.tensor([[x0, y0, float(zm), t]], dtype=DTYPE, device=DEVICE, requires_grad=True)

            psi_p = model(Xp)
            psi_m = model(Xm)

            h_p = psi_p + Xp[:, 2:3]
            h_m = psi_m + Xm[:, 2:3]

            grad_h_p = torch.autograd.grad(h_p, Xp, torch.ones_like(h_p), create_graph=False)[0]
            grad_h_m = torch.autograd.grad(h_m, Xm, torch.ones_like(h_m), create_graph=False)[0]

            params_p = select_soil_params(Xp.detach(), soil_map)
            params_m = select_soil_params(Xm.detach(), soil_map)
            Ks_p = params_p["Ks"]
            Ks_m = params_m["Ks"]
            a_p, n_p = params_p["alpha"], params_p["n"]
            a_m, n_m = params_m["alpha"], params_m["n"]

            phi_p = psi_p.clamp(min=-1e6, max=1e6)
            phi_m = psi_m.clamp(min=-1e6, max=1e6)
            K_eff_p = torch.where(phi_p < 0, K_unsat(phi_p, Ks_p, a_p, n_p), Ks_p.unsqueeze(0))
            K_eff_m = torch.where(phi_m < 0, K_unsat(phi_m, Ks_m, a_m, n_m), Ks_m.unsqueeze(0))

            q_p = (-K_eff_p * grad_h_p[:, 2:3]).detach().cpu().numpy().item()
            q_m = (-K_eff_m * grad_h_m[:, 2:3]).detach().cpu().numpy().item()

            q_p_vals.append(float(q_p))
            q_m_vals.append(float(q_m))
            dpsi_vals.append(float((psi_p - psi_m).detach().cpu().numpy().item()))

        q_plus_list.append(float(np.mean(q_p_vals)))
        q_minus_list.append(float(np.mean(q_m_vals)))
        dpsi_list.append(float(np.mean(np.abs(dpsi_vals))))

    q_plus = np.asarray(q_plus_list, dtype=float)
    q_minus = np.asarray(q_minus_list, dtype=float)
    dq = q_plus - q_minus
    dpsi = np.asarray(dpsi_list, dtype=float)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True)

    ax1.plot(t_np, q_plus, color="#3498DB", lw=1.6, label=f"q+ (upper side, mean of {n_avg})")
    ax1.plot(t_np, q_minus, color="#E67E22", lw=1.6, label=f"q− (lower side, mean of {n_avg})")
    ax1.set_ylabel("Normal flux q_n [L/T]")
    ax1.grid(True, alpha=0.2, linestyle="-", linewidth=0.6)
    ax1.legend(loc="best", framealpha=0.95, fontsize=9)

    ax2.plot(t_np, dq, color="#2ECC71", lw=1.6, label="Δq = q+ − q−")
    ax2.axhline(0.0, color="#777777", lw=1.0, alpha=0.8)
    ax2.set_xlabel("Time t [h]")
    ax2.set_ylabel("Flux mismatch Δq [L/T]")
    ax2.grid(True, alpha=0.2, linestyle="-", linewidth=0.6)

    mean_abs_dq = float(np.mean(np.abs(dq))) if dq.size else float("nan")
    mean_abs_dpsi = float(np.mean(np.abs(dpsi))) if dpsi.size else float("nan")
    print(
        f"[interface_flux] z={z0:+.2f}: mean|Δq|={mean_abs_dq:.6e}, mean|Δψ|={mean_abs_dpsi:.6e} "
        f"(epsilon={eps:.1e}, n_avg={n_avg})"
    )

    plt.tight_layout()
    out = model_dir / "plots" / f"interface_flux_z{z0:+.2f}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def plot_psi_profiles(
    model_dir: Path,
    model,
    df_all: pd.DataFrame,
    config: Optional[ProblemConfig] = None,
    soil_map: Optional[pd.DataFrame] = None,
):
    """Plot psi(z) profiles at selected times from xyzt DataFrame."""
    if df_all is None or df_all.empty:
        print("psi_profiles skipped: no data available")
        return
    if config is not None and config.dimensions != 1:
        print("psi_profiles skipped: only supported for 1D problems")
        return

    df = df_all.copy()
    if "psi" not in df.columns:
        if "h" not in df.columns or "z" not in df.columns:
            print("psi_profiles skipped: missing psi/h columns")
            return
        df["psi"] = df["h"] - df["z"]

    x_vals = np.sort(df["x"].unique())
    y_vals = np.sort(df["y"].unique())
    z_vals = np.sort(df["z"].unique())
    t_vals = np.sort(df["t"].unique())

    if len(z_vals) == 0 or len(t_vals) == 0:
        print("psi_profiles skipped: empty z/t coordinates")
        return

    x0 = float(x_vals[0]) if len(x_vals) > 0 else 0.0
    y0 = float(y_vals[0]) if len(y_vals) > 0 else 0.0

    tol = 1e-8
    df_line = df[(df["x"] - x0).abs() < tol]
    df_line = df_line[(df_line["y"] - y0).abs() < tol]
    if df_line.empty:
        # Fallback: use closest x/y available
        idx = ((df["x"] - x0) ** 2 + (df["y"] - y0) ** 2).idxmin()
        x0 = float(df.loc[idx, "x"])
        y0 = float(df.loc[idx, "y"])
        df_line = df[(df["x"] - x0).abs() < tol]
        df_line = df_line[(df_line["y"] - y0).abs() < tol]

    target_times = [0, 1, 2, 4, 8, t_vals.max()]

    def nearest_idx(arr, v):
        return int(np.abs(arr - v).argmin())

    t_indices = [nearest_idx(t_vals, v) for v in target_times]
    t_indices = list(dict.fromkeys(t_indices))  # dedupe, preserve order

    model.eval()
    z_tensor = torch.tensor(z_vals, dtype=DTYPE, device=DEVICE).unsqueeze(1)
    x0_tensor = torch.full_like(z_tensor, float(x0))
    y0_tensor = torch.full_like(z_tensor, float(y0))

    fig, ax = plt.subplots(1, 1, figsize=(7, 5.5))
    pred_colors = ["#E74C3C", "#3498DB", "#2ECC71", "#F39C12", "#9B59B6", "#1ABC9C"]
    true_colors = ["#C0392B", "#2980B9", "#27AE60", "#D35400", "#8E44AD", "#16A085"]

    z_positive = getattr(config.domain, "z_positive", None) if config is not None else None
    if z_positive == "down":
        z_display = z_vals.min() - z_vals
        y_label = "Elevation [m]"
    elif z_positive == "up":
        z_display = z_vals
        y_label = "Elevation [m]"
    else:
        z_display = z_vals
        y_label = "Depth z [m]"

    # True psi profiles
    for i, t_idx in enumerate(t_indices):
        t_val = float(t_vals[t_idx])
        df_t = df_line[np.isclose(df_line["t"], t_val)]
        if df_t.empty:
            continue
        df_t = df_t.groupby("z", as_index=False)["psi"].mean().sort_values("z")
        if z_positive == "down":
            z_true = z_vals.min() - df_t["z"].to_numpy()
        else:
            z_true = df_t["z"].to_numpy()
        ax.plot(
            df_t["psi"].to_numpy(),
            z_true,
            color=true_colors[i % len(true_colors)],
            lw=1.4,
            alpha=0.8,
            linestyle="--",
            label="True" if i == 0 else "",
        )

    # Predicted psi profiles
    for i, (t_idx, t_val) in enumerate(zip(t_indices, target_times)):
        t_tensor = torch.full_like(z_tensor, float(t_vals[t_idx]))
        X = torch.cat([x0_tensor, y0_tensor, z_tensor, t_tensor], dim=1)
        with torch.no_grad():
            psi_pred = model(X).cpu().numpy().squeeze()

        ax.plot(
            psi_pred,
            z_display,
            color=pred_colors[i % len(pred_colors)],
            lw=1.6,
            alpha=0.9,
            label=f"t={t_val:.1f} h",
        )
        if i == 0:
            try:
                true_slice = df_line[np.isclose(df_line["t"], float(t_vals[t_idx]))]
                if not true_slice.empty:
                    psi_true = true_slice.groupby("z", as_index=False)["psi"].mean()["psi"].to_numpy()
                    print(f"[psi_profiles] psi_true range [m]: {psi_true.min():.6f} .. {psi_true.max():.6f}")
                print(f"[psi_profiles] psi_pred range [m]: {psi_pred.min():.6f} .. {psi_pred.max():.6f}")
            except Exception as e:
                print(f"[psi_profiles] range log skipped: {e}")

    ax.set_xlabel("Pressure head ψ [m]")
    ax.set_ylabel(y_label)
    ax.grid(True, alpha=0.2, linestyle="-", linewidth=0.6)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", framealpha=0.95, fontsize=9)
    plt.tight_layout()

    out = model_dir / "plots" / "psi_profiles.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")

    # Optional: zoom around soil layer interfaces (layered 1D only)
    if config is not None and getattr(config.soil, "is_layered", False):
        for interface_z in _infer_layer_interfaces_z(config):
            _plot_interface_zoom(
                model_dir=model_dir,
                model=model,
                df_line=df_line,
                z_vals=z_vals,
                t_vals=t_vals,
                t_indices=t_indices,
                x0=x0,
                y0=y0,
                config=config,
                interface_z=interface_z,
                half_window=0.02,
            )
            if soil_map is not None:
                _plot_interface_flux_continuity(
                    model_dir=model_dir,
                    model=model,
                    soil_map=soil_map,
                    config=config,
                    interface_z=interface_z,
                    t_vals=t_vals,
                    x0=x0,
                    y0=y0,
                )
