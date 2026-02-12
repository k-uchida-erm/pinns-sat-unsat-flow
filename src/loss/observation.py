"""Observation loss."""
import torch
import numpy as np
import pandas as pd
from ..config import DTYPE, DEVICE
from ..config.problem_config import ProblemConfig
from ..model.soil_layers import select_soil_params


def theta_from_psi(phi: torch.Tensor, soil_map: pd.DataFrame, coords: torch.Tensor = None) -> torch.Tensor:
    """Convert pressure head to volumetric water content (supports layered params)."""
    if coords is None:
        # Fallback to legacy behavior
        coords = torch.zeros((phi.shape[0], 4), device=DEVICE, dtype=DTYPE)
    params = select_soil_params(coords, soil_map)
    theta_r = params['theta_r']
    theta_s = params['theta_s']
    alpha = params['alpha']
    n = params['n']
    
    m = 1.0 - 1.0 / n
    mask_sat = (phi >= 0)
    phi_abs = torch.clamp(torch.abs(phi), min=1e-10, max=1e10)
    Se_unsat = (1.0 + (alpha * phi_abs) ** n) ** (-m)
    Se = torch.where(mask_sat, torch.ones_like(Se_unsat), Se_unsat)
    Se = torch.clamp(Se, min=1e-10, max=1.0)
    theta = theta_r + (theta_s - theta_r) * Se
    return theta


def theta_from_psi_numpy(psi: np.ndarray, theta_r: float, theta_s: float, 
                         alpha: float, n: float) -> np.ndarray:
    """Convert pressure head to water content (NumPy version)"""
    m = 1.0 - 1.0 / n
    mask_sat = (psi >= 0)
    phi_abs = np.clip(np.abs(psi), 1e-10, 1e10)
    Se_unsat = (1.0 + (alpha * phi_abs) ** n) ** (-m)
    Se = np.where(mask_sat, 1.0, Se_unsat)
    Se = np.clip(Se, 1e-10, 1.0)
    theta = theta_r + (theta_s - theta_r) * Se
    return theta


def obs_loss(model: torch.nn.Module, df: pd.DataFrame, huber_beta: float) -> torch.Tensor:
    """Compute observation loss with uniform weights."""
    X = torch.tensor(df[['x','y','z','t']].values, dtype=DTYPE, device=DEVICE)
    psi = model(X)
    if 'psi' in df.columns:
        psi_obs = torch.tensor(df['psi'].values, dtype=DTYPE, device=DEVICE).unsqueeze(1)
    else:
        h_obs = torch.tensor(df['h'].values, dtype=DTYPE, device=DEVICE).unsqueeze(1)
        psi_obs = h_obs - X[:, 2:3]

    diff = psi - psi_obs
    loss_elem = torch.nn.functional.smooth_l1_loss(
        diff, torch.zeros_like(diff), beta=float(huber_beta), reduction='none'
    )
    return torch.mean(loss_elem)


def obs_loss_cached(model: torch.nn.Module, data: dict, huber_beta: float) -> torch.Tensor:
    """Compute observation loss using cached tensors with uniform weights."""
    X = data.get("X")
    psi_obs = data.get("psi")
    h_obs = data.get("h")
    if X is None:
        return torch.tensor(0.0, device=DEVICE, dtype=DTYPE)

    psi = model(X)
    if psi_obs is None:
        if h_obs is None:
            return torch.tensor(0.0, device=DEVICE, dtype=DTYPE)
        psi_obs = h_obs - X[:, 2:3]

    diff = psi - psi_obs
    loss_elem = torch.nn.functional.smooth_l1_loss(
        diff, torch.zeros_like(diff), beta=float(huber_beta), reduction='none'
    )
    return torch.mean(loss_elem)


def combined_obs_loss(model: torch.nn.Module, df: pd.DataFrame, soil_map: pd.DataFrame,
                      config: ProblemConfig) -> torch.Tensor:
    """Select psi/theta/both based on config."""
    mode = config.observation.mode.lower()
    huber_beta = config.observation.huber_beta
    if mode == "psi":
        return obs_loss(model, df, huber_beta)
    if mode == "theta":
        return theta_obs_loss(model, df, soil_map)
    if mode == "both":
        wpsi = config.observation.weights.get("psi", 1.0)
        wtheta = config.observation.weights.get("theta", 1.0)
        return wpsi * obs_loss(model, df, huber_beta) + wtheta * theta_obs_loss(model, df, soil_map)
    raise ValueError(f"Unknown observation mode: {config.observation.mode}")


def combined_obs_loss_cached(model: torch.nn.Module, data: dict, soil_map: pd.DataFrame,
                             config: ProblemConfig) -> torch.Tensor:
    """Select psi/theta/both using cached tensors."""
    mode = config.observation.mode.lower()
    huber_beta = config.observation.huber_beta
    if mode == "psi":
        return obs_loss_cached(model, data, huber_beta)
    if mode == "theta":
        return theta_obs_loss_cached(model, data, soil_map)
    if mode == "both":
        wpsi = config.observation.weights.get("psi", 1.0)
        wtheta = config.observation.weights.get("theta", 1.0)
        return wpsi * obs_loss_cached(model, data, huber_beta) + wtheta * theta_obs_loss_cached(model, data, soil_map)
    raise ValueError(f"Unknown observation mode: {config.observation.mode}")


def theta_obs_loss(model: torch.nn.Module, df: pd.DataFrame,
                   soil_map: pd.DataFrame) -> torch.Tensor:
    """Compute water content observation loss."""
    X = torch.tensor(df[['x','y','z','t']].values, dtype=DTYPE, device=DEVICE)
    psi_pred = model(X)
    theta_pred = theta_from_psi(psi_pred, soil_map, coords=X)
    if 'psi' in df.columns:
        psi_obs = torch.tensor(df['psi'].values, dtype=DTYPE, device=DEVICE).unsqueeze(1)
    else:
        psi_obs = torch.tensor(df['h'].values - df['z'].values, dtype=DTYPE, device=DEVICE).unsqueeze(1)
    theta_obs = theta_from_psi(psi_obs, soil_map, coords=X)
    diff = theta_pred - theta_obs
    return torch.mean(diff**2)


def theta_obs_loss_cached(model: torch.nn.Module, data: dict,
                          soil_map: pd.DataFrame) -> torch.Tensor:
    """Compute water content observation loss using cached tensors."""
    X = data.get("X")
    psi_obs = data.get("psi")
    h_obs = data.get("h")
    if X is None:
        return torch.tensor(0.0, device=DEVICE, dtype=DTYPE)

    psi_pred = model(X)
    theta_pred = theta_from_psi(psi_pred, soil_map, coords=X)

    if psi_obs is None:
        if h_obs is None:
            return torch.tensor(0.0, device=DEVICE, dtype=DTYPE)
        psi_obs = h_obs - X[:, 2:3]

    theta_obs = theta_from_psi(psi_obs, soil_map, coords=X)
    diff = theta_pred - theta_obs
    return torch.mean(diff**2)
