"""PDE residual loss."""
import torch
import torch.autograd as autograd
import pandas as pd
from ..config import DTYPE, DEVICE
from ..model.soil import K_unsat, dtheta_dh
from ..model.soil_layers import select_soil_params


def _clamp(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(min=-1e6, max=1e6)


def div_K_grad(h: torch.Tensor, K: torch.Tensor, X: torch.Tensor,
               active_dims: list = None) -> torch.Tensor:
    """Compute divergence of K * grad(h) for active spatial dimensions."""
    grad_h = autograd.grad(h, X, torch.ones_like(h), create_graph=True)[0]
    if active_dims is None:
        active_dims = [0, 1, 2]
    total = torch.zeros_like(h)
    for i in active_dims:  # x, y, z subset
        grad_h_i = _clamp(grad_h[:, i:i+1])
        K_grad = _clamp(K * grad_h_i)
        g_i = autograd.grad(
            K_grad, X, torch.ones_like(K_grad),
            retain_graph=True, create_graph=True
        )[0][:, i:i+1]
        total = total + _clamp(g_i)
    return _clamp(total)


def residual(model: torch.nn.Module, X: torch.Tensor, soil_map: pd.DataFrame,
             active_dims: list = None) -> torch.Tensor:
    """Compute Richards equation residual."""
    params = select_soil_params(X, soil_map)
    a = params['alpha']
    n = params['n']
    tr = params['theta_r']
    ts = params['theta_s']
    Ks = params['Ks']
    Ss_tensor = params['Ss']
    
    X.requires_grad_(True)
    psi = model(X)
    
    if torch.isnan(psi).any():
        return torch.full((X.shape[0], 1), 1e6, device=DEVICE, dtype=DTYPE)
    
    z = X[:, 2:3]
    h = psi + z
    phi = _clamp(psi)  # phi = psi (pressure head)
    
    # Saturated vs unsaturated
    mask_unsat = (phi < 0).float()
    K_eff = torch.where(mask_unsat.bool(), K_unsat(phi, Ks, a, n), Ks.unsqueeze(0))
    S_eff_unsat = dtheta_dh(phi, a, n, tr, ts)
    S_eff_sat = Ss_tensor
    S_eff = torch.where(mask_unsat.bool(), S_eff_unsat, S_eff_sat)
    
    # Time derivative and Laplacian
    grad_h = autograd.grad(h, X, torch.ones_like(h), create_graph=True)[0]
    dh_dt = _clamp(grad_h[:, 3:4])
    lap = div_K_grad(h, K_eff, X, active_dims=active_dims)
    
    # Richards equation: S * dh/dt = div(K * grad(h))
    res = _clamp(S_eff * dh_dt - lap)
    
    # Check for NaN in residual
    if torch.isnan(res).any():
        return torch.full((X.shape[0], 1), 1e6, device=DEVICE, dtype=DTYPE)
    
    return res
