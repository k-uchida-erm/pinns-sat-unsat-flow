"""Boundary condition loss."""
import torch
import torch.autograd as autograd
import pandas as pd
from ..config import DTYPE, DEVICE
from ..model.soil import K_unsat
from ..model.soil_layers import select_soil_params


def bc_loss(model: torch.nn.Module, df: pd.DataFrame, soil_map: pd.DataFrame) -> torch.Tensor:
    """Compute boundary condition loss."""
    X = torch.tensor(df[['x','y','z','t']].values, dtype=DTYPE, device=DEVICE)
    val = torch.tensor(df['value'].values, dtype=DTYPE, device=DEVICE).unsqueeze(1)
    bc_type = df['type'].values
    value_type = df['value_type'].values if 'value_type' in df.columns else None
    X.requires_grad_(True)
    
    psi = model(X)
    h_pred = psi + X[:, 2:3]
    
    loss = torch.tensor(0., device=DEVICE)
    
    dir_mask = torch.tensor(bc_type == 'Dirichlet', device=DEVICE).float().unsqueeze(1)  # (N,1)
    if torch.any(dir_mask):
        from .observation import theta_from_psi
        theta_pred = theta_from_psi(psi, soil_map, coords=X)

        if value_type is not None:
            type_theta = torch.tensor(value_type == 'theta', device=DEVICE).float().unsqueeze(1)
        else:
            type_theta = torch.zeros_like(dir_mask)

        # Theta targets
        dir_mask_theta = dir_mask * type_theta
        if torch.any(dir_mask_theta):
            diff_theta = theta_pred - val
            loss += torch.sum(diff_theta.pow(2) * dir_mask_theta) / (torch.sum(dir_mask_theta) + 1e-12)

        # Psi targets (enforce psi directly)
        dir_mask_psi = dir_mask * (1.0 - type_theta)
        if torch.any(dir_mask_psi):
            diff_psi = psi - val
            loss += torch.sum(diff_psi.pow(2) * dir_mask_psi) / (torch.sum(dir_mask_psi) + 1e-12)
    
    neu_mask = torch.tensor(bc_type == 'Neumann', device=DEVICE).float().unsqueeze(1)  # (N,1)
    if torch.any(neu_mask):
        nx = torch.tensor(df['nx'].values, dtype=DTYPE, device=DEVICE).unsqueeze(1)
        ny = torch.tensor(df['ny'].values, dtype=DTYPE, device=DEVICE).unsqueeze(1)
        nz = torch.tensor(df['nz'].values, dtype=DTYPE, device=DEVICE).unsqueeze(1)

        grad_h = autograd.grad(h_pred, X, torch.ones_like(h_pred), create_graph=True)[0]
        grad_h_x = grad_h[:, 0:1]
        grad_h_y = grad_h[:, 1:2]
        grad_h_z = grad_h[:, 2:3]
        
        grad_h_n = grad_h_x * nx + grad_h_y * ny + grad_h_z * nz
        
        params = select_soil_params(X, soil_map)
        Ks = params['Ks']
        alpha = params['alpha']
        n = params['n']
        
        phi = psi  # psi is already pressure head
        K_eff = torch.where(phi < 0, K_unsat(phi, Ks, alpha, n), Ks.unsqueeze(0))
        
        flux_pred = -K_eff * grad_h_n
        diff_neu = flux_pred - val
        loss += torch.sum(diff_neu.pow(2) * neu_mask) / (torch.sum(neu_mask) + 1e-12)
    
    return loss


def bc_loss_cached(model: torch.nn.Module, data: dict, soil_map: pd.DataFrame) -> torch.Tensor:
    """Compute boundary condition loss using cached tensors."""
    X = data.get("X")
    val = data.get("val")
    bc_type = data.get("bc_type")
    value_type = data.get("value_type")
    nx = data.get("nx")
    ny = data.get("ny")
    nz = data.get("nz")

    if X is None or val is None or bc_type is None:
        return torch.tensor(0.0, device=DEVICE, dtype=DTYPE)

    X = X.clone().detach().requires_grad_(True)
    psi = model(X)
    h_pred = psi + X[:, 2:3]

    loss = torch.tensor(0.0, device=DEVICE, dtype=DTYPE)

    dir_mask = torch.tensor(bc_type == 'Dirichlet', device=DEVICE).float().unsqueeze(1)
    if torch.any(dir_mask):
        from .observation import theta_from_psi
        theta_pred = theta_from_psi(psi, soil_map, coords=X)

        if value_type is not None:
            type_theta = torch.tensor(value_type == 'theta', device=DEVICE).float().unsqueeze(1)
        else:
            type_theta = torch.zeros_like(dir_mask)

        dir_mask_theta = dir_mask * type_theta
        if torch.any(dir_mask_theta):
            diff_theta = theta_pred - val
            loss += torch.sum(diff_theta.pow(2) * dir_mask_theta) / (torch.sum(dir_mask_theta) + 1e-12)

        dir_mask_psi = dir_mask * (1.0 - type_theta)
        if torch.any(dir_mask_psi):
            diff_psi = psi - val
            loss += torch.sum(diff_psi.pow(2) * dir_mask_psi) / (torch.sum(dir_mask_psi) + 1e-12)

    neu_mask = torch.tensor(bc_type == 'Neumann', device=DEVICE).float().unsqueeze(1)
    if torch.any(neu_mask):
        if nx is None or ny is None or nz is None:
            return loss

        grad_h = autograd.grad(h_pred, X, torch.ones_like(h_pred), create_graph=True)[0]
        grad_h_x = grad_h[:, 0:1]
        grad_h_y = grad_h[:, 1:2]
        grad_h_z = grad_h[:, 2:3]

        grad_h_n = grad_h_x * nx + grad_h_y * ny + grad_h_z * nz

        params = select_soil_params(X, soil_map)
        Ks = params['Ks']
        alpha = params['alpha']
        n = params['n']

        phi = psi
        K_eff = torch.where(phi < 0, K_unsat(phi, Ks, alpha, n), Ks.unsqueeze(0))

        flux_pred = -K_eff * grad_h_n
        diff_neu = flux_pred - val
        loss += torch.sum(diff_neu.pow(2) * neu_mask) / (torch.sum(neu_mask) + 1e-12)

    return loss
