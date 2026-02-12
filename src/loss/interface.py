"""
Interface continuity loss (head and flux) for layered soils.
"""
import torch
import torch.autograd as autograd
import pandas as pd
from ..config import DTYPE, DEVICE
from ..model.soil import K_unsat
from ..model.soil_layers import select_soil_params


def interface_loss(model: torch.nn.Module, interfaces, t_samples: torch.Tensor,
                   soil_map: pd.DataFrame, epsilon: float = 1e-4,
                   weight_head: float = 1.0, weight_flux: float = 1.0) -> dict:
    """
    Enforce continuity of head and flux across layer interfaces.

    Supports:
    - Legacy: interfaces as 1D tensor of z positions with t_samples
    - New: interfaces as dict with 'points' (N,4) and 'normals' (N,3)
    """
    if interfaces is None:
        return {'head': torch.tensor(0.0, device=DEVICE, dtype=DTYPE),
                'flux': torch.tensor(0.0, device=DEVICE, dtype=DTYPE)}

    # New format: points + normals
    if isinstance(interfaces, dict) and 'points' in interfaces and 'normals' in interfaces:
        X = interfaces['points'].to(device=DEVICE, dtype=DTYPE)
        normals = interfaces['normals'].to(device=DEVICE, dtype=DTYPE)
        if X.numel() == 0:
            return {'head': torch.tensor(0.0, device=DEVICE, dtype=DTYPE),
                    'flux': torch.tensor(0.0, device=DEVICE, dtype=DTYPE)}

        # Normalize normals
        n_norm = torch.norm(normals, dim=1, keepdim=True).clamp(min=1e-9)
        normals = normals / n_norm

        X_plus = X.clone()
        X_minus = X.clone()
        X_plus[:, :3] = X_plus[:, :3] + epsilon * normals
        X_minus[:, :3] = X_minus[:, :3] - epsilon * normals

        X_plus.requires_grad_(True)
        X_minus.requires_grad_(True)

        psi_plus = model(X_plus)
        psi_minus = model(X_minus)

        loss_head = torch.mean((psi_plus - psi_minus) ** 2)

        params_plus = select_soil_params(X_plus, soil_map)
        params_minus = select_soil_params(X_minus, soil_map)
        Ks_plus = params_plus['Ks']
        Ks_minus = params_minus['Ks']
        a_plus, n_plus = params_plus['alpha'], params_plus['n']
        a_minus, n_minus = params_minus['alpha'], params_minus['n']

        z_plus = X_plus[:, 2:3]
        z_minus = X_minus[:, 2:3]
        h_plus = psi_plus + z_plus
        h_minus = psi_minus + z_minus

        grad_h_plus = autograd.grad(h_plus, X_plus, torch.ones_like(h_plus), create_graph=True)[0]
        grad_h_minus = autograd.grad(h_minus, X_minus, torch.ones_like(h_minus), create_graph=True)[0]

        phi_plus = psi_plus.clamp(min=-1e6, max=1e6)
        phi_minus = psi_minus.clamp(min=-1e6, max=1e6)
        K_eff_plus = torch.where(phi_plus < 0, K_unsat(phi_plus, Ks_plus, a_plus, n_plus), Ks_plus.unsqueeze(0))
        K_eff_minus = torch.where(phi_minus < 0, K_unsat(phi_minus, Ks_minus, a_minus, n_minus), Ks_minus.unsqueeze(0))

        # Flux continuity: compare normal flux
        n_vec = normals
        flux_plus = -K_eff_plus * (grad_h_plus[:, :3] * n_vec).sum(dim=1, keepdim=True)
        flux_minus = -K_eff_minus * (grad_h_minus[:, :3] * n_vec).sum(dim=1, keepdim=True)
        loss_flux = torch.mean((flux_plus - flux_minus) ** 2)

        return {'head': weight_head * loss_head, 'flux': weight_flux * loss_flux}

    # Legacy: interfaces as z positions + t_samples
    interfaces = interfaces.to(device=DEVICE, dtype=DTYPE)
    if interfaces.numel() == 0:
        return {'head': torch.tensor(0.0, device=DEVICE, dtype=DTYPE),
                'flux': torch.tensor(0.0, device=DEVICE, dtype=DTYPE)}

    T = t_samples.to(device=DEVICE, dtype=DTYPE) if t_samples is not None else torch.tensor([], device=DEVICE, dtype=DTYPE)
    if T.numel() == 0:
        T = torch.tensor([0.0], device=DEVICE, dtype=DTYPE)

    losses_head = []
    losses_flux = []
    for z_int in interfaces:
        n = len(T)
        z_plus = torch.full((n, 1), float(z_int) + epsilon, device=DEVICE, dtype=DTYPE)
        z_minus = torch.full((n, 1), float(z_int) - epsilon, device=DEVICE, dtype=DTYPE)
        x0 = torch.zeros((n, 1), device=DEVICE, dtype=DTYPE)
        y0 = torch.zeros((n, 1), device=DEVICE, dtype=DTYPE)
        X_plus = torch.cat([x0, y0, z_plus, T.unsqueeze(1)], dim=1)
        X_minus = torch.cat([x0, y0, z_minus, T.unsqueeze(1)], dim=1)

        X_plus.requires_grad_(True)
        X_minus.requires_grad_(True)

        psi_plus = model(X_plus)
        psi_minus = model(X_minus)

        loss_head = torch.mean((psi_plus - psi_minus) ** 2)

        params_plus = select_soil_params(X_plus, soil_map)
        params_minus = select_soil_params(X_minus, soil_map)
        Ks_plus = params_plus['Ks']
        Ks_minus = params_minus['Ks']
        a_plus, n_plus = params_plus['alpha'], params_plus['n']
        a_minus, n_minus = params_minus['alpha'], params_minus['n']

        z_plus = X_plus[:, 2:3]
        z_minus = X_minus[:, 2:3]
        h_plus = psi_plus + z_plus
        h_minus = psi_minus + z_minus

        grad_h_plus = autograd.grad(h_plus, X_plus, torch.ones_like(h_plus), create_graph=True)[0]
        grad_h_minus = autograd.grad(h_minus, X_minus, torch.ones_like(h_minus), create_graph=True)[0]

        phi_plus = psi_plus.clamp(min=-1e6, max=1e6)
        phi_minus = psi_minus.clamp(min=-1e6, max=1e6)
        K_eff_plus = torch.where(phi_plus < 0, K_unsat(phi_plus, Ks_plus, a_plus, n_plus), Ks_plus.unsqueeze(0))
        K_eff_minus = torch.where(phi_minus < 0, K_unsat(phi_minus, Ks_minus, a_minus, n_minus), Ks_minus.unsqueeze(0))

        flux_plus = -K_eff_plus * grad_h_plus[:, 2:3]
        flux_minus = -K_eff_minus * grad_h_minus[:, 2:3]
        loss_flux = torch.mean((flux_plus - flux_minus) ** 2)

        losses_head.append(loss_head)
        losses_flux.append(loss_flux)

    return {
        'head': weight_head * torch.stack(losses_head).mean(),
        'flux': weight_flux * torch.stack(losses_flux).mean(),
    }
