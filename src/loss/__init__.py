"""
Loss Module

Provides loss functions for PINN training:
- PDE residual loss
- Boundary condition loss
- Initial condition loss
- Observation loss
"""
from .pde import residual, div_K_grad
from .boundary import bc_loss
from .initial import ic_loss
from .observation import obs_loss, theta_from_psi, theta_from_psi_numpy, theta_obs_loss, combined_obs_loss

__all__ = [
    "residual",
    "div_K_grad",
    "bc_loss",
    "ic_loss",
    "obs_loss",
    "theta_from_psi",
    "theta_from_psi_numpy",
    "theta_obs_loss",
    "combined_obs_loss",
]
