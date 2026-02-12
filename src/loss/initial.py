"""Initial condition loss."""
import torch


def ic_loss(model: torch.nn.Module, X_ic: torch.Tensor, psi0: torch.Tensor) -> torch.Tensor:
    """Compute initial condition loss."""
    # X_ic already has (x,y,z,t) format, just set t=0
    X_ic_t0 = X_ic.clone()
    X_ic_t0[:, 3] = 0.0
    psi_pred = model(X_ic_t0)
    
    # IC loss
    loss_ic = torch.mean((psi_pred - psi0)**2)
    
    return loss_ic
