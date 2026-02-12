"""
Physics-Informed Neural Networks (PINNs) for Richards Flow
"""
from .config import (
    DEVICE, DTYPE,
    ProblemConfig,
)
from .model import PINN, Se, theta, dtheta_dh, K_unsat
from .loss import residual, bc_loss, ic_loss
from .data import (
    load_all_data, load_dataset, preprocess_data,
    get_initial_conditions, get_boundary_conditions,
    get_residual_points, get_soil_parameters
)
from .training import train

__version__ = "3.0.0"
__all__ = [
    # Config
    "DEVICE", "DTYPE",
    "ProblemConfig",
    # Model
    "PINN",
    "Se", "theta", "dtheta_dh", "K_unsat",
    # Loss
    "residual", "bc_loss", "ic_loss",
    # Data
    "load_all_data", "load_dataset", "preprocess_data",
    "get_initial_conditions", "get_boundary_conditions",
    "get_residual_points", "get_soil_parameters",
    # Training
    "train",
]
