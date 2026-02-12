"""
Model factory for creating PINN models.

Supports:
- Building from state dict (for loading saved models)
- Building from ProblemConfig (for new training)
- Single PINN for homogeneous problems
- Layered PINN for heterogeneous problems (Bandai-style)
"""
import torch
import torch.nn as nn
from typing import TYPE_CHECKING
import os

from . import PINN

if TYPE_CHECKING:
    from ..config.problem_config import ProblemConfig


def build_model_from_state(state_dict, config):
    """Build single PINN from config and load state_dict."""
    model = PINN(config=config.model)
    model.load_state_dict(state_dict, strict=False)
    return model


def build_model_auto(model_dir: str, soil_map):
    """Load state_dict and config from result/<model_dir>."""
    from src import DEVICE
    from ..config.problem_config import ProblemConfig
    model_path = os.path.join("result", model_dir, "model.pt")
    config_path = os.path.join("result", model_dir, "config.yaml")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")
    config = ProblemConfig.from_yaml(config_path)
    state = torch.load(model_path, map_location=DEVICE)
    model = build_model_from_state(state, config)
    model = model.to(DEVICE)
    model.eval()
    return model


def create_model(config: "ProblemConfig") -> nn.Module:
    """Create single PINN from config."""
    from ..config import DEVICE
    
    model = PINN(config=config.model)
    print(f"Created single PINN with {sum(p.numel() for p in model.parameters())} parameters")

    # Set input scaler to balance coordinate magnitudes
    try:
        x_min, x_max = map(float, config.domain.x)
        y_min, y_max = map(float, config.domain.y)
        z_min, z_max = map(float, config.domain.z)
        t_min, t_max = map(float, config.domain.t)
        shift = torch.tensor(
            [(x_min + x_max) / 2.0, (y_min + y_max) / 2.0, (z_min + z_max) / 2.0, (t_min + t_max) / 2.0],
            dtype=torch.float32,
            device=DEVICE,
        )
        scale_vals = [
            (x_max - x_min) / 2.0,
            (y_max - y_min) / 2.0,
            (z_max - z_min) / 2.0,
            (t_max - t_min) / 2.0,
        ]
        scale = torch.tensor([s if s != 0.0 else 1.0 for s in scale_vals],
                             dtype=torch.float32, device=DEVICE)
        if hasattr(model, "set_input_scaler"):
            model.set_input_scaler(shift, scale)
            print(f"Input scaling enabled: shift={shift.tolist()}, scale={scale.tolist()}")
    except Exception as e:
        print(f"Input scaling skipped: {e}")
    
    return model.to(DEVICE)


def create_model_from_config_dict(config_dict: dict) -> nn.Module:
    """Create model from a configuration dictionary.
    
    Convenience function for programmatic use.
    
    Args:
        config_dict: Dictionary with model configuration
    
    Returns:
        PINN model
    """
    from ..config.problem_config import ProblemConfig
    config = ProblemConfig.from_dict(config_dict)
    return create_model(config)
