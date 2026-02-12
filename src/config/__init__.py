"""
Configuration module.

Minimal exports for runtime settings only.
All other configuration should come from ProblemConfig.from_yaml().
"""
# Device and runtime metadata (cannot be in YAML - hardware dependent)
from .device import DEVICE, DTYPE

# Problem-specific configuration class
from .problem_config import ProblemConfig

__all__ = [
    # Core exports
    "DEVICE", "DTYPE",
    "ProblemConfig",
    # Config
]
