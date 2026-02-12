"""
Reproducibility settings.

Defines random seed and deterministic behavior flags for experiments.
"""
# ===== Reproducibility Settings =====
CONFIG_VERSION = "2d-infiltration-20251108"  # Config version identifier
SEED = 42  # Global random seed
DETERMINISTIC = True  # Enable deterministic behavior when possible


def set_reproducibility(seed: int = SEED, deterministic: bool = DETERMINISTIC) -> None:
    """Set random seeds and deterministic flags for reproducible training."""
    import random
    import numpy as np
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass
