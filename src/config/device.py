"""
Device and dtype settings.

Defines the runtime device (CPU/GPU) and tensor dtype.
"""
import torch

# ===== Device Configuration =====
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # Runtime device
DTYPE = torch.float32  # Default floating-point precision
