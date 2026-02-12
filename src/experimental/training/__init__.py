"""Experimental training strategies (disabled by default).

This package intentionally isolates optional research ideas from the main
training loop to keep the default implementation simple and easy to audit.

None of the functions here are executed unless explicitly enabled via YAML:

  training:
    experimental:
      ...
"""

from __future__ import annotations

from .adaptive_weights import maybe_update_adaptive_weights
from .causal_weighting import apply_causal_weighting_to_pde_loss

__all__ = [
    "apply_causal_weighting_to_pde_loss",
    "maybe_update_adaptive_weights",
]

