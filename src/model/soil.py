"""Van Genuchten-Mualem soil hydraulic functions."""
import torch


def Se(phi, a, n):
    """Effective saturation."""
    m = 1.0 - 1.0/n
    mask_sat = (phi >= 0)
    # Clamp phi_abs to prevent overflow with large n
    phi_abs = torch.clamp(phi.abs(), min=1e-12, max=100.0)
    # Use log-space computation for numerical stability when n is large
    log_term = n * (torch.log(a) + torch.log(phi_abs))
    log_term = torch.clamp(log_term, min=-50.0, max=50.0)
    term = torch.exp(log_term)
    # Clamp term to prevent overflow
    term = torch.clamp(term, min=1e-20, max=1e20)
    Se_unsat = (1 + term) ** (-m)
    result = torch.where(mask_sat, torch.ones_like(phi), Se_unsat).clamp(min=1e-12, max=1.0)
    # Check for NaN
    if torch.isnan(result).any():
        # Replace NaN with 1.0 (saturated)
        result = torch.where(torch.isnan(result), torch.ones_like(result), result)
    return result


def theta(phi, a, n, tr, ts):
    """Volumetric water content."""
    return tr + (ts - tr) * Se(phi, a, n)


def dtheta_dh(phi, a, n, tr, ts):
    """Derivative of water content with respect to head."""
    m = 1.0 - 1.0/n
    mask_sat = (phi >= 0)
    phi_abs = torch.clamp(phi.abs(), min=1e-12, max=100.0)
    Se_val = Se(phi, a, n)
    
    # Use log-space computation for numerical stability
    log_term1 = (n - 1) * (torch.log(a) + torch.log(phi_abs))
    log_term1 = torch.clamp(log_term1, min=-50.0, max=50.0)
    term1 = torch.exp(log_term1)
    term1 = torch.clamp(term1, min=1e-20, max=1e20)
    
    # For Se_val ** (1/m), use log-space when Se_val is very small
    inv_m = 1.0 / m
    # Clamp Se_val to prevent underflow
    Se_val_safe = torch.clamp(Se_val, min=1e-12, max=1.0)
    log_term2 = inv_m * torch.log(Se_val_safe)
    log_term2 = torch.clamp(log_term2, min=-50.0, max=50.0)
    term2 = torch.exp(log_term2)
    
    dSe = -m * term1 * a * n * term2
    dSe *= torch.sign(phi) * -1.0
    result = torch.where(mask_sat, torch.zeros_like(phi), (ts - tr) * dSe).clamp(min=-1e10, max=1e10)
    # Check for NaN
    if torch.isnan(result).any():
        # Replace NaN with 0.0
        result = torch.where(torch.isnan(result), torch.zeros_like(result), result)
    return result


def K_unsat(phi, Ks, a, n):
    """Unsaturated hydraulic conductivity."""
    m = 1.0 - 1.0/n
    Se_val = Se(phi, a, n)
    mask_sat = (phi >= 0)
    
    # Clamp Se_val to prevent numerical issues
    Se_val_safe = torch.clamp(Se_val, min=1e-12, max=1.0)
    inv_m = 1.0 / m
    
    # For very small Se_val, use asymptotic approximation
    # When Se_val is very small, (1 - Se_val^(1/m))^m ≈ 1 - m*Se_val^(1/m)
    # This avoids numerical issues with (1 - tiny_value)^m
    Se_power = Se_val_safe ** inv_m
    Se_power = torch.clamp(Se_power, min=1e-20, max=1.0)
    
    # Use more stable computation: (1 - (1 - Se^(1/m))^m)^2
    # For small Se, use Taylor expansion: 1 - (1 - Se^(1/m))^m ≈ m * Se^(1/m)
    one_minus_Se_power = 1.0 - Se_power
    one_minus_Se_power = torch.clamp(one_minus_Se_power, min=1e-20, max=1.0)
    
    # Compute (1 - Se^(1/m))^m using log-space for stability
    log_term = m * torch.log(one_minus_Se_power)
    log_term = torch.clamp(log_term, min=-50.0, max=50.0)
    inner_term = torch.exp(log_term)
    
    # Final term: (1 - inner_term)^2
    outer_term = 1.0 - inner_term
    outer_term = torch.clamp(outer_term, min=1e-20, max=1.0)
    term = outer_term ** 2
    
    # For very small Se_val, use simplified formula to avoid numerical issues
    mask_very_small = Se_val_safe < 1e-6
    term_small = (m * Se_power) ** 2
    term = torch.where(mask_very_small, term_small, term)
    
    K_unsat = Ks * Se_val_safe.sqrt() * term
    result = torch.where(mask_sat, Ks, K_unsat).clamp(min=1e-30, max=1e30)
    
    # Check for NaN
    if torch.isnan(result).any():
        # Replace NaN with Ks (saturated conductivity)
        result = torch.where(torch.isnan(result), Ks.unsqueeze(0), result)
    return result
