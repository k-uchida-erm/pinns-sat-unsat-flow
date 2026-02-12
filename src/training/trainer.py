"""Training loop (JAX-PI style).

Based on Wang et al. (2023) "An Expert's Guide to Training PINNs".
Implements:
- Adam with exponential learning rate decay
"""
import os
import json
import random
import torch
import torch.optim as optim
from tqdm import tqdm
import pandas as pd
import numpy as np
from datetime import datetime
import pytz
import time
from typing import Optional, Dict
from ..config import DEVICE, DTYPE
from ..config.problem_config import ProblemConfig
from ..loss.pde import residual
from ..loss.boundary import bc_loss, bc_loss_cached
from ..loss.initial import ic_loss
from ..loss.observation import combined_obs_loss, combined_obs_loss_cached
from ..loss.interface import interface_loss
from .utils import ensure_dir
from ..experimental.training import (
    apply_causal_weighting_to_pde_loss,
    maybe_update_adaptive_weights,
)
from ..experimental.optim import make_scheduler

# Config version tag for meta.json
_CONFIG_VERSION = "5.0"


def _build_df_cache(df: Optional[pd.DataFrame]) -> Optional[dict]:
    if df is None or len(df) == 0:
        return None
    X = torch.tensor(df[['x', 'y', 'z', 't']].values, dtype=DTYPE, device=DEVICE)
    cache = {"X": X}
    if 'psi' in df.columns:
        cache["psi"] = torch.tensor(df['psi'].values, dtype=DTYPE, device=DEVICE).unsqueeze(1)
    if 'h' in df.columns:
        cache["h"] = torch.tensor(df['h'].values, dtype=DTYPE, device=DEVICE).unsqueeze(1)
    return cache


def _build_bc_cache(df: Optional[pd.DataFrame]) -> Optional[dict]:
    if df is None or len(df) == 0:
        return None
    cache = {
        "X": torch.tensor(df[['x', 'y', 'z', 't']].values, dtype=DTYPE, device=DEVICE),
        "val": torch.tensor(df['value'].values, dtype=DTYPE, device=DEVICE).unsqueeze(1),
        "bc_type": df['type'].values,
        "value_type": df['value_type'].values if 'value_type' in df.columns else None,
    }
    if 'nx' in df.columns:
        cache["nx"] = torch.tensor(df['nx'].values, dtype=DTYPE, device=DEVICE).unsqueeze(1)
        cache["ny"] = torch.tensor(df['ny'].values, dtype=DTYPE, device=DEVICE).unsqueeze(1)
        cache["nz"] = torch.tensor(df['nz'].values, dtype=DTYPE, device=DEVICE).unsqueeze(1)
    else:
        cache["nx"] = cache["ny"] = cache["nz"] = None
    return cache


def _sample_cache(cache: Optional[dict], n_batch: int) -> Optional[dict]:
    if cache is None:
        return None
    X = cache.get("X")
    if X is None:
        return cache
    n_total = X.shape[0]
    if n_total <= n_batch:
        return cache
    idx_np = np.random.choice(n_total, size=n_batch, replace=False)
    idx = torch.tensor(idx_np, device=DEVICE, dtype=torch.long)

    batch = {}
    for key, val in cache.items():
        if isinstance(val, torch.Tensor):
            batch[key] = val.index_select(0, idx)
        elif val is None:
            batch[key] = None
        else:
            batch[key] = val[idx_np]
    return batch

def compute_total_loss(model: torch.nn.Module, X: torch.Tensor, df_bc: pd.DataFrame,
                       X_ic: torch.Tensor, psi0: torch.Tensor, df_train: pd.DataFrame,
                       soil_map: pd.DataFrame, weights: Dict[str, float],
                       interfaces: torch.Tensor = None, t_iface: torch.Tensor = None,
                       return_components: bool = False,
                       bc_cache: Optional[dict] = None,
                       train_cache: Optional[dict] = None,
                       active_dims: Optional[list] = None,
                       config: Optional[ProblemConfig] = None):
    """Compute weighted total loss with all components."""

    # PDE residual loss
    res = residual(model, X, soil_map, active_dims=active_dims)
    res2 = res ** 2
    causal_cfg = {}
    if config is not None:
        causal_cfg = (getattr(config.training, "experimental", {}) or {}).get("causality", {}) or {}
    loss_pde = apply_causal_weighting_to_pde_loss(X=X, res2=res2, cfg=causal_cfg)
    
    # Boundary condition loss
    if bc_cache is not None:
        loss_bc = bc_loss_cached(model, bc_cache, soil_map)
    else:
        loss_bc = bc_loss(model, df_bc, soil_map)

    
    # Initial condition loss
    loss_ic = ic_loss(model, X_ic, psi0)
    
    # Observation loss
    if config is None:
        raise ValueError("config is required for observation loss settings")
    if train_cache is not None:
        loss_obs = combined_obs_loss_cached(model, train_cache, soil_map, config)
    else:
        loss_obs = combined_obs_loss(model, df_train, soil_map, config)

    # Interface loss (for layered models)
    loss_interface_head = torch.tensor(0.0, device=DEVICE, dtype=DTYPE)
    loss_interface_flux = torch.tensor(0.0, device=DEVICE, dtype=DTYPE)
    has_iface = False
    if interfaces is not None:
        if isinstance(interfaces, dict):
            pts = interfaces.get('points')
            has_iface = pts is not None and hasattr(pts, 'numel') and pts.numel() > 0
        else:
            has_iface = interfaces.numel() > 0
    if has_iface:
        iface_losses = interface_loss(model, interfaces, t_iface, soil_map)
        loss_interface_head = iface_losses.get('head', torch.tensor(0.0, device=DEVICE))
        loss_interface_flux = iface_losses.get('flux', torch.tensor(0.0, device=DEVICE))

    
    # Check for NaN/Inf
    def safe(x):
        if torch.isnan(x) or torch.isinf(x):
            return torch.tensor(0.0, device=DEVICE, dtype=DTYPE)
        return x
    
    loss_pde = safe(loss_pde)
    loss_bc = safe(loss_bc)
    loss_ic = safe(loss_ic)
    loss_obs = safe(loss_obs)
    
    # Compute weighted total
    total = (weights.get('pde', 1.0) * loss_pde +
             weights.get('bc', 1.0) * loss_bc +
             weights.get('ic', 1.0) * loss_ic +
             weights.get('obs', 1.0) * loss_obs +
             weights.get('interface_head', 1.0) * loss_interface_head +
             weights.get('interface_flux', 1.0) * loss_interface_flux +
             0.0)
    
    if return_components:
        return total, {
            'loss_pde': loss_pde,
            'loss_bc': loss_bc,
            'loss_ic': loss_ic,
            'loss_train': loss_obs,
            'loss_interface_head': loss_interface_head,
            'loss_interface_flux': loss_interface_flux,
        }
    return total


def train(model: torch.nn.Module, soil_map: pd.DataFrame, df_bc: pd.DataFrame,
          X_ic: torch.Tensor, psi0: torch.Tensor, df_train: pd.DataFrame,
          df_val: pd.DataFrame, X_res: torch.Tensor, interfaces: torch.Tensor,
          t_iface: torch.Tensor,
          epochs: int = None,
          detector=None,
          config: ProblemConfig = None) -> torch.nn.Module:
    """Train PINN model using JAX-PI style training strategy.
    
    All training parameters are read from config (ProblemConfig).
    Features:
    - Adam with exponential learning rate decay
    """
    if config is None:
        raise ValueError("config (ProblemConfig) is required. Load from YAML using ProblemConfig.from_yaml().")
    
    # Extract all settings from config
    seed = config.reproducibility.seed
    deterministic = config.reproducibility.deterministic
    epochs = epochs or config.training.epochs
    batch_size = config.training.batch_size
    lr_init = config.training.learning_rate
    max_grad_norm = config.training.max_grad_norm
    
    # Optimizer settings
    opt_beta1 = config.optimizer.beta1
    opt_beta2 = config.optimizer.beta2
    opt_eps = config.optimizer.eps
    opt_weight_decay = config.optimizer.weight_decay
    scheduler_type = config.optimizer.scheduler_type
    scheduler_gamma = config.optimizer.scheduler_gamma
    scheduler_step_size = config.optimizer.scheduler_step_size
    
    # Loss weights
    weights = {
        'pde': config.training.pde_weight,
        'bc': config.training.bc_weight,
        'ic': config.training.ic_weight,
        'obs': config.training.obs_weight,
        'interface_head': config.training.interface_weight,
        'interface_flux': config.training.interface_weight,
    }
    active_dims = config.active_dims
    
    # Set reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if deterministic:
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass

    # Initialize optimizer (JAX-PI style: Adam with exponential decay)
    optimizer = optim.Adam(
        model.parameters(), 
        lr=lr_init,
        betas=(opt_beta1, opt_beta2),
        eps=opt_eps,
        weight_decay=opt_weight_decay
    )
    scheduler = make_scheduler(
        optimizer,
        scheduler_type=scheduler_type,
        gamma=scheduler_gamma,
        step_size=scheduler_step_size,
    )
    
    # Initialize adaptive weights
    current_weights = dict(weights)
    
    loss_history = []
    X_res_all = X_res.detach()

    # Cache tensors to avoid repeated conversions
    bc_cache_full = _build_bc_cache(df_bc)
    train_cache_full = _build_df_cache(df_train)
    
    # Create output directory: result/<config.name>/model_<timestamp>
    timestamp = datetime.now(pytz.timezone('Asia/Tokyo')).strftime('%Y%m%d_%H%M%S')
    base_dir = config.output_dir or 'result'
    config_name = config.name or "default"
    base_dir = os.path.join(base_dir, config_name)
    model_dir = os.path.join(base_dir, f'model_{timestamp}')
    ensure_dir(model_dir)
    
    print(f"Starting JAX-PI style training: {epochs} iterations")
    if scheduler is None:
        print(f"  Learning rate: {lr_init} (constant)")
    else:
        print(f"  Learning rate: {lr_init} (decay {scheduler_gamma} every {scheduler_step_size} steps)")
    print(f"  Batch size: {batch_size}")
    print(f"  Total residual points: {X_res_all.shape[0]}")
    
    best_loss = float('inf')

    n_success_steps = 0
    n_skipped_steps = 0
    tz = pytz.timezone('Asia/Tokyo')
    train_start_wall = datetime.now(tz).isoformat()
    train_start_perf = time.perf_counter()
    
    for step in tqdm(range(epochs), desc="Training"):
        optimizer.zero_grad()
        
        # Mini-batch sampling for residual points
        if X_res_all.shape[0] <= batch_size:
            X_batch = X_res_all
        else:
            idx_np = np.random.choice(X_res_all.shape[0], size=batch_size, replace=False)
            idx = torch.tensor(idx_np, device=DEVICE, dtype=torch.long)
            X_batch = X_res_all.index_select(0, idx)
        
        # Mini-batch sampling for BC/IC/observation
        if bc_cache_full is not None:
            n_bc = min(batch_size, bc_cache_full["X"].shape[0])
            bc_cache_batch = _sample_cache(bc_cache_full, n_bc)
            df_bc_batch = df_bc  # keep for adaptive logic if needed
        else:
            bc_cache_batch = None
            df_bc_batch = df_bc

        if X_ic is not None and X_ic.numel() > 0:
            n_ic = min(batch_size, X_ic.shape[0])
            if X_ic.shape[0] <= n_ic:
                X_ic_batch = X_ic
                psi0_batch = psi0
            else:
                idx_np = np.random.choice(X_ic.shape[0], size=n_ic, replace=False)
                idx = torch.tensor(idx_np, device=DEVICE, dtype=torch.long)
                X_ic_batch = X_ic.index_select(0, idx)
                psi0_batch = psi0.index_select(0, idx)
        else:
            X_ic_batch = X_ic
            psi0_batch = psi0

        if train_cache_full is not None:
            n_obs = min(batch_size, train_cache_full["X"].shape[0])
            train_cache_batch = _sample_cache(train_cache_full, n_obs)
            df_train_batch = df_train
        else:
            train_cache_batch = None
            df_train_batch = df_train

        try:
            # Compute losses
            loss, loss_components = compute_total_loss(
                model, X_batch, df_bc_batch, X_ic_batch, psi0_batch, df_train_batch,
                soil_map, current_weights, interfaces=interfaces, t_iface=t_iface,
                return_components=True,
                bc_cache=bc_cache_batch, train_cache=train_cache_batch,
                active_dims=active_dims, config=config
            )

            # Check for NaN
            if torch.isnan(loss) or not torch.isfinite(loss):
                print(f"⚠️  Warning: NaN/Inf loss at step {step + 1}. Skipping.")
                n_skipped_steps += 1
                continue

            # EXPERIMENTAL (disabled by default; not used in main experiments):
            # Adaptive loss-weighting (GradNorm-like heuristic).
            adapt_cfg = (getattr(config.training, "experimental", {}) or {}).get("adaptive_weights", {}) or {}
            maybe_update_adaptive_weights(
                step=step,
                model=model,
                current_weights=current_weights,
                loss_components=loss_components,
                cfg=adapt_cfg,
            )
            
            # Backward pass with gradient clipping
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            n_success_steps += 1
            
        except Exception as e:
            print(f"⚠️  Error at step {step + 1}: {e}")
            n_skipped_steps += 1
            continue
        
        # Track best loss
        current_loss = loss.item()
        if current_loss < best_loss:
            best_loss = current_loss
        
        # Logging
        log_interval = 1000 if step >= 1000 else (100 if step >= 100 else 10)
        if (step + 1) % log_interval == 0 or step < 10:
            lr = optimizer.param_groups[0]['lr']
            loss_history.append({
                'step': step + 1,
                'pde_loss': loss_components['loss_pde'].item(),
                'bc_loss': loss_components['loss_bc'].item(),
                'ic_loss': loss_components['loss_ic'].item(),
                'obs_loss': loss_components['loss_train'].item(),
                'total_loss': current_loss,
                'learning_rate': lr,
                'w_pde': current_weights.get('pde', 1.0),
                'w_bc': current_weights.get('bc', 1.0),
                'w_ic': current_weights.get('ic', 1.0),
            })
            
            if (step + 1) % 1000 == 0:
                print(f"  Step {step + 1:6d}: loss={current_loss:.6f}, "
                      f"pde={loss_components['loss_pde'].item():.4f}, "
                      f"bc={loss_components['loss_bc'].item():.4f}, "
                      f"lr={lr:.2e}")
        
        # Save checkpoint
        if (step + 1) % 10000 == 0:
            torch.save(model.state_dict(), os.path.join(model_dir, 'model.pt'))
            pd.DataFrame(loss_history).to_csv(
                os.path.join(model_dir, 'loss_history.csv'), index=False)
    
    # Final save
    torch.save(model.state_dict(), os.path.join(model_dir, 'model.pt'))
    pd.DataFrame(loss_history).to_csv(os.path.join(model_dir, 'loss_history.csv'), index=False)

    train_end_perf = time.perf_counter()
    train_end_wall = datetime.now(tz).isoformat()
    elapsed_sec = max(0.0, train_end_perf - train_start_perf)
    steps_per_sec = (epochs / elapsed_sec) if elapsed_sec > 0 else None
    time_per_step_sec = (elapsed_sec / epochs) if epochs > 0 else None
    
    # Save metadata
    meta = {
        'training_strategy': 'JAX-PI style (Wang et al. 2023)',
        'config_version': _CONFIG_VERSION,
        'seed': seed,
        'deterministic': deterministic,
        'max_steps': epochs,
        'adam_lr_init': lr_init,
        'adam_lr_decay': scheduler_gamma,
        'adam_lr_step': scheduler_step_size,
        'lr_scheduler': {
            'enabled': scheduler is not None,
            'type': scheduler_type,
            'gamma': scheduler_gamma,
            'step_size': scheduler_step_size,
        },
        'batch_size': batch_size,
        'final_weights': current_weights,
        'experimental': getattr(config.training, "experimental", {}) or {},
        'runtime': {
            'device': str(DEVICE),
            'train_start': train_start_wall,
            'train_end': train_end_wall,
            'elapsed_sec': elapsed_sec,
            'time_per_step_sec': time_per_step_sec,
            'steps_per_sec': steps_per_sec,
            'n_success_steps': n_success_steps,
            'n_skipped_steps': n_skipped_steps,
        },
    }
    
    with open(os.path.join(model_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    
    print(f"\nTraining complete: {model_dir}")
    print(f"  Final loss: {best_loss:.6f}")
    return model_dir
