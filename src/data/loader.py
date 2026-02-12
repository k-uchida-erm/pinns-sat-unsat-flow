"""Data loading and preprocessing for PINN training.

Supports 1D (z,t), 2D (x,z,t), and 3D (x,y,z,t) datasets.
Applies optional coordinate conversions based on domain config.
"""
import numpy as np
import pandas as pd
import torch
import xarray as xr
from pathlib import Path
from typing import Optional
from ..config.problem_config import ProblemConfig
from ..config import DTYPE, DEVICE


def load_dataset(data_path) -> xr.Dataset:
    """Load NetCDF dataset."""
    if isinstance(data_path, str):
        data_path = Path(data_path)
    return xr.load_dataset(data_path)


def _convert_time_coords(t_vals_raw: np.ndarray) -> np.ndarray:
    """Convert time coordinates to float hours if needed."""
    if np.issubdtype(t_vals_raw.dtype, np.timedelta64):
        return t_vals_raw.astype('timedelta64[ns]').astype(float) / 1e9 / 3600.0
    return t_vals_raw.astype(float)


def _convert_axis(values: np.ndarray, axis: str, config: Optional[ProblemConfig]) -> np.ndarray:
    """Convert coordinate axis values.

    Design policy:
        The runtime code assumes datasets provide physical coordinates (meters),
        and any index-to-physical conversion should be done as an offline
        preprocessing step (see scripts/).
    """
    _ = (axis, config)  # kept for backward-compatible signature
    return values.astype(float)


def _extract_coords_from_dataset(ds: xr.Dataset, config: Optional[ProblemConfig]) -> tuple:
    """Extract and normalize coordinates from dataset."""
    if config is None:
        raise ValueError("config is required for coordinate extraction")
    z_vals_raw = ds['z'].to_numpy()
    if 't' in ds:
        t_vals_raw = ds['t'].to_numpy()
    else:
        raise KeyError("Dataset must contain 't' coordinate")

    if 'x' in ds.coords:
        x_vals_raw = ds['x'].to_numpy()
    else:
        x_vals_raw = np.array([0.0])

    if 'y' in ds.coords:
        y_vals_raw = ds['y'].to_numpy()
    else:
        y_vals_raw = np.array([0.0])

    x_vals = _convert_axis(x_vals_raw, 'x', config)
    y_vals = _convert_axis(y_vals_raw, 'y', config)
    z_vals = _convert_axis(z_vals_raw, 'z', config)
    t_vals = _convert_time_coords(t_vals_raw)

    return x_vals, y_vals, z_vals, t_vals


def extract_coords_from_dataset(ds: xr.Dataset, config: Optional[ProblemConfig] = None) -> tuple:
    """Public wrapper for coordinate extraction with optional config."""
    return _extract_coords_from_dataset(ds, config)


def preprocess_data(ds: xr.Dataset, config: Optional[ProblemConfig] = None) -> tuple:
    """Extract and split data into train/validation/test sets.
    
    Returns:
        (df_train, df_val, df_test)
    """
    x_vals, y_vals, z_vals, t_vals = _extract_coords_from_dataset(ds, config)
    psi_da = ds['psi']
    psi = psi_da.to_numpy().astype(float)

    rows = []
    if psi.ndim == 2:
        # 1D: psi over (z, t) or (t, z)
        if set(psi_da.dims) >= {'z', 't'}:
            psi_da = psi_da.transpose('z', 't')
            psi = psi_da.to_numpy().astype(float)
        Nz, Nt = psi.shape
        for zi in range(Nz):
            z = float(z_vals[zi])
            for ti in range(Nt):
                t = float(t_vals[ti])
                psi_val = float(psi[zi, ti])
                rows.append({
                    'x': 0.0, 'y': 0.0, 'z': z, 't': t,
                    'psi': psi_val,
                    'h': psi_val + z
                })
    elif psi.ndim == 3:
        # 2D: psi(x, z, t) (order may vary)
        if set(psi_da.dims) >= {'x', 'z', 't'}:
            psi_da = psi_da.transpose('x', 'z', 't')
            psi = psi_da.to_numpy().astype(float)
        Nx, Nz, Nt = psi.shape
        for xi in range(Nx):
            x = float(x_vals[xi])
            for zi in range(Nz):
                z = float(z_vals[zi])
                for ti in range(Nt):
                    t = float(t_vals[ti])
                    psi_val = float(psi[xi, zi, ti])
                    rows.append({
                    'x': x, 'y': 0.0, 'z': z, 't': t,
                    'psi': psi_val,
                    'h': psi_val + z
                    })
    else:
        # 3D: psi(x, y, z, t) (or higher; use first 4 dims)
        while psi.ndim > 4:
            psi = psi[0]
        if set(psi_da.dims) >= {'x', 'y', 'z', 't'}:
            psi_da = psi_da.transpose('x', 'y', 'z', 't')
            psi = psi_da.to_numpy().astype(float)
        Nx, Ny, Nz, Nt = psi.shape
        for xi in range(Nx):
            for yi in range(Ny):
                for zi in range(Nz):
                    for ti in range(Nt):
                        x = float(x_vals[xi])
                        y = float(y_vals[yi])
                        z = float(z_vals[zi])
                        t = float(t_vals[ti])
                        psi_val = float(psi[xi, yi, zi, ti])
                        rows.append({
                            'x': x, 'y': y, 'z': z, 't': t,
                            'psi': psi_val,
                            'h': psi_val + z
                        })

    df_all = pd.DataFrame(rows)
    
    if config is None:
        raise ValueError("config is required for preprocessing")
    sampling_cfg = (config.sampling or {}) if config is not None else {}
    split_strategy = str(sampling_cfg.get("split_strategy", "random")).lower()

    rng = np.random.default_rng(config.reproducibility.seed)

    def _random_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        n_total = len(df)
        val_ratio = float(config.training.validation_ratio)
        test_ratio = float(getattr(config.training, "test_ratio", 0.0))
        if val_ratio + test_ratio >= 1.0:
            raise ValueError("validation_ratio + test_ratio must be < 1.0")
        n_val = int(n_total * val_ratio)
        n_test = int(n_total * test_ratio)
        indices = rng.permutation(n_total)
        val_indices = indices[:n_val]
        test_indices = indices[n_val:n_val + n_test]
        train_indices = indices[n_val + n_test:]
        return (
            df.iloc[train_indices].reset_index(drop=True),
            df.iloc[val_indices].reset_index(drop=True),
            df.iloc[test_indices].reset_index(drop=True),
        )

    def _time_block_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        blocks = sampling_cfg.get("time_blocks")
        if not isinstance(blocks, dict):
            raise ValueError("sampling.time_blocks must be a dict when split_strategy=time_block")

        def _range_mask(t_range: object) -> pd.Series:
            if not (isinstance(t_range, (list, tuple)) and len(t_range) == 2):
                raise ValueError("Each time block must be [t_min, t_max]")
            t0, t1 = float(t_range[0]), float(t_range[1])
            return (df["t"] >= t0) & (df["t"] <= t1)

        train_mask = _range_mask(blocks.get("train"))
        val_mask = _range_mask(blocks.get("val"))
        test_mask = _range_mask(blocks.get("test"))

        # Guard against accidental overlaps (common when endpoints are shared).
        overlap = (train_mask & val_mask) | (train_mask & test_mask) | (val_mask & test_mask)
        if bool(overlap.any()):
            raise ValueError(
                "time_blocks overlap detected. Make train/val/test ranges disjoint "
                "(e.g., use [0, 7.999] and [8, 12] instead of sharing endpoints)."
            )

        df_train = df.loc[train_mask].reset_index(drop=True)
        df_val = df.loc[val_mask].reset_index(drop=True)
        df_test = df.loc[test_mask].reset_index(drop=True)
        return df_train, df_val, df_test

    def _space_block_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        axis = str(sampling_cfg.get("space_axis", "x")).lower()
        if axis not in {"x", "y", "z"}:
            raise ValueError("sampling.space_axis must be one of: x, y, z")
        blocks = sampling_cfg.get("space_blocks")
        if not isinstance(blocks, dict):
            raise ValueError("sampling.space_blocks must be a dict when split_strategy=space_block")

        def _range_mask(v_range: object) -> pd.Series:
            if not (isinstance(v_range, (list, tuple)) and len(v_range) == 2):
                raise ValueError("Each space block must be [min, max]")
            v0, v1 = float(v_range[0]), float(v_range[1])
            return (df[axis] >= v0) & (df[axis] <= v1)

        train_mask = _range_mask(blocks.get("train"))
        val_mask = _range_mask(blocks.get("val"))
        test_mask = _range_mask(blocks.get("test"))

        overlap = (train_mask & val_mask) | (train_mask & test_mask) | (val_mask & test_mask)
        if bool(overlap.any()):
            raise ValueError(
                "space_blocks overlap detected. Make train/val/test ranges disjoint "
                "(e.g., use [0, 1.99] and [2.0, 3.0] instead of sharing endpoints)."
            )

        df_train = df.loc[train_mask].reset_index(drop=True)
        df_val = df.loc[val_mask].reset_index(drop=True)
        df_test = df.loc[test_mask].reset_index(drop=True)
        return df_train, df_val, df_test

    if split_strategy == "time_block":
        df_train, df_val, df_test = _time_block_split(df_all)
    elif split_strategy == "space_block":
        df_train, df_val, df_test = _space_block_split(df_all)
    else:
        # Default: random split over all points.
        df_train, df_val, df_test = _random_split(df_all)

    # Optional observation subsampling on the training set (for sparse-observation experiments).
    obs_ratio = sampling_cfg.get("obs_train_ratio", 1.0)
    try:
        obs_ratio = float(obs_ratio)
    except Exception:
        obs_ratio = 1.0
    obs_ratio = max(0.0, min(1.0, obs_ratio))

    obs_strategy = str(sampling_cfg.get("obs_train_strategy", "random")).lower()

    # Grid-based spatiotemporal thinning (e.g., sparse sensor / sparse time sampling).
    # Applied before obs_train_ratio-based downsampling.
    if obs_strategy == "grid" and len(df_train) > 0:
        def _stride(v: object, default: int = 1) -> int:
            try:
                vv = int(v)
            except Exception:
                vv = default
            return max(1, vv)

        t_stride = _stride(sampling_cfg.get("obs_train_t_stride", 1))
        z_stride = _stride(sampling_cfg.get("obs_train_z_stride", 1))
        x_stride = _stride(sampling_cfg.get("obs_train_x_stride", 1))
        y_stride = _stride(sampling_cfg.get("obs_train_y_stride", 1))

        t_keep = sorted(df_train["t"].unique().tolist())[::t_stride]
        z_keep = sorted(df_train["z"].unique().tolist())[::z_stride]
        x_keep = sorted(df_train["x"].unique().tolist())[::x_stride]
        y_keep = sorted(df_train["y"].unique().tolist())[::y_stride]

        df_train = df_train[
            df_train["t"].isin(t_keep)
            & df_train["z"].isin(z_keep)
            & df_train["x"].isin(x_keep)
            & df_train["y"].isin(y_keep)
        ].reset_index(drop=True)

    if obs_ratio < 1.0 and len(df_train) > 0:
        if obs_strategy == "time_stratified":
            pieces = []
            for _, g in df_train.groupby("t"):
                n = max(1, int(len(g) * obs_ratio))
                take = g.sample(n=n, replace=False, random_state=config.reproducibility.seed)
                pieces.append(take)
            df_train = pd.concat(pieces, ignore_index=True)
            df_train = df_train.sample(frac=1.0, random_state=config.reproducibility.seed).reset_index(drop=True)
        elif obs_strategy == "space_stratified":
            pieces = []
            for _, g in df_train.groupby("z"):
                n = max(1, int(len(g) * obs_ratio))
                take = g.sample(n=n, replace=False, random_state=config.reproducibility.seed)
                pieces.append(take)
            df_train = pd.concat(pieces, ignore_index=True)
            df_train = df_train.sample(frac=1.0, random_state=config.reproducibility.seed).reset_index(drop=True)
        else:
            n = max(1, int(len(df_train) * obs_ratio))
            df_train = df_train.sample(n=n, replace=False, random_state=config.reproducibility.seed).reset_index(drop=True)

    return df_train, df_val, df_test


def get_initial_conditions(ds: xr.Dataset, config: Optional[ProblemConfig] = None) -> tuple:
    """Extract initial conditions at t=0.
    
    Returns:
        (X_ic, psi0): Coordinates and initial pressure head
    """
    x_vals, y_vals, z_vals, _ = _extract_coords_from_dataset(ds, config)
    if config is None:
        raise ValueError("config is required for initial condition settings")

    ic_cfg = getattr(config, "initial_condition", {}) or {}
    ic_mode = str(ic_cfg.get("mode", "dataset")).lower().strip()

    psi_da = ds['psi']
    psi = psi_da.to_numpy().astype(float)

    if psi.ndim == 2:
        # 1D: psi over (z, t) or (t, z)
        if set(psi_da.dims) >= {'z', 't'}:
            psi_da = psi_da.transpose('z', 't')
            psi = psi_da.to_numpy().astype(float)
        Nz = len(z_vals)
        X_ic = torch.zeros((Nz, 4), dtype=DTYPE, device=DEVICE)
        X_ic[:, 2] = torch.tensor(z_vals, dtype=DTYPE, device=DEVICE)
        X_ic[:, 3] = 0.0
        psi0_arr = psi[:, 0]
    elif psi.ndim == 3:
        # 2D: psi(x, z, t) (order may vary)
        if set(psi_da.dims) >= {'x', 'z', 't'}:
            psi_da = psi_da.transpose('x', 'z', 't')
            psi = psi_da.to_numpy().astype(float)
        psi0_grid = psi[:, :, 0]
        Nx, Nz = psi0_grid.shape
        X_ic = torch.zeros((Nx * Nz, 4), dtype=DTYPE, device=DEVICE)
        idx = 0
        for xi in range(Nx):
            for zi in range(Nz):
                X_ic[idx, 0] = x_vals[xi]
                X_ic[idx, 1] = 0.0
                X_ic[idx, 2] = z_vals[zi]
                X_ic[idx, 3] = 0.0
                idx += 1
        psi0_arr = psi0_grid.flatten()
    else:
        # 3D: psi(x, y, z, t)
        while psi.ndim > 4:
            psi = psi[0]
        psi0_grid = psi[..., 0]
        Nx, Ny, Nz = psi0_grid.shape
        X_ic = torch.zeros((Nx * Ny * Nz, 4), dtype=DTYPE, device=DEVICE)
        idx = 0
        for xi in range(Nx):
            for yi in range(Ny):
                for zi in range(Nz):
                    X_ic[idx, 0] = x_vals[xi]
                    X_ic[idx, 1] = y_vals[yi]
                    X_ic[idx, 2] = z_vals[zi]
                    X_ic[idx, 3] = 0.0
                    idx += 1
        psi0_arr = psi0_grid.flatten()

    # Optional override: construct psi0 from a simple parametric template (instead of dataset t=0).
    if ic_mode not in ("", "dataset", "from_dataset"):
        if ic_mode in ("constant", "constant_psi"):
            psi_const = float(ic_cfg.get("psi", 0.0))
            psi0 = torch.full((X_ic.shape[0], 1), psi_const, dtype=DTYPE, device=DEVICE)
            return X_ic, psi0

        if ic_mode in ("water_table_plane", "fixed_pressure_head"):
            z_positive = str(getattr(config.domain, "z_positive", "up")).lower()
            z_min, z_max = float(config.domain.z[0]), float(config.domain.z[1])

            if "pressure_head_z" in ic_cfg:
                z_wt = float(ic_cfg["pressure_head_z"])
            elif "water_table_from_bottom" in ic_cfg:
                wt_from_bottom = float(ic_cfg["water_table_from_bottom"])
                z_bottom = z_max if z_positive == "down" else z_min
                z_wt = z_bottom - wt_from_bottom if z_positive == "down" else z_bottom + wt_from_bottom
            else:
                raise ValueError(
                    "initial_condition.water_table_plane requires either "
                    "`pressure_head_z` or `water_table_from_bottom`."
                )

            z_col = X_ic[:, 2:3]
            psi0 = (z_col - z_wt) if z_positive == "down" else (z_wt - z_col)
            psi0 = psi0.to(dtype=DTYPE)
            return X_ic, psi0

        raise ValueError(f"Unknown initial_condition.mode: {ic_mode}")

    psi0 = torch.tensor(psi0_arr, dtype=DTYPE, device=DEVICE).unsqueeze(1)
    return X_ic, psi0


def _get_position_type(position: object) -> str:
    if isinstance(position, dict):
        return position.get('type', 'top')
    return str(position)


def _get_z_orientation(config: Optional[ProblemConfig]) -> str:
    if config is None:
        raise ValueError("config is required for z orientation")
    return config.domain.z_positive


def _get_position_coords(position: object, x_vals: np.ndarray, y_vals: np.ndarray,
                         z_vals: np.ndarray, z_positive: str) -> tuple:
    """Return coords and normal for a boundary position."""
    pos_type = _get_position_type(position)
    z_min, z_max = float(z_vals.min()), float(z_vals.max())
    x_min, x_max = float(x_vals.min()), float(x_vals.max())
    y_min, y_max = float(y_vals.min()), float(y_vals.max())
    if pos_type == 'top':
        z = z_min if z_positive == 'down' else z_max
        xx, yy = np.meshgrid(x_vals, y_vals, indexing='ij')
        xs = xx.reshape(-1)
        ys = yy.reshape(-1)
        zs = np.full_like(xs, z)
        nz = -1.0 if z_positive == 'down' else 1.0
        return xs, ys, zs, 0.0, 0.0, nz
    if pos_type == 'bottom':
        z = z_max if z_positive == 'down' else z_min
        xx, yy = np.meshgrid(x_vals, y_vals, indexing='ij')
        xs = xx.reshape(-1)
        ys = yy.reshape(-1)
        zs = np.full_like(xs, z)
        nz = 1.0 if z_positive == 'down' else -1.0
        return xs, ys, zs, 0.0, 0.0, nz
    if pos_type == 'left':
        yy, zz = np.meshgrid(y_vals, z_vals, indexing='ij')
        xs = np.full_like(yy, x_min).reshape(-1)
        ys = yy.reshape(-1)
        zs = zz.reshape(-1)
        return xs, ys, zs, -1.0, 0.0, 0.0
    if pos_type == 'right':
        yy, zz = np.meshgrid(y_vals, z_vals, indexing='ij')
        xs = np.full_like(yy, x_max).reshape(-1)
        ys = yy.reshape(-1)
        zs = zz.reshape(-1)
        return xs, ys, zs, 1.0, 0.0, 0.0
    if pos_type == 'front':
        xx, zz = np.meshgrid(x_vals, z_vals, indexing='ij')
        xs = xx.reshape(-1)
        ys = np.full_like(xs, y_min)
        zs = zz.reshape(-1)
        return xs, ys, zs, 0.0, -1.0, 0.0
    if pos_type == 'back':
        xx, zz = np.meshgrid(x_vals, z_vals, indexing='ij')
        xs = xx.reshape(-1)
        ys = np.full_like(xs, y_max)
        zs = zz.reshape(-1)
        return xs, ys, zs, 0.0, 1.0, 0.0
    raise ValueError(f"Unknown position type: {pos_type}")


def _filter_by_range(coords: np.ndarray, coord_range: Optional[list]) -> np.ndarray:
    if coord_range is None:
        return np.ones(len(coords), dtype=bool)
    return (coords >= coord_range[0]) & (coords <= coord_range[1])


def _select_scheduled_value(value_cfg: dict, value_type: Optional[str], t: float) -> tuple:
    schedule = value_cfg.get('schedule')
    if not isinstance(schedule, list):
        return value_type or value_cfg.get('type'), value_cfg
    # NOTE:
    # Schedules are often specified as back-to-back ranges like [0, 8], [8, 12], ...
    # If we use inclusive checks on both ends, boundary times (e.g., t=8) would match
    # multiple ranges. In that case, we want the *later* entry to take precedence
    # (i.e., treat the sequence as piecewise, with updates applied at the boundary).
    for item in reversed(schedule):
        if not isinstance(item, dict):
            continue
        t_range = item.get('t_range')
        if t_range is None:
            continue
        if t_range[0] <= t <= t_range[1]:
            return item.get('type', value_type), item
    return value_type or value_cfg.get('type'), value_cfg


def _compute_bc_value(bc_type: str, value_type: Optional[str], value_cfg: object,
                      x: float, z: float, t: float) -> tuple:
    """Compute boundary value and normalized value_type."""
    # Normalize value config
    if isinstance(value_cfg, dict):
        vt, value_payload = _select_scheduled_value(value_cfg, value_type, t)
    else:
        vt = value_type
        value_payload = {'value': value_cfg}

    vt = (vt or '').lower()

    if bc_type == 'Neumann':
        return float(value_payload.get('value', 0.0)), 'flux'

    # Dirichlet
    if vt in ('theta', 'water_content'):
        return float(value_payload.get('value', 0.0)), 'theta'
    if vt in ('head',):
        psi = float(value_payload.get('value', 0.0)) - float(z)
        return psi, 'psi'
    if vt in ('psi', 'pressure_head'):
        return float(value_payload.get('value', 0.0)), 'psi'
    if vt in ('fixed_pressure_head',):
        pressure_head_z = value_payload.get('pressure_head_z', value_payload.get('value', 0.0))
        psi = float(z) - float(pressure_head_z)
        return psi, 'psi'

    # Default: treat as psi
    return float(value_payload.get('value', 0.0)), 'psi'


def _iter_boundary_conditions(config: Optional[ProblemConfig]):
    if config is None:
        raise ValueError("config is required for boundary conditions")
    for bc in config.boundary_conditions:
        yield {
            "type": bc.type,
            "position": bc.position,
            "value_type": bc.value_type,
            "value": bc.value,
            "name": bc.name,
            "x_range": bc.x_range,
            "y_range": bc.y_range,
            "z_range": bc.z_range,
        }


def get_boundary_conditions(ds: xr.Dataset, config: Optional[ProblemConfig] = None) -> pd.DataFrame:
    """Generate boundary condition points from config."""
    x_vals, y_vals, z_vals, t_vals = _extract_coords_from_dataset(ds, config)
    z_positive = _get_z_orientation(config)
    sampling_cfg = config.sampling if (config is not None and isinstance(config.sampling, dict)) else {}
    bc_t_range = sampling_cfg.get("bc_t_range") or sampling_cfg.get("bc_time_range")
    if isinstance(bc_t_range, (list, tuple)) and len(bc_t_range) == 2:
        t0, t1 = float(bc_t_range[0]), float(bc_t_range[1])
        t_vals = np.array([t for t in t_vals if (float(t) >= t0 and float(t) <= t1)], dtype=float)

    bc_rows = []
    for t in t_vals:
        t_val = float(t)
        for bc in _iter_boundary_conditions(config):
            bc_type = bc.get('type', 'Neumann')
            position = bc.get('position', 'top')
            value_type = bc.get('value_type')
            value_cfg = bc.get('value', 0.0)
            name = bc.get('name', '')
            x_range = bc.get('x_range')
            y_range = bc.get('y_range')
            z_range = bc.get('z_range')

            x_coords, y_coords, z_coords, nx, ny, nz = _get_position_coords(
                position, x_vals, y_vals, z_vals, z_positive
            )
            x_mask = _filter_by_range(x_coords, x_range)
            y_mask = _filter_by_range(y_coords, y_range)
            z_mask = _filter_by_range(z_coords, z_range)
            mask = x_mask & y_mask & z_mask

            for i in range(len(x_coords)):
                if not mask[i]:
                    continue
                x_val = float(x_coords[i])
                y_val = float(y_coords[i])
                z_val = float(z_coords[i])
                value, value_type_out = _compute_bc_value(
                    bc_type=bc_type,
                    value_type=value_type,
                    value_cfg=value_cfg,
                    x=x_val,
                    z=z_val,
                    t=t_val,
                )
                bc_rows.append({
                    'type': bc_type,
                    'x': x_val,
                    'y': y_val,
                    'z': z_val,
                    't': t_val,
                    'value': value,
                    'value_type': value_type_out,
                    'name': name,
                    'nx': nx,
                    'ny': ny,
                    'nz': nz,
                })

    return pd.DataFrame(bc_rows)


def get_residual_points(ds: xr.Dataset, config: Optional[ProblemConfig] = None) -> torch.Tensor:
    """Generate random residual points for PDE loss.
    
    Returns:
        Tensor of shape (N_res, 4) with (x, y, z, t)
    """
    x_vals, y_vals, z_vals, t_vals = _extract_coords_from_dataset(ds, config)
    x_min, x_max = float(x_vals.min()), float(x_vals.max())
    y_min, y_max = float(y_vals.min()), float(y_vals.max())
    z_min, z_max = float(z_vals.min()), float(z_vals.max())
    t_min, t_max = float(t_vals.min()), float(t_vals.max())

    if config is None or not isinstance(config.sampling, dict):
        raise ValueError("config with sampling.n_res is required for residual points")
    N_res = int(config.sampling.get("n_res"))
    seed = int(getattr(config.reproducibility, "seed", 42))
    rng = np.random.default_rng(seed)

    sampling_cfg = config.sampling
    def _range(key: str, default_min: float, default_max: float) -> tuple[float, float]:
        r = sampling_cfg.get(key)
        if isinstance(r, (list, tuple)) and len(r) == 2:
            return float(r[0]), float(r[1])
        return default_min, default_max

    x_min_s, x_max_s = _range("res_x_range", x_min, x_max)
    y_min_s, y_max_s = _range("res_y_range", y_min, y_max)
    z_min_s, z_max_s = _range("res_z_range", z_min, z_max)
    t_min_s, t_max_s = _range("res_t_range", t_min, t_max)

    x_samples = rng.uniform(x_min_s, x_max_s, N_res)
    y_samples = rng.uniform(y_min_s, y_max_s, N_res)
    z_samples = rng.uniform(z_min_s, z_max_s, N_res)
    t_samples = rng.uniform(t_min_s, t_max_s, N_res)

    X_res = torch.zeros((N_res, 4), dtype=DTYPE, device=DEVICE)
    X_res[:, 0] = torch.tensor(x_samples, dtype=DTYPE, device=DEVICE)
    X_res[:, 1] = torch.tensor(y_samples, dtype=DTYPE, device=DEVICE)
    X_res[:, 2] = torch.tensor(z_samples, dtype=DTYPE, device=DEVICE)
    X_res[:, 3] = torch.tensor(t_samples, dtype=DTYPE, device=DEVICE)

    return X_res


def get_interfaces(ds: xr.Dataset, config: Optional[ProblemConfig] = None):
    """Get interface samples for multi-layer problems.
    
    Returns:
        (interfaces, t_iface):
            interfaces: dict with 'points' (N,4) and 'normals' (N,3),
                        or empty tensors if no interfaces.
            t_iface: kept for backward compatibility (may be empty).
    """
    if config is None:
        raise ValueError("config is required for interface sampling")
    layers = config.soil.layers
    if not layers or len(layers) <= 1:
        empty = torch.tensor([], device=DEVICE, dtype=DTYPE)
        return ({'points': empty, 'normals': empty.reshape(0, 3)}, empty)

    # Domain bounds
    dom = config.domain
    x_dom = (float(dom.x[0]), float(dom.x[1]))
    y_dom = (float(dom.y[0]), float(dom.y[1]))
    z_dom = (float(dom.z[0]), float(dom.z[1]))

    def _bounds(layer):
        def _get(attr, default):
            if hasattr(layer, attr):
                val = getattr(layer, attr)
            else:
                val = layer.get(attr, None)
            return float(val) if val is not None else default

        return {
            'x_min': _get('x_min', x_dom[0]),
            'x_max': _get('x_max', x_dom[1]),
            'y_min': _get('y_min', y_dom[0]),
            'y_max': _get('y_max', y_dom[1]),
            'z_min': _get('z_min', z_dom[0]),
            'z_max': _get('z_max', z_dom[1]),
        }

    layer_bounds = [_bounds(layer) for layer in layers]

    def _overlap(a_min, a_max, b_min, b_max, eps=1e-9):
        """Return whether two 1D intervals overlap.

        Notes
        -----
        For 1D/2D problems we often set ``x=[0,0]`` and/or ``y=[0,0]`` to keep
        the unified (x,y,z,t) interface while effectively reducing dimension.
        In such degenerate axes the overlap is a single point, which should be
        treated as overlapping for interface detection/sampling.
        """
        return min(a_max, b_max) >= (max(a_min, b_min) - eps)

    # Find shared axis-aligned interfaces
    interfaces = []
    for i, a in enumerate(layer_bounds):
        for j, b in enumerate(layer_bounds):
            if j <= i:
                continue
            for axis in ('x', 'y', 'z'):
                a_min, a_max = a[f'{axis}_min'], a[f'{axis}_max']
                b_min, b_max = b[f'{axis}_min'], b[f'{axis}_max']

                shared = None
                if abs(a_max - b_min) < 1e-9:
                    shared = ('max_min', a_max)
                    normal_sign = 1.0
                elif abs(b_max - a_min) < 1e-9:
                    shared = ('min_max', b_max)
                    normal_sign = -1.0
                if shared is None:
                    continue

                # Check overlap in other dims
                other_axes = [ax for ax in ('x', 'y', 'z') if ax != axis]
                if not all(_overlap(a[f'{ax}_min'], a[f'{ax}_max'],
                                    b[f'{ax}_min'], b[f'{ax}_max']) for ax in other_axes):
                    continue

                # Overlap bounds
                bounds = {
                    'x_min': max(a['x_min'], b['x_min']),
                    'x_max': min(a['x_max'], b['x_max']),
                    'y_min': max(a['y_min'], b['y_min']),
                    'y_max': min(a['y_max'], b['y_max']),
                    'z_min': max(a['z_min'], b['z_min']),
                    'z_max': min(a['z_max'], b['z_max']),
                }
                interfaces.append({
                    'axis': axis,
                    'coord': float(shared[1]),
                    'bounds': bounds,
                    'normal_sign': normal_sign,
                })

    if len(interfaces) == 0:
        empty = torch.tensor([], device=DEVICE, dtype=DTYPE)
        return ({'points': empty, 'normals': empty.reshape(0, 3)}, empty)

    # Interface sampling configuration
    iface_cfg = config.interface if config is not None else {}
    n_points = int(iface_cfg.get('n_points', 512))
    n_time = int(iface_cfg.get('n_time', 20))

    # Time sampling
    t_vals = ds['t'].to_numpy().astype(float)
    t_min, t_max = float(t_vals.min()), float(t_vals.max())
    sampling_cfg = config.sampling if (config is not None and isinstance(config.sampling, dict)) else {}
    iface_t_range = sampling_cfg.get("iface_t_range") or sampling_cfg.get("interface_t_range")
    if isinstance(iface_t_range, (list, tuple)) and len(iface_t_range) == 2:
        t_min, t_max = float(iface_t_range[0]), float(iface_t_range[1])
    if n_time <= 1:
        t_samples = np.array([t_min], dtype=float)
    else:
        t_samples = np.linspace(t_min, t_max, n_time)

    seed = int(getattr(config.reproducibility, "seed", 42))
    rng = np.random.default_rng(seed)
    n_per_iface = max(1, n_points // len(interfaces))

    points = []
    normals = []

    for iface in interfaces:
        axis = iface['axis']
        coord = iface['coord']
        bounds = iface['bounds']

        n_space = max(1, n_per_iface // max(1, len(t_samples)))
        for t in t_samples:
            # Sample spatial points on the interface
            for _ in range(n_space):
                if axis == 'x':
                    x = coord
                    y = rng.uniform(bounds['y_min'], bounds['y_max'])
                    z = rng.uniform(bounds['z_min'], bounds['z_max'])
                    normal = (iface['normal_sign'], 0.0, 0.0)
                elif axis == 'y':
                    x = rng.uniform(bounds['x_min'], bounds['x_max'])
                    y = coord
                    z = rng.uniform(bounds['z_min'], bounds['z_max'])
                    normal = (0.0, iface['normal_sign'], 0.0)
                else:
                    x = rng.uniform(bounds['x_min'], bounds['x_max'])
                    y = rng.uniform(bounds['y_min'], bounds['y_max'])
                    z = coord
                    normal = (0.0, 0.0, iface['normal_sign'])

                # Respect problem dimensions (keep y=0 for 1D/2D)
                if config is not None and config.dimensions <= 2:
                    y = 0.0
                if config is not None and config.dimensions == 1:
                    x = 0.0

                points.append([x, y, z, t])
                normals.append(normal)

    if len(points) == 0:
        empty = torch.tensor([], device=DEVICE, dtype=DTYPE)
        return ({'points': empty, 'normals': empty.reshape(0, 3)}, empty)

    points_tensor = torch.tensor(points, device=DEVICE, dtype=DTYPE)
    normals_tensor = torch.tensor(normals, device=DEVICE, dtype=DTYPE)
    return ({'points': points_tensor, 'normals': normals_tensor},
            torch.tensor([], device=DEVICE, dtype=DTYPE))


def get_soil_parameters(config: Optional[ProblemConfig] = None) -> pd.DataFrame:
    """Get soil parameters as DataFrame.
    
    Returns:
        DataFrame with soil parameters for each layer
    """
    if config is None:
        raise ValueError("config is required for soil parameters")
    if config.soil.layers:
        rows = []
        for layer in config.soil.layers:
            rows.append({
                'name': layer.name,
                'x_min': float(layer.x_min) if layer.x_min is not None else None,
                'x_max': float(layer.x_max) if layer.x_max is not None else None,
                'y_min': float(layer.y_min) if layer.y_min is not None else None,
                'y_max': float(layer.y_max) if layer.y_max is not None else None,
                'z_min': float(layer.z_min) if layer.z_min is not None else 0.0,
                'z_max': float(layer.z_max) if layer.z_max is not None else 1.0,
                'alpha': float(layer.alpha),
                'n': float(layer.n),
                'theta_r': float(layer.theta_r),
                'theta_s': float(layer.theta_s),
                'Ks': float(layer.Ks),
                'Ss': float(layer.Ss),
            })
        return pd.DataFrame(rows)
    # Default single layer from ProblemConfig defaults
    default_layer = config.soil.default_params
    return pd.DataFrame([{
        'name': default_layer.name,
        'x_min': float(default_layer.x_min) if default_layer.x_min is not None else None,
        'x_max': float(default_layer.x_max) if default_layer.x_max is not None else None,
        'y_min': float(default_layer.y_min) if default_layer.y_min is not None else None,
        'y_max': float(default_layer.y_max) if default_layer.y_max is not None else None,
        'z_min': float(default_layer.z_min) if default_layer.z_min is not None else 0.0,
        'z_max': float(default_layer.z_max) if default_layer.z_max is not None else 1.0,
        'alpha': float(default_layer.alpha),
        'n': float(default_layer.n),
        'theta_r': float(default_layer.theta_r),
        'theta_s': float(default_layer.theta_s),
        'Ks': float(default_layer.Ks),
        'Ss': float(default_layer.Ss),
    }])


def load_all_data(data_path=None, config: Optional[ProblemConfig] = None):
    """Load all data components for training.
    
    Returns:
        (soil_map, df_bc, X_ic, psi0, df_train, df_val, df_test, X_res, interfaces, t_iface)
    """
    if config is None:
        raise ValueError("config is required for data loading")
    if data_path is None:
        data_path = config.data_path
    
    ds = load_dataset(data_path)
    x_vals, _, z_vals, t_vals = _extract_coords_from_dataset(ds, config)
    print(f"Loaded dataset: x=[{x_vals.min():.2f}, {x_vals.max():.2f}], "
          f"z=[{z_vals.min():.2f}, {z_vals.max():.2f}], "
          f"t=[{t_vals.min():.2f}, {t_vals.max():.2f}]")
    
    df_train, df_val, df_test = preprocess_data(ds, config)
    df_bc = get_boundary_conditions(ds, config)
    X_ic, psi0 = get_initial_conditions(ds, config)
    X_res = get_residual_points(ds, config)
    soil_map = get_soil_parameters(config)
    interfaces, t_iface = get_interfaces(ds, config)
    
    print(f"Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}, BC: {len(df_bc)}, "
          f"IC: {len(X_ic)}, Res: {len(X_res)}")
    
    return soil_map, df_bc, X_ic, psi0, df_train, df_val, df_test, X_res, interfaces, t_iface
