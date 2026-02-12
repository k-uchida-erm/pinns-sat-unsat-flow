#!/usr/bin/env python3
"""
Optuna-based search for loss weights.

Usage:
  python optuna/optuna_weights.py --config optuna/optuna_weights.yaml
"""
import argparse
import json
import os
from pathlib import Path
from typing import Dict, Any, Tuple

import yaml
import numpy as np

import torch

from src.config.problem_config import ProblemConfig
from src.config import DEVICE
from src.config.reproducibility import set_reproducibility
from src.data.loader import load_all_data
from src.model.factory import create_model
from src.training.trainer import train


def parse_args():
    p = argparse.ArgumentParser(description="Optuna search for loss weights")
    p.add_argument("--config", type=str, required=True, help="Path to optuna config YAML")
    p.add_argument("--base-config", type=str, default=None, help="Override base_config")
    p.add_argument("--epochs", type=int, default=None, help="Override epochs")
    p.add_argument("--n-trials", type=int, default=None, help="Override n_trials")
    p.add_argument("--study-name", type=str, default=None, help="Override study_name")
    p.add_argument("--metric", type=str, default=None, help="Override metric key")
    return p.parse_args()


def _load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def _sample_weights(trial, ranges: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    weights = {}
    for key, spec in ranges.items():
        low = float(spec.get("low", 0.0))
        high = float(spec.get("high", 1.0))
        log = bool(spec.get("log", False))
        if log and low <= 0.0:
            raise ValueError(f"Weight range for '{key}' must have low > 0 when log=True (got low={low})")
        weights[key] = trial.suggest_float(key, low, high, log=log)
    return weights


def _load_best_ranges(
    output_root: str,
    study_name: str,
    base_ranges: Dict[str, Dict[str, float]],
    pct: float,
) -> Dict[str, Dict[str, float]]:
    best_path = Path(output_root) / study_name / "best_trial.json"
    if not best_path.exists():
        return base_ranges

    with open(best_path, "r") as f:
        best = json.load(f) or {}
    params = best.get("params", {}) or {}
    if not params:
        return base_ranges

    ranges = dict(base_ranges)
    for key, val in params.items():
        try:
            v = float(val)
        except Exception:
            continue
        low = max(0.0, v * (1.0 - pct))
        high = v * (1.0 + pct)
        ranges[key] = {"low": low, "high": high}
    return ranges


def _compute_metrics(psi_pred: np.ndarray, h_pred: np.ndarray, df_obs) -> Dict[str, float]:
    h_obs = df_obs["h"].values
    psi_obs = df_obs["psi"].values if "psi" in df_obs.columns else (h_obs - df_obs["z"].values)

    h_err = h_pred - h_obs
    psi_err = psi_pred - psi_obs

    return {
        "h_mae": float(np.mean(np.abs(h_err))),
        "h_rmse": float(np.sqrt(np.mean(h_err ** 2))),
        "h_mean": float(np.mean(h_err)),
        "psi_mae": float(np.mean(np.abs(psi_err))),
        "psi_rmse": float(np.sqrt(np.mean(psi_err ** 2))),
        "psi_mean": float(np.mean(psi_err)),
    }


def _select_objective(metric_key: str, metrics: Dict[str, float], df_obs) -> Tuple[float, Dict[str, float]]:
    if metric_key.startswith("wt_"):
        psi_obs = df_obs["psi"].values if "psi" in df_obs.columns else (df_obs["h"].values - df_obs["z"].values)
        mask = np.abs(psi_obs) < 0.1
        if not np.any(mask):
            mask = np.ones_like(psi_obs, dtype=bool)
        h_pred = metrics["_h_pred"][mask]
        h_obs = metrics["_h_obs"][mask]
        h_err = h_pred - h_obs
        wt_metrics = {
            "mae": float(np.mean(np.abs(h_err))),
            "rmse": float(np.sqrt(np.mean(h_err ** 2))),
            "mean": float(np.mean(h_err)),
        }
        key = metric_key.replace("wt_", "")
        return wt_metrics.get(key, wt_metrics["mae"]), wt_metrics

    if metric_key.startswith("psi_"):
        key = metric_key.replace("psi_", "")
        psi_metrics = {
            "mae": metrics["psi_mae"],
            "rmse": metrics["psi_rmse"],
            "mean": metrics["psi_mean"],
        }
        return psi_metrics.get(key, psi_metrics["mae"]), psi_metrics

    h_metrics = {
        "mae": metrics["h_mae"],
        "rmse": metrics["h_rmse"],
        "mean": metrics["h_mean"],
    }
    return h_metrics.get(metric_key, h_metrics["mae"]), h_metrics


def main():
    args = parse_args()
    cfg = _load_yaml(args.config)
    looks_like_problem_cfg = any(k in cfg for k in ["training", "model", "data_path", "dimensions", "type"])
    if looks_like_problem_cfg and "base_config" not in cfg:
        base_cfg = args.base_config or args.config
        optuna_cfg = {}
    else:
        base_cfg = args.base_config or cfg.get("base_config")
        optuna_cfg = cfg

    if base_cfg is None:
        raise ValueError("base_config is required in optuna config or --base-config must be provided")

    output_root = optuna_cfg.get("output_root", "optuna/result/optuna_weights")
    study_name = args.study_name or optuna_cfg.get("study_name", "weights")
    n_trials = int(args.n_trials if args.n_trials is not None else optuna_cfg.get("n_trials", 10))
    epochs = int(args.epochs if args.epochs is not None else optuna_cfg.get("epochs", 500))
    metric_key = args.metric or optuna_cfg.get("metric", "wt_mae")
    weight_ranges = optuna_cfg.get("weights", {})
    # Remove weights that cannot affect the objective for this problem.
    # For non-layered (single-layer) problems, interface loss is always zero,
    # so searching `interface` is meaningless and only adds noise.
    base_problem = ProblemConfig.from_yaml(base_cfg)
    if not base_problem.soil.is_layered:
        weight_ranges = {k: v for k, v in weight_ranges.items() if k != "interface"}
    auto_cfg = optuna_cfg.get("auto_ranges", {}) or {}
    if bool(auto_cfg.get("enabled", False)):
        pct = float(auto_cfg.get("pct", 0.25))
        weight_ranges = _load_best_ranges(output_root, study_name, weight_ranges, pct)
    sampler_cfg = optuna_cfg.get("sampler", {})
    pruner_cfg = optuna_cfg.get("pruner", {})

    out_root = Path(output_root) / study_name
    trials_dir = out_root / "trials"
    trials_dir.mkdir(parents=True, exist_ok=True)

    try:
        import optuna
    except Exception:
        optuna = None

    def objective(trial):
        weights = _sample_weights(trial, weight_ranges)
        config = ProblemConfig.from_yaml(base_cfg)
        config.name = f"{config.name}_optuna"
        config.output_dir = output_root
        config.training.epochs = epochs
        config.training.pde_weight = weights.get("pde", config.training.pde_weight)
        config.training.bc_weight = weights.get("bc", config.training.bc_weight)
        config.training.ic_weight = weights.get("ic", config.training.ic_weight)
        config.training.obs_weight = weights.get("obs", config.training.obs_weight)
        if config.soil.is_layered:
            config.training.interface_weight = weights.get("interface", config.training.interface_weight)
        else:
            config.training.interface_weight = 0.0

        set_reproducibility(seed=config.reproducibility.seed, deterministic=config.reproducibility.deterministic)
        soil_map, df_bc, X_ic, psi0, df_train, df_val, df_test, X_res, interfaces, t_iface = \
            load_all_data(config.data_path, config=config)
        model = create_model(config)
        model_dir = train(
            model=model,
            soil_map=soil_map,
            df_bc=df_bc,
            X_ic=X_ic,
            psi0=psi0,
            df_train=df_train,
            df_val=df_val,
            X_res=X_res,
            interfaces=interfaces,
            t_iface=t_iface,
            epochs=config.training.epochs,
            config=config,
        )
        config.save_yaml(os.path.join(model_dir, "config.yaml"))

        df_eval = df_val if len(df_val) > 0 else df_train
        X = torch.tensor(df_eval[["x", "y", "z", "t"]].values, dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            psi_pred = model(X).cpu().numpy().squeeze()
        h_pred = psi_pred + df_eval["z"].values
        h_obs = df_eval["h"].values
        metrics = _compute_metrics(psi_pred, h_pred, df_eval)
        metrics["_h_pred"] = h_pred
        metrics["_h_obs"] = h_obs
        value, primary_metrics = _select_objective(metric_key, metrics, df_eval)

        trial_dir = trials_dir / f"trial_{trial.number:04d}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        with open(trial_dir / "weights.json", "w") as f:
            json.dump({**weights, "model_dir": str(model_dir)}, f, indent=2)
        with open(trial_dir / "metrics.json", "w") as f:
            json.dump(primary_metrics, f, indent=2)
        return value

    if optuna is None:
        class DummyTrial:
            def __init__(self, number):
                self.number = number
            def suggest_float(self, name, low, high, log=False):
                low = float(low)
                high = float(high)
                if not log:
                    return float(np.random.uniform(low, high))
                if low <= 0.0:
                    raise ValueError(f"DummyTrial requires low > 0 for log sampling (name={name}, low={low})")
                return float(np.exp(np.random.uniform(np.log(low), np.log(high))))

        best_value = None
        best_params = None
        for i in range(n_trials):
            v = objective(DummyTrial(i))
            if best_value is None or v < best_value:
                best_value = v
                best_params = i
        with open(out_root / "best_trial.json", "w") as f:
            json.dump({"value": best_value, "number": best_params}, f, indent=2)
        return

    sampler_name = sampler_cfg.get("name", "tpe").lower()
    if sampler_name == "random":
        sampler = optuna.samplers.RandomSampler(seed=int(sampler_cfg.get("seed", 0)))
    else:
        sampler = optuna.samplers.TPESampler(seed=int(sampler_cfg.get("seed", 0)))

    pruner_name = pruner_cfg.get("name", "median").lower()
    if pruner_name == "median":
        pruner = optuna.pruners.MedianPruner(
            n_startup_trials=int(pruner_cfg.get("n_startup_trials", 5)),
            n_warmup_steps=int(pruner_cfg.get("n_warmup_steps", 0)),
        )
    else:
        pruner = optuna.pruners.NopPruner()

    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    study.optimize(objective, n_trials=n_trials)

    best = {
        "value": study.best_value,
        "params": study.best_params,
        "number": study.best_trial.number,
    }
    with open(out_root / "best_trial.json", "w") as f:
        json.dump(best, f, indent=2)


if __name__ == "__main__":
    main()
