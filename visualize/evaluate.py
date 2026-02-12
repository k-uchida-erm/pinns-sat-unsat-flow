"""Minimal evaluation script (no plotting)."""
import argparse
import json
import os
import torch
from typing import Optional, Dict, Any
from src import DEVICE
from src.data import load_all_data
from .common import load_model_auto
from src.config.problem_config import ProblemConfig


def _normalize_model_name(model_arg: str) -> str:
    """Normalize --model argument to a path relative to result/.

    Accepts:
      - validation_1d/model_YYYYMMDD_HHMMSS
      - result/validation_1d/model_YYYYMMDD_HHMMSS
      - ./result/validation_1d/model_YYYYMMDD_HHMMSS
    """
    m = str(model_arg).replace("\\", "/").lstrip("./")
    while m.startswith("result/"):
        m = m[len("result/") :]
    m = m.strip("/")
    return m


def parse_arguments():
    parser = argparse.ArgumentParser(description="Evaluate a trained model")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model directory under result/ (e.g., validation_1d/model_YYYYMMDD_HHMMSS)",
    )
    parser.add_argument("--data", type=str, required=True, help="Path to dataset.nc")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to config.yaml. If omitted, tries result/<model>/config.yaml.",
    )
    parser.add_argument("--max-samples", type=int, default=5000, help="Max samples for evaluation")
    parser.add_argument("--metric", choices=["psi", "h"], default="psi",
                        help="Evaluate on pressure head (psi) or total head (h)")
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional JSON output path for metrics (e.g., result/<model>/eval_metrics.json)",
    )
    return parser.parse_args()


def evaluate_model(model_name: str, data_path: str, max_samples: int = 5000,
                   metric: str = "psi", config: Optional[ProblemConfig] = None,
                   data_cache: Optional[tuple] = None) -> Dict[str, Any]:
    model_name = _normalize_model_name(model_name)
    model_dir = os.path.join("result", model_name)
    model_path = os.path.join(model_dir, "model.pt")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    if config is None:
        cfg_path = os.path.join(model_dir, "config.yaml")
        if os.path.exists(cfg_path):
            try:
                config = ProblemConfig.from_yaml(cfg_path)
            except Exception:
                config = None

    if data_cache is None:
        soil_map, df_bc, X_ic, psi0, df_train, df_val, df_test, X_res, interfaces, t_iface = \
            load_all_data(data_path, config=config)
    else:
        soil_map, df_bc, X_ic, psi0, df_train, df_val, df_test, X_res, interfaces, t_iface = data_cache
    model = load_model_auto(model_name, soil_map)

    df_eval = df_test if len(df_test) > 0 else (df_val if len(df_val) > 0 else df_train)
    if len(df_eval) == 0:
        print("No evaluation data available")
        return {"n": 0, "rmse": None, "mae": None, "r2": None, "metric": metric.lower()}

    if len(df_eval) > max_samples:
        df_eval = df_eval.sample(max_samples, random_state=42)

    X = torch.tensor(df_eval[['x','y','z','t']].values, dtype=torch.float32, device=DEVICE)
    psi_pred = model(X).squeeze(1)

    z = torch.tensor(df_eval['z'].values, dtype=torch.float32, device=DEVICE)
    h_obs = torch.tensor(df_eval['h'].values, dtype=torch.float32, device=DEVICE)
    h_pred = psi_pred + z

    metric = metric.lower()
    if metric == "psi":
        target = h_obs - z
        pred = psi_pred
        unit = "psi [m]"
    else:
        target = h_obs
        pred = h_pred
        unit = "h [m]"

    with torch.no_grad():
        rmse = torch.sqrt(torch.mean((pred - target) ** 2)).item()
        mae = torch.mean(torch.abs(pred - target)).item()

    target_var = torch.var(target, unbiased=False)
    r2 = 1.0 - (rmse ** 2) / target_var.item()

    print(f"Eval samples: {len(df_eval)}")
    print(f"RMSE({unit}): {rmse:.6f}")
    print(f"MAE({unit}): {mae:.6f}")
    print(f"R2({unit}):   {r2:.6f}")
    return {"n": int(len(df_eval)), "rmse": float(rmse), "mae": float(mae), "r2": float(r2), "metric": metric.lower()}


def main():
    args = parse_arguments()
    config = None
    if args.config:
        config = ProblemConfig.from_yaml(args.config)
    metrics = evaluate_model(
        args.model,
        args.data,
        max_samples=args.max_samples,
        metric=args.metric,
        config=config,
    )
    if args.out:
        out_path = args.out
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
