"""
Full 1D-style visualization (loss curves, pred-vs-obs, psi profiles).
"""
import argparse
from pathlib import Path
from typing import Optional
from src.data import load_all_data
from src.config.problem_config import ProblemConfig
from .common import load_model_auto
from .loss_history import plot_loss_history
from .pred_vs_obs import plot_pred_vs_obs
from .psi_profiles import plot_psi_profiles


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
    parser = argparse.ArgumentParser(description="Visualize a trained model")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model directory under result/ (e.g., validation_1d/model_YYYYMMDD_HHMMSS)",
    )
    parser.add_argument("--data", type=str, required=True, help="Path to dataset.nc")
    parser.add_argument("--paper", action="store_true", help="Tight layout for paper figures")
    return parser.parse_args()


def visualize_model(
    model_name: str,
    data_path: str,
    paper: bool = False,
    config: Optional[ProblemConfig] = None,
    data_cache: Optional[tuple] = None,
) -> None:
    model_name = _normalize_model_name(model_name)
    model_dir = Path("result") / model_name
    model_path = model_dir / "model.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if config is None:
        cfg_path = model_dir / "config.yaml"
        if cfg_path.exists():
            try:
                config = ProblemConfig.from_yaml(str(cfg_path))
            except Exception:
                config = None

    if data_cache is None:
        soil_map, df_bc, X_ic, psi0, df_train, df_val, df_test, X_res, interfaces, t_iface = \
            load_all_data(data_path, config=config)
    else:
        soil_map, df_bc, X_ic, psi0, df_train, df_val, df_test, X_res, interfaces, t_iface = data_cache
    model = load_model_auto(model_name, soil_map)
    df_obs = df_test if len(df_test) > 0 else (df_val if len(df_val) > 0 else df_train)
    print(f"Loaded data: {len(df_train)} training, {len(df_obs)} observation")

    if paper:
        import matplotlib.pyplot as plt
        plt.rcParams.update(
            {
                "font.size": 12,
                "axes.titlesize": 12,
                "axes.labelsize": 12,
                "legend.fontsize": 10,
                "figure.figsize": (6, 4),
            }
        )

    print("Generating visualizations...")
    plot_loss_history(model_dir)
    plot_pred_vs_obs(model_dir, model, df_obs if len(df_obs) > 0 else df_train)
    df_all = df_obs if len(df_obs) > 0 else df_train
    if len(df_obs) > 0 and len(df_train) > 0:
        import pandas as pd
        df_all = pd.concat([df_train, df_obs], ignore_index=True)
    plot_psi_profiles(model_dir, model, df_all, config=config, soil_map=soil_map)
    print("Visualization finished.")


def main():
    args = parse_arguments()
    visualize_model(args.model, args.data, paper=args.paper)


if __name__ == "__main__":
    main()
