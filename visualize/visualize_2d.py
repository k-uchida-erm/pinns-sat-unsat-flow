"""
2D visualization pipeline matching hydro_pinns_2d style.
"""
import argparse
from pathlib import Path
from typing import Optional
import xarray as xr
from src.config.problem_config import ProblemConfig
from src.data import load_all_data
from .common import load_model_auto
from .snapshot_2d import plot_snapshots
from .error_2d import plot_errors
from .surface_2d import plot_surfaces
from .water_table_2d import plot_water_table
from .pred_vs_obs_2d import plot_pred_vs_obs


def _normalize_model_name(model_arg: str) -> str:
    m = str(model_arg).replace("\\", "/").lstrip("./")
    while m.startswith("result/"):
        m = m[len("result/") :]
    return m.strip("/")


def parse_arguments():
    parser = argparse.ArgumentParser(description="Visualize PINN results (2D)")
    parser.add_argument("--model", type=str, default=None,
                        help="Model directory name under result/")
    parser.add_argument("--data", type=str, default="data/vertical_2d_infiltration/dataset.nc",
                        help="Path to dataset.nc")
    parser.add_argument("--output", type=str, default="plots_2d",
                        help="Output directory name")
    return parser.parse_args()


def visualize_model_2d(model_name: Optional[str], data_path: str,
                       output_name: str = "plots_2d",
                       config: Optional[ProblemConfig] = None,
                       data_cache: Optional[tuple] = None,
                       ds: Optional[xr.Dataset] = None) -> None:
    result_root = Path("result")
    if model_name:
        model_dir = result_root / _normalize_model_name(model_name)
    else:
        candidates = sorted(result_root.rglob("model_*"))
        if not candidates:
            print("No models found")
            return
        model_dir = candidates[-1]

    if config is None:
        cfg_path = model_dir / "config.yaml"
        if cfg_path.exists():
            try:
                config = ProblemConfig.from_yaml(str(cfg_path))
            except Exception:
                config = None

    print(f"Using model: {model_dir}")

    if data_cache is None:
        soil_map, df_bc, X_ic, psi0, df_train, df_val, df_test, X_res, interfaces, t_iface = \
            load_all_data(data_path, config=config)
    else:
        soil_map, df_bc, X_ic, psi0, df_train, df_val, df_test, X_res, interfaces, t_iface = data_cache
    model_rel = str(model_dir.relative_to(result_root))
    model = load_model_auto(model_rel, soil_map)

    if ds is None:
        ds = xr.load_dataset(data_path)

    df_obs = df_test if len(df_test) > 0 else (df_val if len(df_val) > 0 else df_train)

    output_dir = model_dir / output_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\nGenerating snapshots...")
    plot_snapshots(model, ds, output_dir, config=config)

    print("\nGenerating error plots...")
    plot_errors(model, ds, output_dir, config=config)

    print("\nGenerating 3D surface plots...")
    plot_surfaces(model, ds, output_dir, config=config)

    print("\nGenerating water table plots...")
    plot_water_table(model, ds, output_dir, target_times=[0, 2, 3, 4, 8], config=config)

    print("\nGenerating prediction vs observation plot...")
    plot_pred_vs_obs(model_dir, model, df_obs, output_dir)

    print(f"\nAll visualizations saved to: {output_dir}")


def main():
    args = parse_arguments()
    visualize_model_2d(args.model, args.data, output_name=args.output)


if __name__ == "__main__":
    main()
