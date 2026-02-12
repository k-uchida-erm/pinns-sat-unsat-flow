#!/usr/bin/env python3
"""
Unified PINN Training Entry Point.

Supports multiple problem types through YAML configuration:
    python main.py --config configs/validation_1d.yaml
"""
import argparse
import sys
import os
import json
from pathlib import Path
from typing import Optional
import yaml

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.problem_config import ProblemConfig
from src.model.factory import create_model
from src.data.loader import load_all_data
from src.training.trainer import train
from src.config import DEVICE
from src.config.reproducibility import set_reproducibility


def parse_args():
    parser = argparse.ArgumentParser(
        description="Unified PINN Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # Config file (required for unified mode)
    parser.add_argument('--config', type=str, required=True,
                        help='Path to YAML configuration file')
    
    # Overrides for common settings
    parser.add_argument('--data', type=str, default=None,
                        help='Path to dataset (overrides config)')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of epochs (overrides config)')
    parser.add_argument('--seed', type=int, default=None,
                        help='Random seed (overrides config)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory (overrides config)')
    
    # Mode flags
    parser.add_argument('--no-visualize', action='store_true',
                        help='Skip visualization after training')
    parser.add_argument('--evaluate-only', action='store_true',
                        help='Only run evaluation on latest model')
    
    return parser.parse_args()


def _latest_model_dir(result_dir: str = "result") -> "Optional[str]":
    if not os.path.exists(result_dir):
        return None
    model_dirs = [d for d in os.listdir(result_dir) if d.startswith("model_")]
    if not model_dirs:
        return None
    return sorted(model_dirs)[-1]


def _latest_model_dir_for_config(config: ProblemConfig, result_dir: str = "result") -> Optional[str]:
    if not os.path.exists(result_dir):
        return None
    model_dirs = sorted([d for d in os.listdir(result_dir) if d.startswith("model_")])
    if not model_dirs:
        return None
    matched = []
    for d in model_dirs:
        cfg_path = os.path.join(result_dir, d, "config.yaml")
        if not os.path.exists(cfg_path):
            continue
        try:
            with open(cfg_path, "r") as f:
                data = yaml.safe_load(f) or {}
        except Exception:
            continue
        if data.get("name") == config.name and data.get("type") == config.type and data.get("dimensions") == config.dimensions:
            matched.append(d)
    if matched:
        return matched[-1]
    return model_dirs[-1]


def main():
    args = parse_args()
    
    # Load configuration
    print(f"Loading configuration from: {args.config}")
    config = ProblemConfig.from_yaml(args.config)
    
    # Apply command-line overrides
    if args.data:
        config.data_path = args.data
    if args.epochs:
        config.training.epochs = args.epochs
    if args.seed is not None:
        config.reproducibility.seed = args.seed
    if args.output:
        config.output_dir = args.output

    # Ensure results are stored under result/<config.name>/
    result_root = config.output_dir or "result"
    result_dir = os.path.join(result_root, config.name)

    print(f"\n{'='*60}")
    print(f"Problem: {config.name} ({config.type})")
    print(f"Dimensions: {config.dimensions}D")
    print(f"Model: {config.model.type}")
    print(f"Epochs: {config.training.epochs}")
    print(f"{'='*60}\n")
    
    # Load data
    print("Loading data...")
    data_path = config.data_path
    if not Path(data_path).exists():
        # Try with 'data/' prefix
        data_path = f"data/{Path(data_path).name}"
    
    # Use existing loader (will be updated to use config)
    soil_map, df_bc, X_ic, psi0, df_train, df_val, df_test, X_res, interfaces, t_iface = \
        load_all_data(data_path, config=config)
    data_cache = (soil_map, df_bc, X_ic, psi0, df_train, df_val, df_test, X_res, interfaces, t_iface)
    
    print(f"Training samples: {len(df_train)}")
    print(f"Validation samples: {len(df_val)}")
    print(f"Test samples: {len(df_test)}")
    print(f"Residual points: {len(X_res)}")

    # Diagnostics: data ranges and soil params
    try:
        df_diag = df_val if len(df_val) > 0 else df_train
        if len(df_diag) > 0:
            print(f"Data range: x=[{df_diag['x'].min():.3f}, {df_diag['x'].max():.3f}], "
                  f"y=[{df_diag['y'].min():.3f}, {df_diag['y'].max():.3f}], "
                  f"z=[{df_diag['z'].min():.3f}, {df_diag['z'].max():.3f}], "
                  f"t=[{df_diag['t'].min():.3f}, {df_diag['t'].max():.3f}]")
            if 'psi' in df_diag.columns:
                print(f"Psi range [m]: [{df_diag['psi'].min():.6f}, {df_diag['psi'].max():.6f}]")
            if 'h' in df_diag.columns:
                print(f"H range [m]: [{df_diag['h'].min():.6f}, {df_diag['h'].max():.6f}]")
        if soil_map is not None and len(soil_map) > 0:
            cols = ['alpha', 'n', 'theta_r', 'theta_s', 'Ks', 'Ss']
            present = [c for c in cols if c in soil_map.columns]
            if present:
                print("Soil params (per layer):")
                print(soil_map[present])
    except Exception as e:
        print(f"Diagnostics skipped: {e}")
    
    # Create model (seed before init for deterministic weights)
    set_reproducibility(
        seed=config.reproducibility.seed,
        deterministic=config.reproducibility.deterministic
    )
    model = create_model(config)
    print(f"Model on device: {DEVICE}")
    
    # model_dir will be set by train() function, or use latest for evaluate-only mode
    model_dir = None
    
    # Training
    model_dir = None
    if not args.evaluate_only:
        print("\nStarting training...")
        
        # Run training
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

        # Save config alongside artifacts
        config.save_yaml(os.path.join(model_dir, "config.yaml"))

        # Convert to result-relative path for downstream utils
        model_dir = os.path.relpath(model_dir, start=result_root)

        print(f"\nTraining complete: {model_dir}")
    else:
        latest = _latest_model_dir(result_dir=result_dir)
        if latest is None:
            print(f"No trained model found under {result_dir}.")
            return
        model_dir = os.path.join(config.name, latest)
    
    # Evaluation
    print("\nRunning evaluation...")
    from visualize.evaluate import evaluate_model
    metrics = evaluate_model(model_dir, data_path, config=config, data_cache=data_cache)
    try:
        metrics_path = os.path.join("result", model_dir, "eval_metrics.json")
        os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
    except Exception as e:
        print(f"Metrics save skipped: {e}")
    
    # Visualization
    if not args.no_visualize:
        print("\nGenerating visualizations...")
        try:
            if config.dimensions == 1:
                from visualize.visualize import visualize_model
                visualize_model(model_dir, data_path, config=config, data_cache=data_cache)
            elif config.dimensions == 2:
                from visualize.visualize_2d import visualize_model_2d
                import xarray as xr
                ds = xr.load_dataset(data_path)
                visualize_model_2d(model_dir, data_path, config=config, data_cache=data_cache, ds=ds)
            else:
                print("Visualization skipped for non-1D/2D problems.")
        except ImportError as e:
            print(f"Visualization skipped: {e}")
    
    print("\n✅ All operations completed!")


if __name__ == "__main__":
    main()
