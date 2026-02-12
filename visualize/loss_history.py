"""
Loss history visualization (adapted from hydro_pinns_1d).
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_loss_history(model_dir: Path):
    """Plot loss curves and save to model_dir/plots/loss_history.png."""
    csv_path = model_dir / "loss_history.csv"
    if not csv_path.exists():
        print(f"loss_history.csv not found: {csv_path}")
        return

    df = pd.read_csv(csv_path)
    plt.figure(figsize=(12, 8))

    x_col = "epoch" if "epoch" in df.columns else "step"
    plt.plot(df[x_col], df["total_loss"], "r-", linewidth=1, label="Total loss")
    for col, style, color in [
        ("pde_loss", "--", "b"),
        ("bc_loss", ":", "g"),
        ("ic_loss", "-.", "m"),
    ]:
        if col in df:
            plt.plot(df[x_col], df[col], style, linewidth=0.8, color=color, label=col)

    plt.xlabel("Epoch" if "epoch" in df.columns else "Step")
    plt.ylabel("Loss")
    plt.yscale("log")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out = model_dir / "plots" / "loss_history.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")
