import argparse
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path


COLORS = {'BCE': '#2196F3', 'GCE': '#FF9800', 'Trunc GCE': '#4CAF50'}

METRICS = [
    ('loss_total', 'Total Loss'),
    ('loss_main', 'Main Loss (Cauchy NLL)'),
    ('loss_vis', 'Visibility Loss'),
    ('loss_dyn', 'Dynamics Loss'),
]


def smooth(series, window=10):
    return series.rolling(window=window, min_periods=1, center=True).mean()


def plot_val_comparison(val_dfs, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("LEAP-VO Validation: Loss vs Steps (All Variants)", fontsize=16, fontweight='bold')

    for ax, (col, title) in zip(axes.flat, METRICS):
        for name, df in val_dfs.items():
            if df is None:
                continue
            ax.plot(df['step'], df[col], color=COLORS[name],
                    label=f'{name} ({len(df)} pts)', alpha=0.9, linewidth=1.5,
                    marker='o', markersize=3)
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_xlabel('Step')
        ax.set_ylabel(col)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = out_dir / "val_comparison_all.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out}")


def plot_train_vs_val(train_df, val_df, variant_name, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f"LEAP-VO {variant_name}: Training vs Validation Loss", fontsize=16, fontweight='bold')

    color = COLORS[variant_name]

    for ax, (col, title) in zip(axes.flat, METRICS):
        if train_df is not None and col in train_df.columns:
            ax.plot(train_df['step'], smooth(train_df[col], 20),
                    color=color, alpha=0.4, linewidth=1, label='Train (smoothed)')
        if val_df is not None and col in val_df.columns:
            ax.plot(val_df['step'], val_df[col],
                    color=color, alpha=0.9, linewidth=2, marker='s', markersize=4,
                    label='Validation')
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.set_xlabel('Step')
        ax.set_ylabel(col)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    tag = variant_name.lower().replace(' ', '_')
    out = out_dir / f"train_vs_val_{tag}.png"
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out}")


def load_csv(path):
    p = Path(path)
    if p.exists():
        return pd.read_csv(p)
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_csv_dir", default="/private/tmp/leapvo-repo",
                   help="Directory with bce_losses.csv, gce_losses.csv, trunc_gce_losses.csv")
    p.add_argument("--val_csv_dir", default="/private/tmp/leapvo-repo/val_results",
                   help="Directory with val_losses_bce.csv, val_losses_gce.csv, val_losses_trunc_gce.csv")
    p.add_argument("--out_dir", default="/private/tmp/leapvo-repo/training/corrected_loss/plots",
                   help="Output directory for plots")
    args = p.parse_args()

    train_dir = Path(args.train_csv_dir)
    val_dir = Path(args.val_csv_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_dfs = {
        'BCE': load_csv(train_dir / "bce_losses.csv"),
        'GCE': load_csv(train_dir / "gce_losses.csv"),
        'Trunc GCE': load_csv(train_dir / "trunc_gce_losses.csv"),
    }

    val_dfs = {
        'BCE': load_csv(val_dir / "val_losses_bce.csv"),
        'GCE': load_csv(val_dir / "val_losses_gce.csv"),
        'Trunc GCE': load_csv(val_dir / "val_losses_trunc_gce.csv"),
    }

    has_val = any(v is not None for v in val_dfs.values())
    if not has_val:
        print(f"No validation CSVs found in {val_dir}. Nothing to plot.")
        return

    plot_val_comparison(val_dfs, out_dir)

    for name in ['BCE', 'GCE', 'Trunc GCE']:
        if val_dfs[name] is not None:
            plot_train_vs_val(train_dfs[name], val_dfs[name], name, out_dir)

    print("All plots generated.")


if __name__ == "__main__":
    main()
