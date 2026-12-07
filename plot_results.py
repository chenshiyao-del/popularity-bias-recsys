"""
Plot evaluation results from results.csv.

Figures produced (each run saves to a new folder ./figures/run_<timestamp>/):
  1. Cross-model metric comparison: one grouped bar chart per metric
     (Recall@10, NDCG@10, ARP, Gini_exposure, Coverage), with the dataset
     categories on the x-axis and one bar per model. A combined overview
     figure with all five metrics is saved as well.
  2. Accuracy vs. popularity-bias trade-off scatter: x = Gini coefficient of
     exposure (more bias to the right), y = Recall@10 (more accurate upward),
     one color + marker shape per model, one panel per category.

Usage:
    python plot_results.py
    python plot_results.py --csv results.csv --out figures --show
"""

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

METRICS = ["Recall@10", "NDCG@10", "ARP", "Gini_exposure", "Coverage"]
METRIC_NOTES = {
    "Recall@10": "higher = more accurate",
    "NDCG@10": "higher = more accurate",
    "ARP": "Average Recommendation Popularity, higher = more popularity bias",
    "Gini_exposure": "higher = exposure more concentrated (more bias)",
    "Coverage": "share of catalog recommended, higher = less bias",
}

# Fixed model order -> fixed color and marker. Color follows the model, so a
# model keeps its color in every figure even if some models are missing.
MODEL_ORDER = ["mostpop", "itemcf", "wmf", "gru"]
MODEL_LABELS = {"mostpop": "MostPop", "itemcf": "ItemCF", "wmf": "WMF", "gru": "GRU"}
MODEL_COLORS = {
    "mostpop": "#257de0",  # blue
    "itemcf": "#f47230",   # orange
    "wmf": "#00b894",      # aqua
    "gru": "#f2a600",      # yellow
}
MODEL_MARKERS = {"mostpop": "o", "itemcf": "s", "wmf": "^", "gru": "D"}
EXTRA_COLORS = ["#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
EXTRA_MARKERS = ["v", "P", "X", "*"]

TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"


def style_axes(ax):
    """Recessive axes: no top/right spines, light horizontal grid behind data."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fmt_value(v):
    if abs(v) >= 100:
        return f"{v:.0f}"
    if abs(v) >= 1:
        return f"{v:.1f}"
    if abs(v) >= 0.01:
        return f"{v:.3f}"
    return f"{v:.4f}"


def load_results(csv_path):
    df = pd.read_csv(csv_path)
    # The CSV can contain repeated runs of the same experiment; keep the latest.
    df = df.drop_duplicates(subset=["category", "k_core", "model"], keep="last")

    # Label each dataset; add the k-core only if a category has several.
    multi_k = df.groupby("category")["k_core"].nunique() > 1
    df["dataset"] = [
        f"{c} (k={k})" if multi_k[c] else c for c, k in zip(df["category"], df["k_core"])
    ]

    # Models in fixed order first, any unknown models after them.
    models = [m for m in MODEL_ORDER if m in set(df["model"])]
    models += sorted(set(df["model"]) - set(MODEL_ORDER))
    for i, m in enumerate(m for m in models if m not in MODEL_COLORS):
        MODEL_COLORS[m] = EXTRA_COLORS[i % len(EXTRA_COLORS)]
        MODEL_MARKERS[m] = EXTRA_MARKERS[i % len(EXTRA_MARKERS)]
        MODEL_LABELS.setdefault(m, m)
    datasets = list(dict.fromkeys(df["dataset"]))
    return df, models, datasets


# --------------------------------------------------------------------------- #
# Figure 1: one grouped bar chart per metric
# --------------------------------------------------------------------------- #
def plot_metric_bars(ax, df, metric, models, datasets, show_legend=True):
    n = len(models)
    group_width = 0.8
    bar_width = group_width / n
    x = np.arange(len(datasets))

    for i, m in enumerate(models):
        sub = df[df["model"] == m].set_index("dataset")
        vals = [sub[metric].get(d, np.nan) for d in datasets]
        offs = x - group_width / 2 + bar_width * (i + 0.5)
        bars = ax.bar(
            offs, vals, width=bar_width,
            color=MODEL_COLORS[m], label=MODEL_LABELS[m],
            edgecolor="white", linewidth=1.5,  # surface gap between adjacent bars
        )
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.annotate(
                    fmt_value(v), (b.get_x() + b.get_width() / 2, b.get_height()),
                    xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7, color=TEXT_SECONDARY,
                )

    style_axes(ax)
    ax.set_xticks(x)
    ax.set_xticklabels([d.replace("_", " ") for d in datasets], color=TEXT_PRIMARY)
    ax.set_ylim(0, np.nanmax(df[metric].values) * 1.15)
    ax.set_title(metric, loc="left", fontsize=12, color=TEXT_PRIMARY,
                 fontweight="bold", pad=16)
    ax.text(0, 1.015, METRIC_NOTES.get(metric, ""), transform=ax.transAxes,
            fontsize=8, color=TEXT_SECONDARY, va="bottom")
    if show_legend:
        ax.legend(frameon=False, fontsize=9, ncol=n, loc="upper center",
                  bbox_to_anchor=(0.5, -0.1), handlelength=1, labelcolor=TEXT_PRIMARY)


def make_metric_figures(df, models, datasets, out_dir):
    width = max(6, 1.6 + 1.6 * len(datasets))

    # One file per metric.
    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(width, 4.2))
        plot_metric_bars(ax, df, metric, models, datasets)
        fig.tight_layout()
        safe = metric.replace("@", "_at_")
        fig.savefig(out_dir / f"metric_{safe}.png", dpi=200)
        plt.close(fig)

    # Combined overview: all metrics in one figure, legend shared.
    fig, axes = plt.subplots(2, 3, figsize=(3 * width * 0.85, 8))
    axes = axes.ravel()
    for ax, metric in zip(axes, METRICS):
        plot_metric_bars(ax, df, metric, models, datasets, show_legend=False)
    axes[-1].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].legend(handles, labels, loc="center", frameon=False, fontsize=11,
                    title="Model", title_fontsize=11, labelcolor=TEXT_PRIMARY)
    fig.suptitle("Cross-model evaluation by dataset category", x=0.01, ha="left",
                 fontsize=14, color=TEXT_PRIMARY, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "metrics_overview.png", dpi=200)
    return fig


# --------------------------------------------------------------------------- #
# Figure 2: accuracy vs. bias trade-off scatter
# --------------------------------------------------------------------------- #
def make_tradeoff_figure(df, models, datasets, out_dir):
    n = len(datasets)
    fig, axes = plt.subplots(1, n, figsize=(max(7, 5.2 * n), 5.2), squeeze=False)
    axes = axes.ravel()

    for ax, dset in zip(axes, datasets):
        sub = df[df["dataset"] == dset]
        for m in models:
            row = sub[sub["model"] == m]
            if row.empty:
                continue
            gx, ry = row["Gini_exposure"].iloc[0], row["Recall@10"].iloc[0]
            ax.scatter(
                gx, ry, s=90, color=MODEL_COLORS[m], marker=MODEL_MARKERS[m],
                edgecolor="white", linewidth=1.5, zorder=3, label=MODEL_LABELS[m],
            )
            ax.annotate(MODEL_LABELS[m], (gx, ry), xytext=(7, 5),
                        textcoords="offset points", fontsize=9, color=TEXT_PRIMARY)

        style_axes(ax)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        # Pad the x range so tightly clustered Gini values stay readable.
        xmin, xmax = sub["Gini_exposure"].min(), sub["Gini_exposure"].max()
        pad = max((xmax - xmin) * 0.15, 0.002)
        ax.set_xlim(xmin - pad, min(1.0, xmax + pad) + pad * 0.5)
        ax.set_ylim(0, sub["Recall@10"].max() * 1.2)
        ax.set_xlabel("Gini coefficient of exposure  (more bias →)",
                      color=TEXT_SECONDARY, fontsize=10)
        ax.set_ylabel("Recall@10  (more accurate →)", color=TEXT_SECONDARY, fontsize=10)
        ax.set_title(dset.replace("_", " "), loc="left", fontsize=12,
                     color=TEXT_PRIMARY, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    # Legend in its own row below the panels so it never overlaps the title.
    fig.legend(handles, labels, loc="lower center", ncol=len(models), frameon=False,
               fontsize=10, labelcolor=TEXT_PRIMARY, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Accuracy vs. popularity bias trade-off", x=0.01, ha="left",
                 fontsize=14, color=TEXT_PRIMARY, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(out_dir / "tradeoff_gini_vs_recall.png", dpi=200)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default=HERE / "results.csv", type=Path)
    parser.add_argument("--out", default=HERE / "figures", type=Path)
    parser.add_argument("--show", action="store_true", help="also open the figures")
    args = parser.parse_args()

    # Each run writes into a new timestamped folder so earlier figures are kept.
    args.out = args.out / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    args.out.mkdir(parents=True, exist_ok=False)
    df, models, datasets = load_results(args.csv)
    print(f"Loaded {len(df)} unique rows: {len(datasets)} dataset(s), models = {models}")

    make_metric_figures(df, models, datasets, args.out)
    make_tradeoff_figure(df, models, datasets, args.out)
    print(f"Saved figures to {args.out}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
